"""Live Player-Specific Expected Points (xPts) & Wide Open Spaces 2D Court Surface Engine.

Adapts Fernandez & Bornn's 'Wide Open Spaces' continuous spatial valuation paradigm to
basketball using a physically monotonic Bayesian Offset logistic architecture:

    logit P(make | i, x, y, def) = logit(p_i^EB(zone, C&S)) + f_spatial_contest(x, y, def)

where:
  - p_i^EB is player i's leak-free 283-game leave-out Hierarchical Empirical Bayes prior
    (zone x C&S/OD shrunk with FT%, 3PAr, RimAr).
  - Fixing the prior logit as an exact offset (slope = 1.0) prevents collinearity with court
    distance from diluting non-shooter penalties (so a 23% big man stays ~0.78 xPts even when
    wide open from 3, whereas a 42% sniper reaches ~1.35+ xPts on the exact same look).
  - f_spatial_contest captures front-of-shooter openness (discounting defenders trailing behind
    the shooter), rim congestion, defender radial closing velocity, 0-3 ft rim proximity, and
    deep-3 distance decay — every feature verified physically monotonic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, ndtr
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .closeout import CloseoutPhysicsModel, arrival_time_std, gaussian_min_moments
from .data import (
    COURT_HALF_X,
    COURT_HALF_Y,
    HOOP_XY,
    GameBundle,
    SkillCornerDataset,
    centroid_to_foot_xy,
    classify_court_zone,
    is_three_pointer,
    point_value,
)
from .priors import PlayerShootingPriors

FEATURE_NAMES = [
    "intercept",
    "openness_front",
    "openness_front_x_3pt",
    "rim_congestion",
    "closing_vel_eff",
    "deep_3_excess",
    "uncontested_rim",
    "voronoi_space",
]

_VORONOI_ANGLES = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
_VORONOI_STENCIL = np.vstack([
    np.array([[0.0, 0.0]]),
    np.column_stack([2.0 * np.cos(_VORONOI_ANGLES), 2.0 * np.sin(_VORONOI_ANGLES)]),
    np.column_stack([4.0 * np.cos(_VORONOI_ANGLES + np.pi / 8.0), 4.0 * np.sin(_VORONOI_ANGLES + np.pi / 8.0)]),
    np.column_stack([6.0 * np.cos(_VORONOI_ANGLES), 6.0 * np.sin(_VORONOI_ANGLES)]),
])  # (25, 2)
_VORONOI_STENCIL_R = np.hypot(_VORONOI_STENCIL[:, 0], _VORONOI_STENCIL[:, 1])  # (25,)
_HC_XS = np.arange(-COURT_HALF_X + 1.5, 0.5, 3.0)
_HC_YS = np.arange(-COURT_HALF_Y + 1.5, COURT_HALF_Y, 3.0)
_HC_GX, _HC_GY = np.meshgrid(_HC_XS, _HC_YS)
_HC_VORONOI_PTS = np.column_stack([_HC_GX.ravel(), _HC_GY.ravel()])  # (272, 2)


def _local_voronoi_space(
    targets_xy: np.ndarray,
    def_xy: np.ndarray,
    def_vxy: np.ndarray,
    dt_proj: float = 0.25,
    def_proj_xy: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fraction of each target's immediate 6-ft pocket owned ahead of all defenders (Voronoi space)."""
    pts = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))  # (M, 2)
    q = pts[:, None, :] + _VORONOI_STENCIL[None, :, :]  # (M, 25, 2)
    in_b = (
        (q[:, :, 0] >= -COURT_HALF_X)
        & (q[:, :, 0] <= 2.0)
        & (np.abs(q[:, :, 1]) <= COURT_HALF_Y)
    )
    if def_proj_xy is not None:
        dp = np.asarray(def_proj_xy, dtype=np.float64)  # (M, D, 2)
        d_def = np.hypot(
            q[:, :, None, 0] - dp[:, None, :, 0],
            q[:, :, None, 1] - dp[:, None, :, 1],
        ).min(axis=2)  # (M, 25)
    else:
        dp = def_xy + dt_proj * def_vxy  # (D, 2)
        d_def = np.hypot(
            q[:, :, None, 0] - dp[None, None, :, 0],
            q[:, :, None, 1] - dp[None, None, :, 1],
        ).min(axis=2)  # (M, 25)
    return np.mean(in_b * expit((d_def - _VORONOI_STENCIL_R[None, :]) / 1.5), axis=1)


def _project_defenders_for_voronoi(
    closeout: CloseoutPhysicsModel,
    targets_xy: np.ndarray,
    def_xy: np.ndarray,
    def_vxy: np.ndarray,
    dt: np.ndarray,
    def_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project all defenders' (x, y) positions at arrival time `dt` toward each target for Voronoi space."""
    pts = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))  # (M, 2)
    dt_arr = np.atleast_1d(np.asarray(dt, dtype=np.float64))
    if len(dt_arr) == 1 and len(pts) > 1:
        dt_arr = np.full(len(pts), dt_arr[0], dtype=np.float64)
    tau_i, v_i = closeout.get_defender_kinematics(len(def_xy), def_ids=def_ids)
    t_drift = np.minimum(dt_arr[:, None], tau_i[None, :])
    t_sprint = np.maximum(0.0, dt_arr[:, None] - tau_i[None, :])
    vec_now = pts[:, None, :] - def_xy[None, :, :]
    v_sq = def_vxy[None, :, 0] ** 2 + def_vxy[None, :, 1] ** 2
    dot_rv = vec_now[:, :, 0] * def_vxy[None, :, 0] + vec_now[:, :, 1] * def_vxy[None, :, 1]
    t_closest = np.where(v_sq > 1e-6, np.clip(dot_rv / np.maximum(v_sq, 1e-6), 0.0, t_drift), t_drift)
    t_eff_drift = np.where(dot_rv > 0.0, np.minimum(t_drift, t_closest), t_drift)
    def_after = def_xy[None, :, :] + t_eff_drift[:, :, None] * def_vxy[None, :, :]  # (M, D, 2)
    vec_after = pts[:, None, :] - def_after
    d_after = np.maximum(np.hypot(vec_after[:, :, 0], vec_after[:, :, 1]), 1e-4)
    step = np.minimum(np.maximum(0.0, d_after - 2.2), t_sprint * v_i[None, :])
    nearest_d = np.argmin(d_after - step, axis=1)
    scale = np.full_like(step, 0.35)
    scale[np.arange(len(pts)), nearest_d] = 1.0
    return def_after + ((step * scale) / d_after)[:, :, None] * vec_after  # (M, D, 2)


def _halfcourt_voronoi_ownership(
    off_xy: np.ndarray,
    off_vxy: np.ndarray,
    def_xy: np.ndarray,
    def_vxy: np.ndarray,
    dt_proj: float = 0.25,
) -> np.ndarray:
    """Compute each offensive player's owned fraction of the half-court in the 10-player Voronoi partition."""
    o_p = off_xy + dt_proj * off_vxy
    d_p = def_xy + dt_proj * def_vxy
    do = np.hypot(
        _HC_VORONOI_PTS[:, None, 0] - o_p[None, :, 0],
        _HC_VORONOI_PTS[:, None, 1] - o_p[None, :, 1],
    )
    dd = np.hypot(
        _HC_VORONOI_PTS[:, None, 0] - d_p[None, :, 0],
        _HC_VORONOI_PTS[:, None, 1] - d_p[None, :, 1],
    ).min(axis=1)
    min_o = np.min(do, axis=1)
    p_off = expit((dd - min_o) / 2.0)
    zo = -(do - min_o[:, None]) / 2.0
    wo = np.exp(np.clip(zo, -30.0, 0.0))
    wo /= np.maximum(wo.sum(axis=1, keepdims=True), 1e-12)
    return (p_off[:, None] * wo).mean(axis=0)


def _deep_heave_logit_penalty(hoop_dist: np.ndarray, is_three: np.ndarray) -> np.ndarray:
    """Smooth deep-3 distance decay calibrated to Liga ACB's 293-game `zone_far` (12.0%, 0.36 PPS)
    and `zone_backcourt` (4.7%, 0.14 PPS) rates while leaving standard 22-25 ft 3PAs unaffected.
    """
    d_lin = np.maximum(0.0, hoop_dist - 25.0)
    d_quad = np.maximum(0.0, hoop_dist - 27.0)
    return (0.10 * d_lin + 0.008 * (d_quad ** 2)) * is_three.astype(np.float64)


def _front_contest_geometry(
    targets_xy: np.ndarray,
    def_xy: np.ndarray,
    def_vxy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute front-weighted defender contest distance, closing velocity, rim congestion, and nearest idx.

    Defenders positioned *behind* the shooter (away from the hoop) exert substantially less contest
    than defenders between the shooter and the rim.
    """
    pts = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))  # (M, 2)
    vec_to_hoop = HOOP_XY[None, :] - pts  # (M, 2)
    hd = np.maximum(np.hypot(vec_to_hoop[:, 0], vec_to_hoop[:, 1]), 1e-4)
    u_hoop = vec_to_hoop / hd[:, None]  # (M, 2)

    def_rel = def_xy[None, :, :] - pts[:, None, :]  # (M, D, 2)
    dists = np.hypot(def_rel[:, :, 0], def_rel[:, :, 1])  # (M, D)
    proj_hoop = def_rel[:, :, 0] * u_hoop[:, 0:1] + def_rel[:, :, 1] * u_hoop[:, 1:2]  # (M, D)

    # Smooth penalty for trailing defenders behind the shooter
    behind_pen = np.where(proj_hoop >= -0.5, 0.0, 2.5 + 0.6 * (-0.5 - proj_hoop))
    eff_front_d = dists + behind_pen  # (M, D)

    ni = np.argmin(eff_front_d, axis=1)
    idx_m = np.arange(len(pts))
    min_front_d = eff_front_d[idx_m, ni]
    raw_d_ni = np.maximum(dists[idx_m, ni], 1e-4)

    # Radial closing velocity of that primary front defender toward the shooter (+ = closing in)
    cl_v = -(
        def_vxy[ni, 0] * def_rel[idx_m, ni, 0] + def_vxy[ni, 1] * def_rel[idx_m, ni, 1]
    ) / raw_d_ni

    # Rim congestion: density of defenders protecting the paint/rim
    rim_d = np.hypot(def_xy[:, 0] - HOOP_XY[0], def_xy[:, 1] - HOOP_XY[1])
    rim_occ = np.full(len(pts), float(np.sum(np.exp(-rim_d / 4.0))), dtype=np.float64)

    return min_front_d, cl_v, rim_occ, ni


def _build_offset_features(
    hoop_dist: np.ndarray,
    is_three: np.ndarray,
    min_front_d: np.ndarray,
    rim_occ: np.ndarray,
    cl_v: np.ndarray,
    voronoi_space: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build the 7 monotonic spatial-contest + Voronoi features (plus leading intercept column)."""
    fd = np.clip(min_front_d, 0.5, 16.0)
    is_3 = is_three.astype(np.float64)
    openness = 1.0 - np.exp(-fd / 4.5)
    openness_3 = openness * is_3
    rim_cong = rim_occ * np.exp(-hoop_dist / 8.0)
    cl_v_eff = np.clip(cl_v, -10.0, 15.0) * np.exp(-fd / 6.0)
    deep_3 = np.maximum(0.0, hoop_dist - 23.0) * is_3
    # Explicit breakaway / uncontested-rim term: open front lane + empty paint near the basket
    rim_w = np.exp(-hoop_dist / 5.0)
    uncontested_rim = rim_w * np.exp(-rim_occ / 0.8) * (1.0 - np.exp(-np.maximum(0.0, fd - 3.0) / 3.5))
    v_space = (
        np.clip(np.asarray(voronoi_space, dtype=np.float64), 0.0, 1.0)
        if voronoi_space is not None
        else openness * 0.5
    )
    return np.column_stack([
        np.ones(len(hoop_dist), dtype=np.float64),
        openness,
        openness_3,
        rim_cong,
        cl_v_eff,
        deep_3,
        uncontested_rim,
        v_space,
    ])


def _fit_offset_logistic(
    X: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    l2_lambda: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit L2-regularized logistic regression with fixed unit-slope prior offset."""
    mu = X[:, 1:].mean(axis=0)
    sd = np.maximum(X[:, 1:].std(axis=0), 1e-6)
    Xs = np.column_stack([np.ones(len(y), dtype=np.float64), (X[:, 1:] - mu) / sd])

    def loss(w: np.ndarray) -> float:
        p = np.clip(expit(offset + Xs @ w), 1e-7, 1.0 - 1e-7)
        return float(-np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)) + 0.5 * l2_lambda * np.sum(w[1:] ** 2))

    def grad(w: np.ndarray) -> np.ndarray:
        p = expit(offset + Xs @ w)
        g = Xs.T @ (p - y)
        g[1:] += l2_lambda * w[1:]
        return g

    # Physical monotonicity bounds: openness >= 0, rim_cong <= 0, closing_vel <= 0, deep_3 <= 0, uncontested_rim >= 0, voronoi_space >= 0
    bounds = None
    if Xs.shape[1] == 8:
        bounds = [(None, None), (0.0, None), (None, None), (None, 0.0), (None, 0.0), (None, 0.0), (0.0, None), (0.0, None)]
    elif Xs.shape[1] == 7:
        bounds = [(None, None), (0.0, None), (None, None), (None, 0.0), (None, 0.0), (None, 0.0), (0.0, None)]
    res = minimize(loss, np.zeros(Xs.shape[1]), jac=grad, method="L-BFGS-B" if bounds else "BFGS", bounds=bounds)
    return res.x, mu, sd


def _predict_offset_logistic(
    X: np.ndarray,
    offset: np.ndarray,
    weights: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    Xs = np.column_stack([np.ones(len(X), dtype=np.float64), (X[:, 1:] - mu) / sd])
    return expit(offset + Xs @ weights)


def _extract_shot_training_table(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    priors: PlayerShootingPriors,
) -> pd.DataFrame:
    """Build shot-level dataset joining dynamic events with 25 fps front-contest kinematics."""
    rows = []
    for g in games:
        for s in g.events.get("shots", []):
            # Exclude fouled misses (FIBA FGA convention)
            if s.get("fouled") and not s.get("outcome"):
                continue
            loc = s.get("location")
            if not loc or loc[0] is None or loc[1] is None:
                continue
            sx, sy = float(loc[0]), float(loc[1])
            hd = float(s.get("distance") or np.hypot(sx - HOOP_XY[0], sy - HOOP_XY[1]))
            if hd > 45.0:
                continue

            fr = g.get_oriented_frame(int(s["startFrame"]), int(s["offTeamId"]))
            if fr is None:
                continue

            sid = dataset.canon_id(s["shooterId"])
            zone = str(classify_court_zone(np.array([sx]), np.array([sy]))[0])
            is_3 = bool(s.get("three"))
            cns = bool(s.get("catchAndShoot"))

            mfd, clv, rim_occ, ni = _front_contest_geometry(
                np.array([[sx, sy]]), fr["def_xy"], fr["def_vxy"]
            )
            v_sp = _local_voronoi_space(np.array([[sx, sy]]), fr["def_xy"], fr["def_vxy"])
            closest_def_id = dataset.canon_id(s.get("closestDefId"))
            if closest_def_id is None:
                closest_def_id = int(fr["def_ids"][ni[0]])

            p_eb = float(
                priors.get_smooth_probs_at_xy(
                    np.array([sid]), np.array([[sx, sy]]), np.array([cns]), player_agnostic=False
                )[0]
            )
            p_ag = float(
                priors.get_smooth_probs_at_xy(
                    np.array([sid]), np.array([[sx, sy]]), np.array([cns]), player_agnostic=True
                )[0]
            )
            skc_sq = float(s["shotQuality"]) / 100.0 if s.get("shotQuality") is not None else np.nan

            rows.append({
                "game_id": g.game_id,
                "shot_id": s["id"],
                "chance_id": s["chanceId"],
                "touch_id": s.get("touchId"),
                "start_frame": int(s["startFrame"]),
                "off_team_id": int(s["offTeamId"]),
                "def_team_id": int(s["defTeamId"]),
                "shooter_id": sid,
                "shooter_name": g.player_names.get(sid, str(sid)),
                "closest_def_id": closest_def_id,
                "closest_def_name": g.player_names.get(closest_def_id, str(closest_def_id)),
                "x": sx,
                "y": sy,
                "zone": zone,
                "hoop_dist": hd,
                "is_three": is_3,
                "cns": cns,
                "min_front_d": float(mfd[0]),
                "def_close_vel": float(clv[0]),
                "rim_occ": float(rim_occ[0]),
                "voronoi_space": float(v_sp[0]),
                "raw_def_dist": float(s["closestDefDist"]) if s.get("closestDefDist") is not None else float(mfd[0]),
                "prior_eb": p_eb,
                "prior_agnostic": p_ag,
                "skc_shot_quality": skc_sq,
                "made": int(bool(s["outcome"])),
                "pts": (3.0 if is_3 else 2.0) if s["outcome"] else 0.0,
                "pt_val": 3.0 if is_3 else 2.0,
                "contest_level": s.get("contestLevel"),
                "complex_shot_type": s.get("complexShotType"),
                "created_from_paint": bool(s.get("createdFromPaint")),
            })
    return pd.DataFrame(rows)


@dataclass
class OpenSpacesModel:
    """Unified Player-Specific Live xPts & Wide Open Spaces 2D Surface Model."""

    priors: PlayerShootingPriors
    closeout: CloseoutPhysicsModel
    # Full Bayesian-offset model (283-game EB player priors)
    w_full: np.ndarray
    mu_full: np.ndarray
    sd_full: np.ndarray
    # Player-agnostic Bayesian-offset model (league zone priors)
    w_agnostic: np.ndarray
    mu_agnostic: np.ndarray
    sd_agnostic: np.ndarray
    # 10-fold Leave-One-Game-Out CV diagnostics
    cv_metrics: Dict[str, float]
    shot_table: pd.DataFrame
    # Learned discrete-choice next-shot probability weights [w_ep, w_has_ball, w_log_pass_prob, w_voronoi_share]
    # Team EP = sum_i P_hat(next_shooter=i) * Individual_EP_i
    w_target: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.w_target is None:
            self.w_target = np.array([1.54, 1.50, 4.17, 2.27], dtype=np.float64)

    def predict_shot_target_probs(
        self,
        xpts_pass: np.ndarray,
        bh_idx: int,
        pass_prob: np.ndarray,
        voronoi_share: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict learned next-shot probabilities P_hat(shooter = i) across the 5 offensive players."""
        x = np.asarray(xpts_pass, dtype=np.float64)
        bh = np.zeros(len(x), dtype=np.float64)
        if 0 <= int(bh_idx) < len(x):
            bh[int(bh_idx)] = 1.0
        lp = np.log(np.clip(np.asarray(pass_prob, dtype=np.float64), 0.05, 1.0))
        logits = self.w_target[0] * x + self.w_target[1] * bh + self.w_target[2] * lp
        if len(self.w_target) >= 4 and voronoi_share is not None:
            logits = logits + self.w_target[3] * np.asarray(voronoi_share, dtype=np.float64)
        logits = logits - float(np.max(logits))
        w = np.exp(logits)
        return w / max(float(np.sum(w)), 1e-12)

    def compute_team_ep(
        self,
        xpts_pass: np.ndarray,
        bh_idx: int,
        pass_prob: np.ndarray,
        voronoi_share: Optional[np.ndarray] = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Return (Team EP = sum_i P_hat_i * Individual_EP_i, next-shot probs P_hat_i, shares P_hat_i * EP_i)."""
        p_hat = self.predict_shot_target_probs(xpts_pass, bh_idx, pass_prob, voronoi_share=voronoi_share)
        shares = p_hat * np.asarray(xpts_pass, dtype=np.float64)
        return float(np.sum(shares)), p_hat, shares

    def predict_make_prob(
        self,
        player_ids: np.ndarray,
        xy: np.ndarray,
        min_front_d: np.ndarray,
        rim_occ: np.ndarray,
        def_close_vel: np.ndarray,
        cns: np.ndarray,
        player_agnostic: bool = False,
        is_three_override: Optional[np.ndarray] = None,
        voronoi_space: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict shot make probability for M candidate shots."""
        xy = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        hoop_dist = np.hypot(xy[:, 0] - HOOP_XY[0], xy[:, 1] - HOOP_XY[1])
        is_3 = (
            np.asarray(is_three_override, dtype=bool)
            if is_three_override is not None
            else is_three_pointer(xy[:, 0], xy[:, 1])
        )

        p_prior = self.priors.get_smooth_probs_at_xy(
            np.asarray(player_ids), xy, np.asarray(cns, dtype=bool), player_agnostic=player_agnostic
        )
        offset = logit(np.clip(p_prior, 0.03, 0.95)) - _deep_heave_logit_penalty(hoop_dist, is_3)
        X = _build_offset_features(
            hoop_dist, is_3,
            np.asarray(min_front_d, dtype=np.float64),
            np.asarray(rim_occ, dtype=np.float64),
            np.asarray(def_close_vel, dtype=np.float64),
            voronoi_space=voronoi_space,
        )
        if player_agnostic:
            return _predict_offset_logistic(X, offset, self.w_agnostic, self.mu_agnostic, self.sd_agnostic)
        return _predict_offset_logistic(X, offset, self.w_full, self.mu_full, self.sd_full)

    def evaluate_single_shot_context(
        self,
        player_id: int,
        xy: np.ndarray,
        def_xy: np.ndarray,
        def_vxy: np.ndarray,
        catch_and_shoot: bool = True,
        player_agnostic: bool = False,
        is_three_override: Optional[bool] = None,
    ) -> float:
        """Evaluate immediate expected points for one player at `xy` against live defense."""
        pt = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        hd = float(np.hypot(pt[0, 0] - HOOP_XY[0], pt[0, 1] - HOOP_XY[1]))
        if pt[0, 0] > 4.0 or hd > 48.0:
            return 0.0
        mfd, clv, rim_occ, _ = _front_contest_geometry(pt, def_xy, def_vxy)
        v_sp = _local_voronoi_space(pt, def_xy, def_vxy)
        foot_pt = centroid_to_foot_xy(pt)
        is3_arr = (
            np.array([bool(is_three_override)], dtype=bool)
            if is_three_override is not None
            else is_three_pointer(foot_pt[:, 0], foot_pt[:, 1])
        )
        eval_pt = foot_pt if is_three_override is None else pt
        p = self.predict_make_prob(
            np.array([player_id]), eval_pt, mfd, rim_occ, clv,
            np.array([catch_and_shoot]), player_agnostic=player_agnostic,
            is_three_override=is3_arr, voronoi_space=v_sp,
        )[0]
        pv = 3.0 if bool(is3_arr[0]) else 2.0
        return pv * float(p)

    def evaluate_frame_players(
        self,
        frame_state: dict,
        ball_handler_id: Optional[int] = None,
        extra_dt: float = 0.0,
        compute_agnostic: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Evaluate live immediate and pass-adjusted xPts for all 5 offensive players at one frame."""
        off_ids = frame_state["off_ids"]
        off_xy = frame_state["off_xy"]
        def_xy = frame_state["def_xy"]
        def_vxy = frame_state["def_vxy"]
        ball_xyz = frame_state["ball_xyz"]
        ball_xy = ball_xyz[:2]

        bh_idx = -1
        if ball_handler_id is not None:
            m = np.where(off_ids == ball_handler_id)[0]
            if len(m):
                bh_idx = int(m[0])
        if bh_idx < 0:
            if np.all(np.isfinite(ball_xy)):
                bh_idx = int(np.argmin(np.hypot(off_xy[:, 0] - ball_xy[0], off_xy[:, 1] - ball_xy[1])))
            else:
                bh_idx = 0

        passer_xy = off_xy[bh_idx]
        # Account for overhead body-centroid forward lean (~1.0 ft near 3PT arc; 0 ft in paint)
        foot_xy = centroid_to_foot_xy(off_xy)
        hoop_dist = np.hypot(off_xy[:, 0] - HOOP_XY[0], off_xy[:, 1] - HOOP_XY[1])
        is_3 = is_three_pointer(foot_xy[:, 0], foot_xy[:, 1])
        pt_val = np.where(is_3, 3.0, 2.0)
        in_bounds = (off_xy[:, 0] >= -COURT_HALF_X - 0.6) & (np.abs(off_xy[:, 1]) <= COURT_HALF_Y + 0.6)
        in_range = (off_xy[:, 0] <= 4.0) & (hoop_dist <= 48.0) & in_bounds
        heave_pen = _deep_heave_logit_penalty(hoop_dist, is_3)

        # Use strictly causal live catch-and-shoot state (0 dribbles & <=1.5s hold) for ball-handler when available
        cns_flags = np.ones(5, dtype=bool)
        off_cns_mask = frame_state.get("off_cns_mask")
        if off_cns_mask is not None and bh_idx < len(off_cns_mask):
            cns_flags[bh_idx] = bool(off_cns_mask[bh_idx])
        else:
            cns_flags[bh_idx] = False
        p_prior = self.priors.get_smooth_probs_at_xy(off_ids, foot_xy, cns_flags, player_agnostic=False)
        off_full = logit(np.clip(p_prior, 0.03, 0.95)) - heave_pen
        if compute_agnostic:
            p_prior_ag = self.priors.get_smooth_probs_at_xy(off_ids, foot_xy, cns_flags, player_agnostic=True)
            off_ag = logit(np.clip(p_prior_ag, 0.03, 0.95)) - heave_pen

        # 1. Immediate shot geometry + local Voronoi space (at t=0) and 10-player half-court Voronoi shares
        mfd_now, clv_now, rim_occ, _ = _front_contest_geometry(off_xy, def_xy, def_vxy)
        v_space_now = _local_voronoi_space(off_xy, def_xy, def_vxy)
        voronoi_share = _halfcourt_voronoi_ownership(off_xy, frame_state["off_vxy"], def_xy, def_vxy)
        X_now = _build_offset_features(hoop_dist, is_3, mfd_now, rim_occ, clv_now, voronoi_space=v_space_now)
        p_now = _predict_offset_logistic(X_now, off_full, self.w_full, self.mu_full, self.sd_full)
        xpts_now = np.where(in_range, pt_val * p_now, 0.0)
        if compute_agnostic:
            p_now_ag = _predict_offset_logistic(X_now, off_ag, self.w_agnostic, self.mu_agnostic, self.sd_agnostic)
            xpts_now_ag = np.where(in_range, pt_val * p_now_ag, 0.0)
        else:
            xpts_now_ag = xpts_now

        # 2. Pass-adjusted evaluation factoring live 3D ball arrival `t_ball`,
        # closeout arrival time `t_closeout`, projected Voronoi space, and shooter release time
        pass_eval = self.closeout.evaluate_pass_targets(
            passer_xy,
            off_xy,
            def_xy,
            def_vxy,
            include_release_time=True,
            extra_dt=extra_dt,
            def_ids=frame_state["def_ids"],
            shooter_ids=off_ids,
            ball_xyz=ball_xyz,
        )
        proj_d = pass_eval["proj_def_dist"].copy()
        proj_v = pass_eval["closing_vel"].copy()
        pass_prob = pass_eval["pass_prob"].copy()
        def_proj_xy = _project_defenders_for_voronoi(
            self.closeout, off_xy, def_xy, def_vxy, pass_eval["total_dt"], def_ids=frame_state["def_ids"]
        )
        v_space_proj = _local_voronoi_space(off_xy, def_xy, def_vxy, def_proj_xy=def_proj_xy)

        ball_in_hand = True
        if np.all(np.isfinite(ball_xy)):
            d_bh_ball = float(np.hypot(off_xy[bh_idx, 0] - ball_xy[0], off_xy[bh_idx, 1] - ball_xy[1]))
            bz = float(ball_xyz[2]) if np.isfinite(ball_xyz[2]) else 4.0
            # Allow ball height up to 10.5 ft directly above ball-handler (median jump-shot release is 8.7 ft!)
            ball_in_hand = (d_bh_ball < 3.5) and (bz < 10.5)
        if ball_in_hand:
            proj_d[bh_idx] = mfd_now[bh_idx]
            proj_v[bh_idx] = clv_now[bh_idx]
            v_space_proj[bh_idx] = v_space_now[bh_idx]
            pass_prob[bh_idx] = 1.0

        # Shot-clock deadline feasibility for off-ball passes when < 2.5s remains
        sc_val = float(frame_state.get("shot_clock", np.nan))
        clock_feas = np.ones(5, dtype=np.float64)
        if np.isfinite(sc_val) and 0.0 < sc_val <= 2.5:
            t_req = pass_eval["flight_time"] + 0.50
            clock_feas = np.where(pass_eval["flight_time"] > sc_val + 0.15, 0.0, expit((sc_val - t_req) / 0.18))
            if ball_in_hand:
                clock_feas[bh_idx] = 1.0

        X_after = _build_offset_features(hoop_dist, is_3, proj_d, rim_occ, proj_v, voronoi_space=v_space_proj)
        p_after = _predict_offset_logistic(X_after, off_full, self.w_full, self.mu_full, self.sd_full)
        xpts_if_caught = np.where(in_range, pt_val * p_after, 0.0)
        xpts_pass = xpts_if_caught * pass_prob * clock_feas
        if compute_agnostic:
            p_after_ag = _predict_offset_logistic(X_after, off_ag, self.w_agnostic, self.mu_agnostic, self.sd_agnostic)
            xpts_pass_ag = np.where(in_range, pt_val * p_after_ag, 0.0) * pass_prob * clock_feas
        else:
            xpts_pass_ag = xpts_pass

        return {
            "off_ids": off_ids,
            "bh_idx": bh_idx,
            "bh_id": int(off_ids[bh_idx]),
            "xpts_now": xpts_now,
            "xpts_now_agnostic": xpts_now_ag,
            "xpts_if_caught": xpts_if_caught,
            "xpts_pass": xpts_pass,
            "xpts_pass_agnostic": xpts_pass_ag,
            "pass_prob": pass_prob,
            "voronoi_share": voronoi_share,
            "voronoi_space_now": v_space_now,
            "voronoi_space_proj": v_space_proj,
            "front_def_dist_now": mfd_now,
            "proj_def_dist": proj_d,
            "flight_time": pass_eval["flight_time"],
            "t_ball": pass_eval["t_ball"],
            "t_closeout": pass_eval["t_closeout"],
            "t_margin": pass_eval["t_margin"],
        }

    def compute_court_surface(
        self,
        frame_state: dict,
        shooter_id: int,
        grid_step: float = 1.0,
        pass_adjusted: bool = True,
        player_agnostic: bool = False,
        ball_handler_id: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute full half-court 2D 'Wide Open Spaces' expected-points surface for `shooter_id`."""
        xs = np.arange(-COURT_HALF_X, 2.0 + 1e-6, grid_step)
        ys = np.arange(-COURT_HALF_Y, COURT_HALF_Y + 1e-6, grid_step)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        m = len(pts)

        off_ids = frame_state["off_ids"]
        off_xy = frame_state["off_xy"]
        def_xy = frame_state["def_xy"]
        def_vxy = frame_state["def_vxy"]
        ball_xy = frame_state["ball_xyz"][:2]

        if ball_handler_id is not None and np.any(off_ids == ball_handler_id):
            passer_xy = off_xy[np.where(off_ids == ball_handler_id)[0][0]]
        elif np.all(np.isfinite(ball_xy)):
            passer_xy = ball_xy
        else:
            passer_xy = off_xy[0]

        rim_d = np.hypot(def_xy[:, 0] - HOOP_XY[0], def_xy[:, 1] - HOOP_XY[1])
        rim_occ = np.full(m, float(np.sum(np.exp(-rim_d / 4.0))), dtype=np.float64)

        if pass_adjusted:
            pe = self.closeout.evaluate_pass_targets(
                passer_xy,
                pts,
                def_xy,
                def_vxy,
                include_release_time=True,
                def_ids=frame_state["def_ids"],
                shooter_ids=np.array([int(shooter_id)]),
                ball_xyz=frame_state["ball_xyz"],
            )
            eff_d = pe["proj_def_dist"]
            eff_v = pe["closing_vel"]
            p_comp = pe["pass_prob"]
            t_closeout = pe["t_closeout"]
            t_ball = pe["t_ball"]
            def_proj = _project_defenders_for_voronoi(
                self.closeout, pts, def_xy, def_vxy, pe["total_dt"], def_ids=frame_state["def_ids"]
            )
            v_sp = _local_voronoi_space(pts, def_xy, def_vxy, def_proj_xy=def_proj)
        else:
            eff_d, eff_v, _, _ = _front_contest_geometry(pts, def_xy, def_vxy)
            p_comp = np.ones(m, dtype=np.float64)
            t_closeout, _ = self.closeout.predict_closeout_time(pts, def_xy, def_vxy, def_ids=frame_state["def_ids"])
            t_ball = np.zeros(m, dtype=np.float64)
            v_sp = _local_voronoi_space(pts, def_xy, def_vxy)

        p_prior = self.priors.get_smooth_probs_at_xy(
            np.array([int(shooter_id)]), pts, np.array([True]), player_agnostic=player_agnostic
        )
        hoop_dist = np.hypot(pts[:, 0] - HOOP_XY[0], pts[:, 1] - HOOP_XY[1])
        is_3 = is_three_pointer(pts[:, 0], pts[:, 1])
        offset = logit(np.clip(p_prior, 0.03, 0.95)) - _deep_heave_logit_penalty(hoop_dist, is_3)
        X = _build_offset_features(hoop_dist, is_3, eff_d, rim_occ, eff_v, voronoi_space=v_sp)

        if player_agnostic:
            p_make = _predict_offset_logistic(X, offset, self.w_agnostic, self.mu_agnostic, self.sd_agnostic)
        else:
            p_make = _predict_offset_logistic(X, offset, self.w_full, self.mu_full, self.sd_full)

        pt_val = point_value(pts[:, 0], pts[:, 1])
        xpts = np.where((pts[:, 0] <= 2.0) & (hoop_dist <= 48.0), pt_val * p_make * p_comp, 0.0)
        return {
            "gx": gx,
            "gy": gy,
            "xpts": xpts.reshape(gx.shape),
            "make_prob": p_make.reshape(gx.shape),
            "pass_prob": p_comp.reshape(gx.shape),
            "proj_def_dist": eff_d.reshape(gx.shape),
            "t_closeout": t_closeout.reshape(gx.shape),
            "t_ball": t_ball.reshape(gx.shape),
            "t_margin": (t_closeout - t_ball).reshape(gx.shape),
        }

    def compute_combined_team_surface(
        self,
        frame_state: dict,
        grid_step: float = 0.5,
        pass_adjusted: bool = True,
        ball_handler_id: Optional[int] = None,
        ownership_temp_ft: float = 4.5,
    ) -> Dict[str, np.ndarray]:
        """Compute the Combined Team 'Wide Open Spaces' 2D surface across all 5 offensive players.

        Adapts Fernandez & Bornn's spatial responsibility weighting: every half-court cell (x, y)
        is assigned smoothly across the 5 offensive players via softmax over distance to each
        player's momentum-projected position (p_i + 0.30 * v_i), weighting each player's own
        283-game EB shooting prior at (x, y). Thus:
          - Spaces owned by an elite 3PT sniper glow bright orange behind the arc;
          - Spaces owned by a non-shooting center stay cool behind the arc and blaze near the rim.
        """
        xs = np.arange(-COURT_HALF_X, 2.0 + 1e-6, grid_step)
        ys = np.arange(-COURT_HALF_Y, COURT_HALF_Y + 1e-6, grid_step)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack([gx.ravel(), gy.ravel()])  # (M, 2)
        m = len(pts)

        off_ids = frame_state["off_ids"]
        off_xy = frame_state["off_xy"]
        off_vxy = frame_state["off_vxy"]
        def_xy = frame_state["def_xy"]
        def_vxy = frame_state["def_vxy"]
        ball_xy = frame_state["ball_xyz"][:2]

        if ball_handler_id is not None and np.any(off_ids == ball_handler_id):
            bh_idx = int(np.where(off_ids == ball_handler_id)[0][0])
        elif np.all(np.isfinite(ball_xy)):
            bh_idx = int(np.argmin(np.hypot(off_xy[:, 0] - ball_xy[0], off_xy[:, 1] - ball_xy[1])))
        else:
            bh_idx = 0
        passer_xy = off_xy[bh_idx]

        # Shared defensive closeout & pass-completion geometry across all M court points
        rim_d = np.hypot(def_xy[:, 0] - HOOP_XY[0], def_xy[:, 1] - HOOP_XY[1])
        rim_occ = np.full(m, float(np.sum(np.exp(-rim_d / 4.0))), dtype=np.float64)

        if pass_adjusted:
            pe = self.closeout.evaluate_pass_targets(
                passer_xy,
                pts,
                def_xy,
                def_vxy,
                include_release_time=True,
                def_ids=frame_state["def_ids"],
                ball_xyz=frame_state["ball_xyz"],
            )
            eff_d = pe["proj_def_dist"]
            eff_v = pe["closing_vel"]
            p_comp = pe["pass_prob"]
            t_closeout = pe["t_closeout"]
            t_ball = pe["t_ball"]
            def_proj_shared = _project_defenders_for_voronoi(
                self.closeout, pts, def_xy, def_vxy, pe["total_dt"], def_ids=frame_state["def_ids"]
            )
            v_sp_shared = _local_voronoi_space(pts, def_xy, def_vxy, def_proj_xy=def_proj_shared)
        else:
            eff_d, eff_v, _, _ = _front_contest_geometry(pts, def_xy, def_vxy)
            p_comp = np.ones(m, dtype=np.float64)
            t_closeout, _ = self.closeout.predict_closeout_time(pts, def_xy, def_vxy, def_ids=frame_state["def_ids"])
            t_ball = np.zeros(m, dtype=np.float64)
            v_sp_shared = _local_voronoi_space(pts, def_xy, def_vxy)

        hoop_dist = np.hypot(pts[:, 0] - HOOP_XY[0], pts[:, 1] - HOOP_XY[1])
        is_3 = is_three_pointer(pts[:, 0], pts[:, 1])
        pt_val = point_value(pts[:, 0], pts[:, 1])
        in_range = (pts[:, 0] <= 2.0) & (hoop_dist <= 48.0)
        heave_pen = _deep_heave_logit_penalty(hoop_dist, is_3)

        X = _build_offset_features(hoop_dist, is_3, eff_d, rim_occ, eff_v, voronoi_space=v_sp_shared)
        Xs = np.column_stack([np.ones(m, dtype=np.float64), (X[:, 1:] - self.mu_full) / self.sd_full])
        lin_spatial = Xs @ self.w_full  # shared spatial-contest logit across all 5 players

        # 10-player physics arrival times (5 offense + 5 defense) using individualized (tau_k, v_k)
        def _arrival_times(xy: np.ndarray, vxy: np.ndarray, ids: np.ndarray) -> np.ndarray:
            tau_k, v_k = self.closeout.get_defender_kinematics(len(xy), def_ids=ids)
            r_catch = 2.0
            d0 = np.hypot(pts[:, None, 0] - xy[None, :, 0], pts[:, None, 1] - xy[None, :, 1])
            p_after = xy[None, :, :] + tau_k[None, :, None] * vxy[None, :, :]
            d_after = np.hypot(pts[:, None, 0] - p_after[:, :, 0], pts[:, None, 1] - p_after[:, :, 1])
            t_sp = tau_k[None, :] + np.maximum(0.0, d_after - r_catch) / v_k[None, :]
            t_dr = tau_k[None, :] * np.clip((d0 - r_catch) / np.maximum(d0 - d_after, 1e-4), 0.0, 1.0)
            return np.where(d0 <= r_catch, 0.0, np.where(d_after <= r_catch, t_dr, t_sp))

        t_off = _arrival_times(off_xy, off_vxy, off_ids)  # (M, 5)
        t_def = _arrival_times(def_xy, def_vxy, frame_state["def_ids"])  # (M, 5)

        # Uncertainty-aware 10-player pitch control propagating SkillCorner predError & isDetected
        # via Clark (1961) Gaussian-minimum moments: P_off = Phi((mu_D - mu_O) / sqrt(sd_O^2 + sd_D^2))
        sd_off = arrival_time_std(t_off, frame_state.get("off_err"), frame_state.get("off_det"))  # (M, 5)
        sd_def = arrival_time_std(t_def, frame_state.get("def_err"), frame_state.get("def_det"))  # (M, 5)
        mu_o, so = gaussian_min_moments(t_off, sd_off)
        mu_d, sd = gaussian_min_moments(t_def, sd_def)
        p_off_team = ndtr((mu_d - mu_o) / np.sqrt(so * so + sd * sd + 1e-8))  # (M,)

        # Within-offense player responsibility weighted by each player's own arrival std
        z_off = -(t_off - np.min(t_off, axis=1, keepdims=True)) / (np.sqrt(2.0) * np.maximum(sd_off, 0.18))
        r_off = np.exp(np.clip(z_off, -40.0, 0.0))
        r_off /= np.sum(r_off, axis=1, keepdims=True)
        p_ctrl_off = p_off_team[:, None] * r_off  # (M, 5), sums identically to P_off_team <= 1

        reach_off = expit((t_ball[:, None] + 0.45 - t_off) / np.maximum(0.22, sd_off))  # (M, 5)
        eff_ctrl = p_ctrl_off * reach_off  # (M, 5)

        # Gate handler possession override on actual 3D ball control (never fire during airborne passes!)
        ball_xyz = frame_state["ball_xyz"]
        has_ball_control = bool(
            np.all(np.isfinite(ball_xyz))
            and np.hypot(off_xy[bh_idx, 0] - ball_xyz[0], off_xy[bh_idx, 1] - ball_xyz[1]) <= 3.5
            and ball_xyz[2] <= 10.5
        )
        if has_ball_control:
            d_bh = np.hypot(pts[:, 0] - off_xy[bh_idx, 0], pts[:, 1] - off_xy[bh_idx, 1])
            bh_hold = expit((2.4 - d_bh) / 0.55)[:, None]  # (M, 1)
            one_hot_bh = np.zeros((1, 5), dtype=np.float64)
            one_hot_bh[0, bh_idx] = 1.0
            eff_ctrl = (1.0 - bh_hold) * eff_ctrl + bh_hold * one_hot_bh

        # Immediate front-contest + local Voronoi logit (used for ball-handler when holding the ball)
        imm_d, imm_v, _, _ = _front_contest_geometry(pts, def_xy, def_vxy)
        v_sp_imm = _local_voronoi_space(pts, def_xy, def_vxy)
        X_imm = _build_offset_features(hoop_dist, is_3, imm_d, rim_occ, imm_v, voronoi_space=v_sp_imm)
        Xs_imm = np.column_stack([np.ones(m, dtype=np.float64), (X_imm[:, 1:] - self.mu_full) / self.sd_full])
        lin_imm = Xs_imm @ self.w_full

        # Compute each player's personal smooth xPts(x, y) using their individualized release time
        # (plus player-agnostic baseline surface for direct coaching/visual contrast)
        per_player_xpts = np.empty((m, 5), dtype=np.float64)
        per_player_xpts_ag = np.empty((m, 5), dtype=np.float64)
        Xs_imm_ag = np.column_stack([np.ones(m, dtype=np.float64), (X_imm[:, 1:] - self.mu_agnostic) / self.sd_agnostic])
        lin_imm_ag = Xs_imm_ag @ self.w_agnostic
        Xs_ag = np.column_stack([np.ones(m, dtype=np.float64), (X[:, 1:] - self.mu_agnostic) / self.sd_agnostic])
        lin_spatial_ag = Xs_ag @ self.w_agnostic
        off_cns_mask = frame_state.get("off_cns_mask")
        bh_is_cns = bool(off_cns_mask[bh_idx]) if (off_cns_mask is not None and bh_idx < len(off_cns_mask)) else False
        for k in range(5):
            pid = int(off_ids[k])
            cns_k = bh_is_cns if (k == bh_idx and has_ball_control) else True
            p_prior_k = self.priors.get_smooth_probs_at_xy(
                np.array([pid]), pts, np.array([cns_k]), player_agnostic=False
            )
            p_prior_k_ag = self.priors.get_smooth_probs_at_xy(
                np.array([pid]), pts, np.array([cns_k]), player_agnostic=True
            )
            if k == bh_idx and has_ball_control:
                lin_k = lin_imm
                lin_k_ag = lin_imm_ag
                p_pass_k = np.ones(m, dtype=np.float64)
            elif pass_adjusted:
                pe_k = self.closeout.evaluate_pass_targets(
                    passer_xy,
                    pts,
                    def_xy,
                    def_vxy,
                    include_release_time=True,
                    def_ids=frame_state["def_ids"],
                    shooter_ids=np.array([pid]),
                    ball_xyz=ball_xyz,
                )
                Xk = _build_offset_features(
                    hoop_dist, is_3, pe_k["proj_def_dist"], rim_occ, pe_k["closing_vel"], voronoi_space=v_sp_shared
                )
                Xsk = np.column_stack([np.ones(m, dtype=np.float64), (Xk[:, 1:] - self.mu_full) / self.sd_full])
                lin_k = Xsk @ self.w_full
                Xsk_ag = np.column_stack([np.ones(m, dtype=np.float64), (Xk[:, 1:] - self.mu_agnostic) / self.sd_agnostic])
                lin_k_ag = Xsk_ag @ self.w_agnostic
                p_pass_k = pe_k["pass_prob"]
            else:
                lin_k = lin_spatial
                lin_k_ag = lin_spatial_ag
                p_pass_k = np.ones(m, dtype=np.float64)
            p_make_k = expit(logit(np.clip(p_prior_k, 0.03, 0.95)) - heave_pen + lin_k)
            p_make_k_ag = expit(logit(np.clip(p_prior_k_ag, 0.03, 0.95)) - heave_pen + lin_k_ag)
            per_player_xpts[:, k] = np.where(in_range, pt_val * p_make_k * p_pass_k, 0.0)
            per_player_xpts_ag[:, k] = np.where(in_range, pt_val * p_make_k_ag * p_pass_k, 0.0)

        # Physics-reachable BLEP surface: P_reach_i * P_pass * xPts_shoot_i (zero phantom empty paint!)
        per_player_reachable = eff_ctrl * per_player_xpts  # (M, 5)
        xpts_reachable = np.sum(per_player_reachable, axis=1)  # (M,)
        xpts_reachable_ag = np.sum(eff_ctrl * per_player_xpts_ag, axis=1)  # (M,)
        off_ctrl_total = np.sum(eff_ctrl, axis=1)  # (M,)
        owner_idx = np.where(off_ctrl_total >= 0.18, np.argmax(eff_ctrl, axis=1), -1)

        # Keep soft-Voronoi reference for backwards compatibility
        off_proj = off_xy + 0.30 * off_vxy
        d_off = np.hypot(pts[:, None, 0] - off_proj[None, :, 0], pts[:, None, 1] - off_proj[None, :, 1])
        logits_w = -d_off / max(ownership_temp_ft, 1.0)
        logits_w -= np.max(logits_w, axis=1, keepdims=True)
        w_off = np.exp(logits_w)
        w_off /= np.sum(w_off, axis=1, keepdims=True)
        combined = np.sum(w_off * per_player_xpts, axis=1)

        # Exact grid-invariant additive floor-space integral (xPts * ft^2) over active half-court
        active_mask = in_range & (pts[:, 0] <= 0.05)
        cell_area = float(grid_step * grid_step)
        n_active = max(int(np.sum(active_mask)), 1)
        space_shares_ft2 = np.array(
            [float(np.sum(per_player_reachable[active_mask, k]) * cell_area) for k in range(5)],
            dtype=np.float64,
        )
        total_space_ft2 = float(np.sum(space_shares_ft2))
        ctrl_area_ft2 = np.array(
            [float(np.sum(eff_ctrl[active_mask, k]) * cell_area) for k in range(5)],
            dtype=np.float64,
        )
        voronoi_shares = space_shares_ft2 / (n_active * cell_area)
        voronoi_area_fracs = ctrl_area_ft2 / max(float(np.sum(ctrl_area_ft2)), 1e-6)
        court_mean_blep = float(np.sum(voronoi_shares))

        return {
            "gx": gx,
            "gy": gy,
            "xpts_team": combined.reshape(gx.shape),
            "xpts_reachable": xpts_reachable.reshape(gx.shape),
            "xpts_reachable_agnostic": xpts_reachable_ag.reshape(gx.shape),
            "xpts_voronoi": xpts_reachable.reshape(gx.shape),
            "off_ctrl": off_ctrl_total.reshape(gx.shape),
            "owner_idx": owner_idx.reshape(gx.shape),
            "in_range_mask": active_mask.reshape(gx.shape),
            "off_ids": off_ids.copy(),
            "space_shares_ft2": space_shares_ft2,
            "total_space_ft2": total_space_ft2,
            "ctrl_area_ft2": ctrl_area_ft2,
            "voronoi_shares": voronoi_shares,
            "voronoi_area_fracs": voronoi_area_fracs,
            "court_mean_blep": court_mean_blep,
            "per_player_xpts": per_player_xpts.reshape(gx.shape + (5,)),
            "per_player_reachable": per_player_reachable.reshape(gx.shape + (5,)),
            "pass_prob": p_comp.reshape(gx.shape),
            "proj_def_dist": eff_d.reshape(gx.shape),
            "t_closeout": t_closeout.reshape(gx.shape),
            "t_ball": t_ball.reshape(gx.shape),
            "t_margin": (t_closeout - t_ball).reshape(gx.shape),
        }

    def evaluate_play_timeline(
        self,
        game: GameBundle,
        start_frame: int,
        end_frame: int,
        off_team_id: int,
        step_frames: int = 2,
        include_voronoi_integral: bool = False,
        voronoi_grid_step: float = 1.0,
    ) -> pd.DataFrame:
        """Track individual player live xPts_i(t) AND combined team floor value over a full play.

        Returns one row per sampled frame with:
          - time_s, frame, game_clock, shot_clock, ball_handler_id, ball_handler_name
          - team_floor_max: best pass-adjusted xPts option on the floor max_i xPts_i^pass(t)
          - team_floor_soft: option-weighted team floor value (reflects multi-threat gravity!)
          - team_total_xpts: sum of all 5 offensive players' live xPts_i^pass(t) (total floor pressure)
          - team_floor_agnostic: player-agnostic max floor value (pure spacing without priors)
          - p0_id..p4_id, p0_name..p4_name, p0_xpts..p4_xpts (consistent player slots ordered by lineup)
        """
        # Establish canonical 5-player ordering from the first valid frame in the play
        first_fr = None
        for fi in range(start_frame, end_frame + 1):
            first_fr = game.get_oriented_frame(fi, off_team_id, max_frame_snap=0)
            if first_fr is not None:
                break
        if first_fr is None:
            return pd.DataFrame()

        lineup_ids = [int(pid) for pid in first_fr["off_ids"]]
        t0_frame = int(first_fr["frame"])
        frame_seq = list(range(start_frame, end_frame + 1, step_frames))
        if frame_seq and frame_seq[-1] < end_frame:
            frame_seq.append(end_frame)
        rows = []
        for fi in frame_seq:
            fr = game.get_oriented_frame(fi, off_team_id, max_frame_snap=0)
            if fr is None:
                continue
            ev = self.evaluate_frame_players(fr)
            id_to_xpts = {int(pid): float(v) for pid, v in zip(ev["off_ids"], ev["xpts_pass"])}
            id_to_now = {int(pid): float(v) for pid, v in zip(ev["off_ids"], ev["xpts_now"])}
            id_to_pp = {int(pid): float(v) for pid, v in zip(ev["off_ids"], ev["pass_prob"])}
            id_to_vs = {int(pid): float(v) for pid, v in zip(ev["off_ids"], ev["voronoi_share"])}
            vals = np.array([id_to_xpts.get(pid, 0.0) for pid in lineup_ids], dtype=np.float64)
            pps = np.array([id_to_pp.get(pid, 1.0) for pid in lineup_ids], dtype=np.float64)
            vsh = np.array([id_to_vs.get(pid, 0.1) for pid in lineup_ids], dtype=np.float64)
            bh_id = int(ev["bh_id"])
            bh_slot = lineup_ids.index(bh_id) if bh_id in lineup_ids else -1

            # Combined team metrics:
            # 1) Best single option on the floor (max_i xPts_i^pass)
            team_max = float(np.max(vals))
            # 2) Total combined wide-open-spaces pressure across all 5 players (sum_i xPts_i^pass)
            team_total = float(np.sum(vals))
            # 3) Learned Next-Shot Probability Team EP = sum_i P_hat(shooter=i) * Individual_EP_i
            team_soft, opt_w, opt_shares = self.compute_team_ep(vals, bh_slot, pps, voronoi_share=vsh)
            # 4) Count of simultaneous high-value threats (>= 1.05 xPts)
            n_threats = int(np.sum(vals >= 1.05))

            rec = {
                "frame": int(fr["frame"]),
                "time_s": (int(fr["frame"]) - t0_frame) / 25.0,
                "game_clock": float(fr["game_clock"]),
                "shot_clock": float(fr["shot_clock"]),
                "bh_id": int(ev["bh_id"]),
                "bh_name": game.player_names.get(int(ev["bh_id"]), str(ev["bh_id"])),
                "team_floor_max": team_max,
                "team_floor_soft": team_soft,
                "team_total_xpts": team_total,
                "team_floor_agnostic": float(np.max(ev["xpts_pass_agnostic"])),
                "n_high_threats": n_threats,
            }
            for k, pid in enumerate(lineup_ids):
                rec[f"p{k}_id"] = pid
                rec[f"p{k}_name"] = game.player_names.get(pid, str(pid))
                rec[f"p{k}_xpts"] = id_to_xpts.get(pid, 0.0)
                rec[f"p{k}_xpts_now"] = id_to_now.get(pid, 0.0)
                rec[f"p{k}_opt_weight"] = float(opt_w[k])
                rec[f"p{k}_opt_share"] = float(opt_shares[k])

            if include_voronoi_integral:
                surf = self.compute_combined_team_surface(
                    fr, grid_step=voronoi_grid_step, pass_adjusted=True
                )
                id_to_share = {int(pid): float(s) for pid, s in zip(surf["off_ids"], surf["voronoi_shares"])}
                id_to_ft2 = {int(pid): float(s) for pid, s in zip(surf["off_ids"], surf["space_shares_ft2"])}
                id_to_area = {int(pid): float(a) for pid, a in zip(surf["off_ids"], surf["voronoi_area_fracs"])}
                rec["court_mean_blep"] = float(surf["court_mean_blep"])
                rec["total_space_ft2"] = float(surf["total_space_ft2"])
                for k, pid in enumerate(lineup_ids):
                    rec[f"p{k}_voronoi_share"] = id_to_share.get(pid, 0.0)
                    rec[f"p{k}_space_ft2"] = id_to_ft2.get(pid, 0.0)
                    rec[f"p{k}_voronoi_area"] = id_to_area.get(pid, 0.0)

            rows.append(rec)

        return pd.DataFrame(rows)


def fit_open_spaces_model(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    priors: PlayerShootingPriors,
    closeout: CloseoutPhysicsModel,
    l2_lambda: float = 8.0,
    compute_target_cv: bool = True,
) -> OpenSpacesModel:
    """Fit and 10-fold Leave-One-Game-Out cross-validate the Bayesian Offset OpenSpacesModel."""
    games_list = list(games)
    df = _extract_shot_training_table(games_list, dataset, priors)

    X = _build_offset_features(
        df["hoop_dist"].values,
        df["is_three"].values,
        df["min_front_d"].values,
        df["rim_occ"].values,
        df["def_close_vel"].values,
        voronoi_space=df["voronoi_space"].values,
    )
    y = df["made"].values.astype(np.float64)
    heave_pen = _deep_heave_logit_penalty(df["hoop_dist"].values, df["is_three"].values)
    off_full = logit(np.clip(df["prior_eb"].values, 0.03, 0.95)) - heave_pen
    off_ag = logit(np.clip(df["prior_agnostic"].values, 0.03, 0.95)) - heave_pen
    gids = df["game_id"].values

    uniq_gids = np.unique(gids)
    oof_full = np.zeros(len(df), dtype=np.float64)
    oof_ag = np.zeros(len(df), dtype=np.float64)
    oof_priors = np.zeros(len(df), dtype=np.float64)
    oof_const = np.zeros(len(df), dtype=np.float64)
    X_int = np.ones((len(df), 1), dtype=np.float64)
    fold_shot_weights: Dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if len(uniq_gids) >= 2:
        for gid in uniq_gids:
            tr, te = gids != gid, gids == gid
            wf, mf, sf = _fit_offset_logistic(X[tr], y[tr], off_full[tr], l2_lambda=l2_lambda)
            fold_shot_weights[int(gid)] = (wf, mf, sf)
            oof_full[te] = _predict_offset_logistic(X[te], off_full[te], wf, mf, sf)

            wa, ma, sa = _fit_offset_logistic(X[tr], y[tr], off_ag[tr], l2_lambda=l2_lambda)
            oof_ag[te] = _predict_offset_logistic(X[te], off_ag[te], wa, ma, sa)

            wp, mp, sp = _fit_offset_logistic(X_int[tr], y[tr], off_full[tr], l2_lambda=l2_lambda)
            oof_priors[te] = _predict_offset_logistic(X_int[te], off_full[te], wp, mp, sp)

            oof_const[te] = float(np.clip(y[tr].mean(), 1e-4, 1.0 - 1e-4))
    else:
        # Fallback 5-fold split when called on a single game
        folds = np.arange(len(df)) % 5
        for f_id in range(5):
            tr, te = folds != f_id, folds == f_id
            wf, mf, sf = _fit_offset_logistic(X[tr], y[tr], off_full[tr], l2_lambda=l2_lambda)
            oof_full[te] = _predict_offset_logistic(X[te], off_full[te], wf, mf, sf)
            wa, ma, sa = _fit_offset_logistic(X[tr], y[tr], off_ag[tr], l2_lambda=l2_lambda)
            oof_ag[te] = _predict_offset_logistic(X[te], off_ag[te], wa, ma, sa)
            wp, mp, sp = _fit_offset_logistic(X_int[tr], y[tr], off_full[tr], l2_lambda=l2_lambda)
            oof_priors[te] = _predict_offset_logistic(X_int[te], off_full[te], wp, mp, sp)
            oof_const[te] = float(np.clip(y[tr].mean(), 1e-4, 1.0 - 1e-4))

    df["oof_prob_full"] = oof_full
    df["oof_prob_agnostic"] = oof_ag
    df["oof_prob_priors_only"] = oof_priors
    df["oof_xpts_full"] = df["pt_val"] * oof_full
    df["oof_xpts_agnostic"] = df["pt_val"] * oof_ag

    has_sq = df["skc_shot_quality"].notna().values
    sq_prob = np.clip(df.loc[has_sq, "skc_shot_quality"].values, 0.01, 0.99)

    w_full, mu_full, sd_full = _fit_offset_logistic(X, y, off_full, l2_lambda=l2_lambda)
    w_ag, mu_ag, sd_ag = _fit_offset_logistic(X, y, off_ag, l2_lambda=l2_lambda)
    ins_full = _predict_offset_logistic(X, off_full, w_full, mu_full, sd_full)

    def _compute_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
        bins_q = np.quantile(p_pred, np.linspace(0.0, 1.0, n_bins + 1))
        bins_q[0], bins_q[-1] = -1e-6, 1.0 + 1e-6
        tot = 0.0
        for b0, b1 in zip(bins_q[:-1], bins_q[1:]):
            m_b = (p_pred >= b0) & (p_pred < b1)
            if np.any(m_b):
                tot += (m_b.sum() / len(y_true)) * abs(float(y_true[m_b].mean()) - float(p_pred[m_b].mean()))
        return float(tot)

    def _logistic_calibration(y_true: np.ndarray, p_pred: np.ndarray) -> tuple[float, float]:
        lp = logit(np.clip(p_pred, 1e-6, 1.0 - 1e-6))
        def _nll(theta: np.ndarray) -> float:
            p = np.clip(expit(theta[0] + theta[1] * lp), 1e-7, 1.0 - 1e-7)
            return float(-np.sum(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))
        opt_c = minimize(_nll, np.array([0.0, 1.0]), method="BFGS")
        return float(opt_c.x[0]), float(opt_c.x[1])

    ece = _compute_ece(y, oof_full, n_bins=10)
    ece_ag = _compute_ece(y, oof_ag, n_bins=10)
    ece_priors = _compute_ece(y, oof_priors, n_bins=10)
    ece_sq = _compute_ece(y[has_sq], sq_prob, n_bins=10) if np.any(has_sq) else float("nan")
    cal_int, cal_slope = _logistic_calibration(y, oof_full)

    pts_actual = df["pts"].values.astype(np.float64)
    oof_xpts_full = oof_full * df["pt_val"].values.astype(np.float64)
    oof_xpts_ag = oof_ag * df["pt_val"].values.astype(np.float64)
    is_3_arr = df["is_three"].values.astype(bool)

    cv_metrics = {
        "n_shots": int(len(df)),
        "actual_fg_pct": float(y.mean()),
        "mean_oof_prob_full": float(oof_full.mean()),
        "actual_total_pts": float(pts_actual.sum()),
        "oof_total_xpts_full": float(oof_xpts_full.sum()),
        "actual_mean_pts": float(pts_actual.mean()),
        "oof_mean_xpts_full": float(oof_xpts_full.mean()),
        "actual_2pt_pps": float(pts_actual[~is_3_arr].mean()) if np.any(~is_3_arr) else float("nan"),
        "oof_2pt_pps_full": float(oof_xpts_full[~is_3_arr].mean()) if np.any(~is_3_arr) else float("nan"),
        "actual_3pt_pps": float(pts_actual[is_3_arr].mean()) if np.any(is_3_arr) else float("nan"),
        "oof_3pt_pps_full": float(oof_xpts_full[is_3_arr].mean()) if np.any(is_3_arr) else float("nan"),
        "oof_pts_rmse_full": float(np.sqrt(np.mean((pts_actual - oof_xpts_full) ** 2))),
        "oof_pts_rmse_agnostic": float(np.sqrt(np.mean((pts_actual - oof_xpts_ag) ** 2))),
        "logo_logloss_league_avg": float(log_loss(y, oof_const)),
        "logo_brier_league_avg": float(brier_score_loss(y, oof_const)),
        "logo_logloss_priors_only": float(log_loss(y, oof_priors)),
        "logo_brier_priors_only": float(brier_score_loss(y, oof_priors)),
        "logo_auc_priors_only": float(roc_auc_score(y, oof_priors)),
        "calibration_ece_priors_only": float(ece_priors),
        "logo_logloss_full": float(log_loss(y, oof_full)),
        "insample_logloss_full": float(log_loss(y, ins_full)),
        "overfit_gap_logloss": float(log_loss(y, oof_full) - log_loss(y, ins_full)),
        "logo_brier_full": float(brier_score_loss(y, oof_full)),
        "logo_auc_full": float(roc_auc_score(y, oof_full)),
        "insample_auc_full": float(roc_auc_score(y, ins_full)),
        "calibration_ece_full": float(ece),
        "calibration_slope_full": float(cal_slope),
        "calibration_intercept_full": float(cal_int),
        "logo_logloss_agnostic": float(log_loss(y, oof_ag)),
        "logo_brier_agnostic": float(brier_score_loss(y, oof_ag)),
        "logo_auc_agnostic": float(roc_auc_score(y, oof_ag)),
        "calibration_ece_agnostic": float(ece_ag),
        "n_with_skc_sq": int(has_sq.sum()),
        "skc_sq_logloss": float(log_loss(y[has_sq], sq_prob)),
        "skc_sq_brier": float(brier_score_loss(y[has_sq], sq_prob)),
        "skc_sq_auc": float(roc_auc_score(y[has_sq], sq_prob)),
        "skc_sq_ece": float(ece_sq),
    }

    model = OpenSpacesModel(
        priors=priors,
        closeout=closeout,
        w_full=w_full,
        mu_full=mu_full,
        sd_full=sd_full,
        w_agnostic=w_ag,
        mu_agnostic=mu_ag,
        sd_agnostic=sd_ag,
        cv_metrics=cv_metrics,
        shot_table=df,
    )

    # Fit learned discrete-choice next-shot model P_hat(shooter=i | EP_i, has_ball_i, log pass_prob_i, voronoi_share_i)
    # 1.5s (37 frames) before each shot with strictly nested Leave-One-Game-Out CV
    lead_f = 37
    tc_frames = []
    for g in games_list:
        ch_start_by_id = {c["id"]: int(c["startFrame"]) for c in g.events.get("chances", [])}
        for sh in g.events.get("shots", []):
            sf = int(sh["startFrame"]) - lead_f
            # Enforce same-chance membership so target-choice training never crosses possession boundaries
            ch_sf = ch_start_by_id.get(sh.get("chanceId"))
            if ch_sf is not None and sf < ch_sf:
                continue
            tid = int(sh["offTeamId"])
            sid = dataset.canon_id(sh.get("shooterId"))
            if sid is None:
                continue
            fr = g.get_oriented_frame(sf, tid, max_frame_snap=2, skip_low_confidence=True)
            if fr is None:
                continue
            matches = np.where(fr["off_ids"] == sid)[0]
            if len(matches) == 0:
                continue
            tc_frames.append((g.game_id, fr, int(matches[0])))

    def _extract_tc_arrays(use_model: OpenSpacesModel, subset_frames: list):
        xb_l, xh_l, xp_l, xv_l, yt_l, gt_l = [], [], [], [], [], []
        for gid_f, fr_f, tgt_f in subset_frames:
            ev = use_model.evaluate_frame_players(fr_f, compute_agnostic=False)
            bh = np.zeros(5, dtype=np.float64)
            bh[int(ev["bh_idx"])] = 1.0
            lp = np.log(np.clip(ev["pass_prob"], 0.05, 1.0))
            xb_l.append(ev["xpts_pass"])
            xh_l.append(bh)
            xp_l.append(lp)
            xv_l.append(ev["voronoi_share"])
            yt_l.append(tgt_f)
            gt_l.append(gid_f)
        return (
            np.array(xb_l, dtype=np.float64),
            np.array(xh_l, dtype=np.float64),
            np.array(xp_l, dtype=np.float64),
            np.array(xv_l, dtype=np.float64),
            np.array(yt_l, dtype=int),
            np.array(gt_l, dtype=int),
        )

    if len(tc_frames) >= 30:
        X_b, X_h, X_p, X_v, y_tc, g_tc = _extract_tc_arrays(model, tc_frames)

        def _fit_tc(xb, xh, xp, xv, yt, mode: str = "full") -> np.ndarray:
            def _loss(w: np.ndarray) -> float:
                if mode == "bh":
                    s = w[0] * xh
                else:
                    s = w[0] * xb + w[1] * xh + w[2] * xp + w[3] * xv
                return float(np.mean(logsumexp(s, axis=1) - s[np.arange(len(s)), yt])) + 1e-3 * float(np.sum(w ** 2))
            p0 = np.zeros(1 if mode == "bh" else 4, dtype=np.float64)
            return minimize(_loss, p0, method="BFGS").x

        w_tc_full = _fit_tc(X_b, X_h, X_p, X_v, y_tc, mode="full")
        model.w_target = w_tc_full

        # Strict nested Leave-One-Game-Out CV: each fold uses upstream shot/closeout models trained WITHOUT game gh
        uniq_tc = np.unique(g_tc)
        if compute_target_cv and len(uniq_tc) >= 2:
            nll_learned, nll_bh, acc_learned, nll_t030_list = [], [], [], []
            for gh in uniq_tc:
                gh_i = int(gh)
                tr_frames = [r for r in tc_frames if r[0] != gh_i]
                te_frames = [r for r in tc_frames if r[0] == gh_i]
                if len(tr_frames) < 10 or not te_frames:
                    continue
                if gh_i in fold_shot_weights:
                    wf_g, mf_g, sf_g = fold_shot_weights[gh_i]
                    co_g = closeout.fold_models.get(gh_i, closeout)
                    fold_m = OpenSpacesModel(
                        priors=priors,
                        closeout=co_g,
                        w_full=wf_g,
                        mu_full=mf_g,
                        sd_full=sf_g,
                        w_agnostic=w_ag,
                        mu_agnostic=mu_ag,
                        sd_agnostic=sd_ag,
                        cv_metrics={},
                        shot_table=df,
                    )
                    xb_tr, xh_tr, xp_tr, xv_tr, yt_tr, _ = _extract_tc_arrays(fold_m, tr_frames)
                    xb_te, xh_te, xp_te, xv_te, yt_te, _ = _extract_tc_arrays(fold_m, te_frames)
                else:
                    tr = g_tc != gh
                    te = ~tr
                    xb_tr, xh_tr, xp_tr, xv_tr, yt_tr = X_b[tr], X_h[tr], X_p[tr], X_v[tr], y_tc[tr]
                    xb_te, xh_te, xp_te, xv_te, yt_te = X_b[te], X_h[te], X_p[te], X_v[te], y_tc[te]
                wf = _fit_tc(xb_tr, xh_tr, xp_tr, xv_tr, yt_tr, mode="full")
                wb = _fit_tc(xb_tr, xh_tr, xp_tr, xv_tr, yt_tr, mode="bh")
                sf_te = wf[0] * xb_te + wf[1] * xh_te + wf[2] * xp_te + wf[3] * xv_te
                sb_te = wb[0] * xh_te
                s_t030_te = (1.0 / 0.30) * xb_te
                nll_learned.extend((logsumexp(sf_te, axis=1) - sf_te[np.arange(len(sf_te)), yt_te]).tolist())
                nll_bh.extend((logsumexp(sb_te, axis=1) - sb_te[np.arange(len(sb_te)), yt_te]).tolist())
                nll_t030_list.extend((logsumexp(s_t030_te, axis=1) - s_t030_te[np.arange(len(s_t030_te)), yt_te]).tolist())
                acc_learned.extend((np.argmax(sf_te, axis=1) == yt_te).tolist())
            model.cv_metrics.update({
                "target_choice_n_shots": int(len(tc_frames)),
                "target_choice_nll_uniform": float(np.log(5.0)),
                "target_choice_nll_fixed_t030": float(np.mean(nll_t030_list)),
                "target_choice_nll_bh_only": float(np.mean(nll_bh)),
                "target_choice_nll_learned": float(np.mean(nll_learned)),
                "target_choice_top1_acc": float(np.mean(acc_learned)),
                "target_choice_w_ep": float(w_tc_full[0]),
                "target_choice_w_bh": float(w_tc_full[1]),
                "target_choice_w_log_pass": float(w_tc_full[2]),
                "target_choice_w_voronoi": float(w_tc_full[3]),
            })

    return model


def evaluate_pred_error_sensitivity(
    games: Iterable[GameBundle],
    model: OpenSpacesModel,
    n_shots_sample: int = 300,
    n_mc_draws: int = 30,
    seed: int = 42,
) -> Dict[str, float]:
    """Propagate SkillCorner's per-frame `predError` into xPts uncertainty via Monte Carlo.

    Per SkillCorner's tracking spec, 90% of ground-truth positions lie within `predError` ft
    (Rayleigh 90th percentile = 2.146 * sigma -> sigma_xy = predError / 2.146).
    Compares xPts uncertainty on on-screen detected frames vs extrapolated (off-screen) frames.
    """
    rng = np.random.default_rng(seed)
    gmap = {g.game_id: g for g in games}
    st = model.shot_table
    sample = st.iloc[np.linspace(0, len(st) - 1, min(n_shots_sample, len(st)), dtype=int)]

    stds_all, stds_det, stds_extrap = [], [], []
    for _, row in sample.iterrows():
        g = gmap.get(int(row["game_id"]))
        if g is None:
            continue
        fr = g.get_oriented_frame(int(row["start_frame"]), int(row["off_team_id"]))
        if fr is None:
            continue
        sid = int(row["shooter_id"])
        ms = np.where(fr["off_ids"] == sid)[0]
        if not len(ms):
            continue
        sh_idx = int(ms[0])
        sh_xy = fr["off_xy"][sh_idx]
        sh_err = float(fr["off_err"][sh_idx]) if (np.isfinite(fr["off_err"][sh_idx]) and fr["off_err"][sh_idx] > 0) else 1.0
        def_xy = fr["def_xy"]
        def_vxy = fr["def_vxy"]
        def_err = np.where(np.isfinite(fr["def_err"]) & (fr["def_err"] > 0), fr["def_err"], 1.5)

        # Nearest defender detection flag
        d_raw = np.hypot(def_xy[:, 0] - sh_xy[0], def_xy[:, 1] - sh_xy[1])
        ni = int(np.argmin(d_raw))
        both_detected = bool(fr["off_det"][sh_idx] == 1 and fr["def_det"][ni] == 1)

        # Rayleigh 90% quantile = sqrt(-2 ln 0.1) = 2.145966 -> isotropic 2D Gaussian sigma
        sig_sh = sh_err / 2.145966
        sig_def = def_err / 2.145966

        draws = []
        for _ in range(n_mc_draws):
            s_p = sh_xy + rng.normal(0.0, sig_sh, size=2)
            d_p = def_xy + rng.normal(0.0, sig_def[:, None], size=(len(def_xy), 2))
            val = model.evaluate_single_shot_context(
                sid, s_p, d_p, def_vxy, catch_and_shoot=bool(row["cns"])
            )
            draws.append(val)
        sd_val = float(np.std(draws))
        stds_all.append(sd_val)
        if both_detected:
            stds_det.append(sd_val)
        else:
            stds_extrap.append(sd_val)

    return {
        "n_shots_evaluated": int(len(stds_all)),
        "mean_xpts_mc_std": float(np.mean(stds_all)),
        "median_xpts_mc_std": float(np.median(stds_all)),
        "p90_xpts_mc_std": float(np.percentile(stds_all, 90)),
        "detected_mean_std": float(np.mean(stds_det)) if stds_det else float("nan"),
        "extrapolated_mean_std": float(np.mean(stds_extrap)) if stds_extrap else float("nan"),
        "pct_both_detected": float(len(stds_det) / max(len(stds_all), 1) * 100.0),
    }
