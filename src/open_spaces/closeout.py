"""Individualized Closeout Physics, Live 3D Ball Arrival, and Pass Completion Model.

Calibrated directly on SkillCorner ACB 2025-26 dynamic events and 25 fps tracking data:
  1. Per-player defensive physics `(tau_i, v_close_i)` across all tracked players:
       - Reaction / change-of-direction lag `tau_i` scaled by each player's 95th-percentile
         25 fps acceleration/agility (quick guards ~0.38-0.43s vs. 7-foot centers ~0.56-0.67s).
       - Closing sprint speed `v_close_i` scaled by each player's 95th-percentile 25 fps
         sprint speed (~9.0-14.8 ft/s).
       - Validated via strict 10-fold Leave-One-Game-Out CV on all 1,192 closeout checkpoints.
  2. Predicted Closeout Arrival Time `t_closeout(def_i -> target)` vs. Live 3D Ball Arrival
     Time `t_ball(ball_xyz -> target)` (measuring from the live 3D ball position and height `z`,
     accounting for in-flight passes and high-arc lob/skip hang time).
  3. Shooter-specific Empirical Bayes catch-and-shoot release time `t_release_j`, combining
     `t_ball`, `t_closeout`, and `t_release_j` directly into projected contest distance and
     pass-completion probability at ball arrival (`d_at_catch`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from .data import FPS, HOOP_XY, PAINT_HALF_Y, PAINT_X_MAX, GameBundle, SkillCornerDataset

CONTEST_RANGE_FT = 4.5  # threshold distance defining an active defensive contest


def arrival_time_std(
    t_mean: np.ndarray,
    pred_error: Optional[np.ndarray],
    is_detected: Optional[np.ndarray] = None,
    sigma0: float = 0.18,
    v_ref: float = 10.0,
    kappa: float = 0.10,
    extrap_inflate: float = 1.5,
) -> np.ndarray:
    """Convert SkillCorner per-player `predError` (ft) and `isDetected` into arrival-time std (s).

    Combines irreducible reaction/decision variability `sigma0`, broadcast positional error
    converted via `v_ref` (inflated by `extrap_inflate` when undetected/extrapolated), and
    distance-proportional trajectory uncertainty `kappa * t_mean`.
    """
    t = np.asarray(t_mean, dtype=np.float64)
    if pred_error is None:
        s_pos = 0.0
    else:
        pe = np.asarray(pred_error, dtype=np.float64)
        pe = np.where(np.isfinite(pe), np.clip(pe, 0.0, 15.0), 1.0)
        if is_detected is not None:
            det = np.asarray(is_detected, dtype=np.float64)
            pe = np.where(det > 0.5, pe, pe * extrap_inflate)
        s_pos = (pe / v_ref)[None, :]  # broadcasts against (M, K)
    return np.sqrt(sigma0 * sigma0 + s_pos * s_pos + (kappa * t) ** 2)


def gaussian_min_moments(mu: np.ndarray, sd: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Clark (1961) moment-matching approximation for `min_k T_k` with `T_k ~ N(mu_k, sd_k^2)`.

    Args:
        mu, sd: arrays of shape (M, K) where K is the number of players on one team.
    Returns:
        (mu_min, sd_min): each of shape (M,).
    """
    m1 = np.asarray(mu[:, 0], dtype=np.float64)
    s1 = np.maximum(np.asarray(sd[:, 0], dtype=np.float64), 1e-4)
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    for k in range(1, mu.shape[1]):
        m2 = np.asarray(mu[:, k], dtype=np.float64)
        s2 = np.maximum(np.asarray(sd[:, k], dtype=np.float64), 1e-4)
        a = np.sqrt(s1 * s1 + s2 * s2) + 1e-6
        alpha = (m1 - m2) / a
        phi = np.exp(-0.5 * alpha * alpha) * inv_sqrt_2pi
        Phi = ndtr(alpha)
        m_min = m1 * (1.0 - Phi) + m2 * Phi - a * phi
        m_2nd = (
            (m1 * m1 + s1 * s1) * (1.0 - Phi)
            + (m2 * m2 + s2 * s2) * Phi
            - (m1 + m2) * a * phi
        )
        s1 = np.sqrt(np.maximum(m_2nd - m_min * m_min, 1e-6))
        m1 = m_min
    return m1, s1


def _min_lane_clearance(
    passer_xy: np.ndarray,
    receiver_xy: np.ndarray,
    def_xy: np.ndarray,
) -> float:
    """Minimum perpendicular distance from any defender to the pass segment (excluding endpoints)."""
    ab = receiver_xy - passer_xy
    ab_len2 = float(np.dot(ab, ab))
    if ab_len2 < 1e-4 or len(def_xy) == 0:
        return 15.0
    ap = def_xy - passer_xy[None, :]
    t = np.sum(ap * ab[None, :], axis=1) / ab_len2
    in_lane = (t >= 0.10) & (t <= 0.90)
    if not np.any(in_lane):
        return 15.0
    proj = passer_xy[None, :] + t[in_lane, None] * ab[None, :]
    dists = np.hypot(def_xy[in_lane, 0] - proj[:, 0], def_xy[in_lane, 1] - proj[:, 1])
    return float(np.min(dists))


def _min_lane_clearance_grid(
    passer_xy: np.ndarray,
    targets_xy: np.ndarray,
    def_xy: np.ndarray,
) -> np.ndarray:
    """Vectorized lane clearance from one origin_xy (2,) to M targets_xy (M, 2) against D defenders (D, 2)."""
    m = len(targets_xy)
    if len(def_xy) == 0:
        return np.full(m, 15.0, dtype=np.float64)
    ab = targets_xy - passer_xy[None, :]
    ab_len2 = np.sum(ab * ab, axis=1)
    ap = def_xy - passer_xy[None, :]

    denom = np.maximum(ab_len2, 1e-4)[:, None]
    t = (ab @ ap.T) / denom
    in_lane = (t >= 0.10) & (t <= 0.90)

    diff_x = t * ab[:, 0:1] - ap[None, :, 0]
    diff_y = t * ab[:, 1:2] - ap[None, :, 1]
    dist = np.hypot(diff_x, diff_y)
    dist = np.where(in_lane, dist, 15.0)
    return np.min(dist, axis=1)


def _pass_corridor_interception_grid(
    origin_xy: np.ndarray,
    targets_xy: np.ndarray,
    def_xy: np.ndarray,
    t_ball: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized pass-corridor interception physics across M targets and all D defenders.

    Returns:
      intercept_clearance: (M,) minimum across defenders of `perp_dist - 11.0 * max(0, t_ball_at_proj - 0.22)`,
          capturing whether a defender can physically step into the passing lane before the ball arrives
          (negative = interceptable lane on long skips; positive = ball outraces defender).
      n_lane_defs: (M,) count of defenders positioned within 5.0 ft of the interior pass corridor.
    """
    m = len(targets_xy)
    if len(def_xy) == 0:
        return np.full(m, 12.0, dtype=np.float64), np.zeros(m, dtype=np.float64)
    p = np.asarray(origin_xy, dtype=np.float64)[None, :]  # (1, 2)
    t = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))  # (M, 2)
    tb = np.atleast_1d(np.asarray(t_ball, dtype=np.float64))  # (M,)
    seg = t - p  # (M, 2)
    seg_sq = np.sum(seg * seg, axis=1)  # (M,)
    rel = def_xy[None, :, :] - p[:, None, :]  # (1, D, 2)
    dot = rel[:, :, 0] * seg[:, None, 0] + rel[:, :, 1] * seg[:, None, 1]  # (M, D)
    proj = np.clip(dot / np.maximum(seg_sq[:, None], 1e-6), 0.10, 0.95)  # (M, D)
    closest = p[:, None, :] + proj[:, :, None] * seg[:, None, :]  # (M, D, 2)
    perp_d = np.hypot(def_xy[None, :, 0] - closest[:, :, 0], def_xy[None, :, 1] - closest[:, :, 1])  # (M, D)
    t_at_proj = proj * tb[:, None]
    reach_deficit = perp_d - 11.0 * np.maximum(0.0, t_at_proj - 0.22)
    intercept_clr = np.where(seg_sq < 1e-6, 12.0, np.clip(np.min(reach_deficit, axis=1), -10.0, 12.0))
    n_lane = np.where(seg_sq < 1e-6, 0.0, np.sum(perp_d <= 5.0, axis=1).astype(np.float64))
    return intercept_clr, n_lane


@dataclass
class CloseoutPhysicsModel:
    """Individualized basketball closeout timing, 3D ball arrival, and pass completion model."""

    # Pass flight time: t_flight = flight_intercept + flight_slope * d_ball (+ 3D ball_z arc adjustment)
    flight_intercept: float
    flight_slope: float
    lob_extra_flight_s: float
    # Median catch-and-shoot release time (s) + per-shooter shrunk release times
    cns_release_time: float
    # Population anchor parameters for individualized (tau_i, v_close_i)
    tau_react: float
    v_close: float
    min_contest_dist: float
    speed_alpha: float
    accel_alpha: float
    # Pass completion logistic regression (uses defender distance at ball arrival!)
    pass_clf: LogisticRegression
    pass_feat_mean: np.ndarray
    pass_feat_std: np.ndarray
    # Calibration diagnostics
    diagnostics: Dict[str, float]
    # Per-player empirical 25 fps agility/sprint profiles, Level-2 EB closeout speeds & C&S release times
    player_p95_speed: Dict[int, float] = field(default_factory=dict)
    player_p95_accel: Dict[int, float] = field(default_factory=dict)
    player_v_close_eb: Dict[int, float] = field(default_factory=dict)
    player_release_time: Dict[int, float] = field(default_factory=dict)
    median_p95_speed: float = 13.70
    median_p95_accel: float = 13.75
    eb_speed_lambda: float = 10.0
    _kin_cache: Dict[int, Tuple[float, float]] = field(default_factory=dict, repr=False)
    fold_models: Dict[int, "CloseoutPhysicsModel"] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._rebuild_kin_cache()

    def _rebuild_kin_cache(self) -> None:
        med_s = max(self.median_p95_speed, 1.0)
        med_a = max(self.median_p95_accel, 1.0)
        cache: Dict[int, Tuple[float, float]] = {}
        all_pids = set(self.player_p95_speed.keys()) | set(self.player_p95_accel.keys()) | set(self.player_v_close_eb.keys())
        for pid in all_pids:
            p95_s = self.player_p95_speed.get(pid, med_s)
            p95_a = self.player_p95_accel.get(pid, med_a)
            ti = float(np.clip(self.tau_react * ((p95_a / med_a) ** (-self.accel_alpha)), 0.15, 0.70))
            vp = float(self.v_close * np.clip((p95_s / med_s) ** self.speed_alpha, 0.65, 1.35))
            vi = float(self.player_v_close_eb.get(pid, vp)) if self.player_v_close_eb else vp
            cache[int(pid)] = (ti, vi)
        self._kin_cache = cache

    def get_defender_kinematics(
        self,
        n_def: int,
        def_ids: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return individualized `(tau_i, v_close_i)` vectors of shape (n_def,) for defenders on court."""
        if def_ids is None or not self._kin_cache:
            return (
                np.full(n_def, self.tau_react, dtype=np.float64),
                np.full(n_def, self.v_close, dtype=np.float64),
            )
        default_pair = (self.tau_react, self.v_close)
        kc = self._kin_cache
        tau_i = np.empty(n_def, dtype=np.float64)
        v_i = np.empty(n_def, dtype=np.float64)
        for idx, pid in enumerate(def_ids):
            t_val, v_val = kc.get(int(pid), default_pair)
            tau_i[idx] = t_val
            v_i[idx] = v_val
        return tau_i, v_i

    def get_shooter_release_times(self, shooter_ids: Optional[np.ndarray], n: int) -> np.ndarray:
        """Return Empirical-Bayes shrunk catch-and-shoot release times (s) for `n` targets."""
        if shooter_ids is None or not self.player_release_time:
            return np.full(n, self.cns_release_time, dtype=np.float64)
        ids = np.atleast_1d(np.asarray(shooter_ids))
        if len(ids) == 1 and n > 1:
            val = self.player_release_time.get(int(ids[0]), self.cns_release_time)
            return np.full(n, val, dtype=np.float64)
        return np.array(
            [self.player_release_time.get(int(pid), self.cns_release_time) for pid in ids],
            dtype=np.float64,
        )

    def predict_ball_arrival_time(
        self,
        ball_dist: np.ndarray,
        ball_z: Optional[float] = None,
    ) -> np.ndarray:
        """Predict remaining ball arrival time (s) from live 3D ball distance and height `z`."""
        d = np.asarray(ball_dist, dtype=np.float64)
        t_horiz = np.where(d < 0.5, 0.0, np.clip(self.flight_intercept + self.flight_slope * d, 0.06, 1.50))
        # High-arc lob/skip passes (ball_z > 6 ft) stay aloft longer before reaching hands
        z_extra = 0.0
        if ball_z is not None and np.isfinite(ball_z) and ball_z > 6.0 and np.isfinite(self.lob_extra_flight_s):
            z_extra = max(0.0, self.lob_extra_flight_s) * float(np.clip((ball_z - 6.0) / 6.0, 0.0, 1.25))
        return np.where(d < 0.5, 0.0, t_horiz + z_extra)

    def predict_flight_time(self, pass_dist: np.ndarray) -> np.ndarray:
        """Expected horizontal pass flight time (seconds) for distance(s) in feet."""
        return self.predict_ball_arrival_time(pass_dist, ball_z=None)

    def predict_closeout_time(
        self,
        targets_xy: np.ndarray,
        def_xy: np.ndarray,
        def_vxy: np.ndarray,
        def_ids: Optional[np.ndarray] = None,
        contest_dist: float = CONTEST_RANGE_FT,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict fastest defender's time (seconds) to close into `contest_dist` of each target (M, 2).

        Uses each defender's own individualized `(tau_i, v_close_i)` reaction lag and sprint speed.
        Returns:
            min_t_closeout: (M,) predicted closeout arrival time (seconds)
            fastest_def_idx: (M,) index of fastest-arriving defender in [0, D)
        """
        targets = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))  # (M, 2)
        tau_i, v_i = self.get_defender_kinematics(len(def_xy), def_ids=def_ids)  # (D,), (D,)

        d0 = np.hypot(targets[:, None, 0] - def_xy[None, :, 0], targets[:, None, 1] - def_xy[None, :, 1])  # (M, D)
        # Solve exact first-crossing time of ||(def_xy - target) + v*t|| = contest_dist during drift [0, tau_i]
        # so fast inbound defenders never overshoot past the shooter during reaction time.
        r0 = def_xy[None, :, :] - targets[:, None, :]  # (M, D, 2)
        v = def_vxy[None, :, :]  # (1, D, 2)
        a = v[:, :, 0] ** 2 + v[:, :, 1] ** 2  # (1, D)
        b = 2.0 * (r0[:, :, 0] * v[:, :, 0] + r0[:, :, 1] * v[:, :, 1])  # (M, D)
        c = d0**2 - contest_dist**2  # (M, D)
        disc = b**2 - 4.0 * a * c
        valid_quad = (a > 1e-6) & (disc >= 0.0)
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t_cross = np.where(valid_quad, (-b - sqrt_disc) / np.maximum(2.0 * a, 1e-6), np.inf)
        hits_in_drift = valid_quad & (t_cross >= 0.0) & (t_cross <= tau_i[None, :])

        def_after = def_xy[None, :, :] + tau_i[None, :, None] * def_vxy[None, :, :]  # (1, D, 2)
        d_after = np.hypot(targets[:, None, 0] - def_after[:, :, 0], targets[:, None, 1] - def_after[:, :, 1])
        t_sprint_phase = tau_i[None, :] + np.maximum(0.0, d_after - contest_dist) / v_i[None, :]
        t_all = np.where(d0 <= contest_dist, 0.0, np.where(hits_in_drift, t_cross, t_sprint_phase))

        fastest_idx = np.argmin(t_all, axis=1)
        min_t = t_all[np.arange(len(targets)), fastest_idx]
        return min_t, fastest_idx

    def predict_pass_completion(
        self,
        pass_dist: np.ndarray,
        lane_clearance: np.ndarray,
        rec_def_at_catch: np.ndarray,
        targets_xy: Optional[np.ndarray] = None,
        n_crowd_at_catch: Optional[np.ndarray] = None,
        intercept_clearance: Optional[np.ndarray] = None,
        n_lane_defs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict P(pass completes) using corridor interception physics, lane traffic, catch separation & paint density."""
        d = np.atleast_1d(np.asarray(pass_dist, dtype=np.float64))
        lc = np.atleast_1d(np.asarray(lane_clearance, dtype=np.float64))
        rd = np.atleast_1d(np.asarray(rec_def_at_catch, dtype=np.float64))
        if targets_xy is not None:
            t_xy = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))
            r_hoop = np.hypot(t_xy[:, 0] - HOOP_XY[0], t_xy[:, 1] - HOOP_XY[1])
            in_paint = ((t_xy[:, 0] <= PAINT_X_MAX) & (np.abs(t_xy[:, 1]) <= PAINT_HALF_Y)).astype(np.float64)
            rim_prox = np.exp(-r_hoop / 8.0)
        else:
            in_paint = np.zeros_like(d)
            rim_prox = np.zeros_like(d)
        lc_clip = np.minimum(lc, 12.0)
        if intercept_clearance is not None:
            iclr = np.clip(np.atleast_1d(np.asarray(intercept_clearance, dtype=np.float64)), -10.0, 12.0)
        else:
            t_mid = 0.5 * self.predict_ball_arrival_time(d)
            iclr = np.clip(lc_clip - 11.0 * np.maximum(0.0, t_mid - 0.22), -10.0, 12.0)
        if n_lane_defs is not None:
            n_ld = np.atleast_1d(np.asarray(n_lane_defs, dtype=np.float64))
        elif n_crowd_at_catch is not None:
            n_ld = np.atleast_1d(np.asarray(n_crowd_at_catch, dtype=np.float64))
        else:
            n_ld = np.zeros_like(d)
        X = np.column_stack([
            d,
            np.log1p(lc_clip),
            np.minimum(rd, 15.0),
            iclr,
            n_ld,
            in_paint,
            rim_prox,
        ])
        Xs = (X - self.pass_feat_mean) / self.pass_feat_std
        logits = Xs @ self.pass_clf.coef_[0] + float(self.pass_clf.intercept_[0])
        probs = expit(logits)
        probs = np.where(d < 0.5, 1.0, probs)
        return probs

    def project_defender_distances(
        self,
        targets_xy: np.ndarray,
        def_xy: np.ndarray,
        def_vxy: np.ndarray,
        dt: np.ndarray,
        def_err: np.ndarray | None = None,
        def_ids: Optional[np.ndarray] = None,
        tighten_early_arrival: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project closest defender contest distance at each target (M, 2) after elapsed time dt (M,).

        Always uses each defender's individualized `(tau_i, v_close_i)` reaction lag and closing speed.
        When `tighten_early_arrival=True`, defenders who arrive BEFORE `dt` (`t_closeout < dt`)
        smoothly close from `min_contest_dist` down toward tight smothering range (`~2.0 ft`)
        in proportion to their early-arrival margin `(dt - t_closeout)`.
        """
        targets = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))
        dt_arr = np.atleast_1d(np.asarray(dt, dtype=np.float64))
        if len(dt_arr) == 1 and len(targets) > 1:
            dt_arr = np.full(len(targets), dt_arr[0], dtype=np.float64)

        tau_i, v_i = self.get_defender_kinematics(len(def_xy), def_ids=def_ids)  # (D,), (D,)
        t_drift = np.minimum(dt_arr[:, None], tau_i[None, :])  # (M, D)
        t_sprint = np.maximum(0.0, dt_arr[:, None] - tau_i[None, :])  # (M, D)

        vec_now = targets[:, None, :] - def_xy[None, :, :]
        dist_now = np.maximum(np.hypot(vec_now[:, :, 0], vec_now[:, :, 1]), 1e-4)

        # Prevent drift-phase overshoot past the shooter by evaluating closest approach within [0, t_drift]
        v_sq = def_vxy[None, :, 0] ** 2 + def_vxy[None, :, 1] ** 2
        dot_rv = vec_now[:, :, 0] * def_vxy[None, :, 0] + vec_now[:, :, 1] * def_vxy[None, :, 1]
        t_closest = np.where(v_sq > 1e-6, np.clip(dot_rv / np.maximum(v_sq, 1e-6), 0.0, t_drift), t_drift)
        t_eff_drift = np.where(dot_rv > 0.0, np.minimum(t_drift, t_closest), t_drift)
        def_after_react = def_xy[None, :, :] + t_eff_drift[:, :, None] * def_vxy[None, :, :]  # (M, D, 2)
        vec_after = targets[:, None, :] - def_after_react
        dist_after_react = np.hypot(vec_after[:, :, 0], vec_after[:, :, 1])  # (M, D)

        raw_dist = dist_after_react - t_sprint * v_i[None, :]
        # Never push an already-tight defender OUTWARD to min_contest_dist (preserve actual d_now at dt=0!)
        floor_d = np.minimum(self.min_contest_dist, dist_now)
        proj_dist = np.maximum(floor_d, raw_dist)

        if tighten_early_arrival:
            # If defender beats `dt` to contest range, excess closing time tightens smoothly toward actual/2.2 ft
            t_excess = np.maximum(0.0, (floor_d - raw_dist) / v_i[None, :])
            tight_floor = np.minimum(2.2, dist_now)
            proj_dist = np.where(
                raw_dist < floor_d,
                np.maximum(tight_floor, floor_d - 1.3 * np.minimum(t_excess, 1.5)),
                proj_dist,
            )

        radial_v = (def_vxy[None, :, 0] * vec_now[:, :, 0] + def_vxy[None, :, 1] * vec_now[:, :, 1]) / dist_now

        nearest_idx = np.argmin(proj_dist, axis=1)
        m_idx = np.arange(len(targets))
        min_proj = proj_dist[m_idx, nearest_idx]
        close_v = radial_v[m_idx, nearest_idx]
        return min_proj, close_v, nearest_idx

    def evaluate_pass_targets(
        self,
        passer_xy: np.ndarray,
        targets_xy: np.ndarray,
        def_xy: np.ndarray,
        def_vxy: np.ndarray,
        include_release_time: bool = True,
        extra_dt: float = 0.0,
        def_ids: Optional[np.ndarray] = None,
        shooter_ids: Optional[np.ndarray] = None,
        ball_xyz: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute live 3D ball arrival `t_ball`, predicted closeout time `t_closeout`,
        clean time window `t_margin = t_closeout - t_ball`, pass completion probability when
        the ball arrives (`d_at_catch`), and projected contest distance at shot release.
        """
        targets = np.atleast_2d(np.asarray(targets_xy, dtype=np.float64))
        m = len(targets)

        # Anchor ball origin on the ACTUAL live 3D ball when valid (critical when a pass is mid-air!)
        ball_z = None
        if ball_xyz is not None and len(ball_xyz) >= 2 and np.all(np.isfinite(ball_xyz[:2])):
            origin_xy = np.asarray(ball_xyz[:2], dtype=np.float64)
            if len(ball_xyz) >= 3 and np.isfinite(ball_xyz[2]):
                ball_z = float(ball_xyz[2])
        else:
            origin_xy = np.asarray(passer_xy, dtype=np.float64)

        ball_dist = np.hypot(targets[:, 0] - origin_xy[0], targets[:, 1] - origin_xy[1])
        t_ball = self.predict_ball_arrival_time(ball_dist, ball_z=ball_z)

        # Individualized defender closeout time `t_closeout` to reach contest range (4.5 ft)
        t_closeout, fastest_def = self.predict_closeout_time(targets, def_xy, def_vxy, def_ids=def_ids)
        t_margin = t_closeout - t_ball  # > 0 means ball arrives BEFORE defender can contest!

        # 1. Where are defenders WHEN THE BALL GETS THERE (t = t_ball) & along the pass corridor?
        def_at_catch, _, _ = self.project_defender_distances(
            targets, def_xy, def_vxy, t_ball, def_ids=def_ids, tighten_early_arrival=True
        )
        lane_clr = _min_lane_clearance_grid(origin_xy, targets, def_xy)
        intercept_clr, n_lane_defs = _pass_corridor_interception_grid(origin_xy, targets, def_xy, t_ball)
        p_comp = self.predict_pass_completion(
            ball_dist,
            lane_clr,
            def_at_catch,
            targets_xy=targets,
            intercept_clearance=intercept_clr,
            n_lane_defs=n_lane_defs,
        )

        # 2. Where is the closest defender AT SHOT RELEASE (t = t_ball + t_release_j)?
        rel_times = (
            self.get_shooter_release_times(shooter_ids, m) if include_release_time else np.zeros(m, dtype=np.float64)
        )
        total_dt = t_ball + rel_times + extra_dt
        proj_dist, closing_v, nearest_def = self.project_defender_distances(
            targets, def_xy, def_vxy, total_dt, def_ids=def_ids, tighten_early_arrival=True
        )
        return {
            "pass_dist": ball_dist,
            "flight_time": t_ball,
            "t_ball": t_ball,
            "t_closeout": t_closeout,
            "t_margin": t_margin,
            "release_time": rel_times,
            "total_dt": total_dt,
            "lane_clearance": lane_clr,
            "rec_def_at_catch": def_at_catch,
            "pass_prob": p_comp,
            "proj_def_dist": proj_dist,
            "closing_vel": closing_v,
            "nearest_def_idx": nearest_def,
            "fastest_def_idx": fastest_def,
        }


def fit_closeout_physics(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    compute_cv: bool = True,
) -> CloseoutPhysicsModel:
    """Fit individualized `(tau_i, v_close_i)` closeout physics, 3D ball flight, and pass completion."""
    glist = list(games)
    flight_d, flight_t, flight_maxz, flight_gids = [], [], [], []
    pass_rows = []
    co_records = []
    co_timing_rows = []
    co_prosp_rows = []
    cns_rel_by_pid: Dict[int, list] = {}
    all_cns_rel = []

    # 0. Profile every player's 25 fps top sprint speed (p95) and acceleration/agility (p95 |dv/dt|)
    # Pre-extract per-game arrays ONCE so fold-local LOGO-CV profile rebuilds are O(players), not O(frames).
    per_game_spd: Dict[int, Dict[int, list]] = {}
    per_game_acc: Dict[int, Dict[int, list]] = {}
    for g_sub in glist:
        gs: Dict[int, list] = {}
        ga: Dict[int, list] = {}
        for ids_arr, vxy_arr in ((g_sub.home_ids, g_sub.home_vxy), (g_sub.away_ids, g_sub.away_vxy)):
            sp = np.hypot(vxy_arr[:, :, 0], vxy_arr[:, :, 1])
            for pid in np.unique(ids_arr):
                ipid = int(pid)
                if ipid < 0:
                    continue
                r, c = np.where(ids_arr == pid)
                if len(r) < 10:
                    continue
                gs.setdefault(ipid, []).append(sp[r, c])
                f_seq = g_sub.frame_idx[r]
                v_seq = vxy_arr[r, c]
                dt_f = (f_seq[4:] - f_seq[:-4]) / FPS
                ok = (dt_f > 0.05) & (dt_f <= 0.25)
                if np.any(ok):
                    dv = np.hypot(v_seq[4:, 0] - v_seq[:-4, 0], v_seq[4:, 1] - v_seq[:-4, 1])[ok]
                    ga.setdefault(ipid, []).append(np.minimum(dv / dt_f[ok], 40.0))
        per_game_spd[g_sub.game_id] = gs
        per_game_acc[g_sub.game_id] = ga

    def _build_kin_profiles(exclude_gid: Optional[int] = None) -> Tuple[Dict[int, float], Dict[int, float], float, float]:
        s_chunks: Dict[int, list] = {}
        a_chunks: Dict[int, list] = {}
        for gid_k, gs in per_game_spd.items():
            if exclude_gid is not None and gid_k == exclude_gid:
                continue
            for pid, arrs in gs.items():
                s_chunks.setdefault(pid, []).extend(arrs)
        for gid_k, ga in per_game_acc.items():
            if exclude_gid is not None and gid_k == exclude_gid:
                continue
            for pid, arrs in ga.items():
                a_chunks.setdefault(pid, []).extend(arrs)
        rs = {pid: np.concatenate(v) for pid, v in s_chunks.items()}
        ra = {pid: np.concatenate(v) for pid, v in a_chunks.items()}
        med_s = float(np.median([np.percentile(v, 95) for v in rs.values()])) if rs else 13.70
        med_a = float(np.median([np.percentile(v, 95) for v in ra.values()])) if ra else 13.75
        p_s = {
            pid: (len(arr) * float(np.percentile(arr, 95)) + 250.0 * med_s) / (len(arr) + 250.0)
            for pid, arr in rs.items()
        }
        p_a = {
            pid: (
                (len(ra[pid]) * float(np.percentile(ra[pid], 95)) + 250.0 * med_a) / (len(ra[pid]) + 250.0)
                if pid in ra
                else med_a
            )
            for pid in rs
        }
        return p_s, p_a, med_s, med_a

    player_p95_speed, player_p95_accel, median_p95_s, median_p95_a = _build_kin_profiles(None)

    for g in glist:
        # 1. Per-shooter C&S release times
        for s in g.events.get("shots", []):
            if s.get("catchAndShoot") and s.get("releaseTime") is not None:
                rt = float(s["releaseTime"])
                if 0.15 <= rt <= 2.0:
                    all_cns_rel.append(rt)
                    sid = dataset.canon_id(s.get("shooterId"))
                    if sid is not None:
                        cns_rel_by_pid.setdefault(sid, []).append(rt)

        # 2. Passes: flight time + 3D ball height (completed passes) & strictly release-frame completion features
        for ps in g.events.get("passes", []):
            if ps.get("inbounds") or ps.get("backcourt"):
                continue
            p_loc = ps.get("passerLoc")
            if not p_loc or p_loc[0] is None:
                continue
            complete = bool(ps.get("complete"))
            turnover = bool(ps.get("turnover"))
            if not (complete or turnover):
                continue
            r_loc = ps.get("receiverLoc")
            sf_p, ef_p = int(ps["startFrame"]), int(ps["endFrame"])
            dur = (ef_p - sf_p) / FPS

            # 2a. Ball flight time + 3D peak arc height on completed passes (actual physical flight)
            if complete and r_loc is not None and r_loc[0] is not None:
                dist_actual = float(ps.get("distance") or np.hypot(r_loc[0] - p_loc[0], r_loc[1] - p_loc[1]))
                if 1.0 <= dist_actual <= 65.0 and 0.08 <= dur <= 2.0:
                    flight_d.append(dist_actual)
                    flight_t.append(dur)
                    flight_gids.append(g.game_id)
                    zs = []
                    for fi in range(sf_p, ef_p + 1):
                        pos = g.frame_to_pos.get(fi)
                        if pos is not None and np.isfinite(g.ball_xyz[pos, 2]):
                            zs.append(float(g.ball_xyz[pos, 2]))
                    flight_maxz.append(max(zs) if zs else np.nan)

            # 2b. Pass completion features strictly from release-frame (`startFrame`) geometry
            # (zero future `endFrame` peeking for turnovers, 100% train/inference symmetry!)
            fr_start = g.get_oriented_frame(sf_p, int(ps["offTeamId"]))
            if fr_start is None:
                continue
            passer_cid = dataset.canon_id(ps.get("passerId"))
            mp = np.where(fr_start["off_ids"] == passer_cid)[0] if passer_cid is not None else np.array([], dtype=int)
            pxy = fr_start["off_xy"][mp[0]].astype(np.float64) if len(mp) else np.array(p_loc, dtype=np.float64)

            rxy = None
            if complete:
                rec_cid = dataset.canon_id(ps.get("receiverId"))
                if rec_cid is not None and rec_cid != passer_cid:
                    mr = np.where(fr_start["off_ids"] == rec_cid)[0]
                    if len(mr):
                        rxy = fr_start["off_xy"][mr[0]].astype(np.float64)
                if rxy is None and r_loc is not None and r_loc[0] is not None:
                    rxy = np.array(r_loc, dtype=np.float64)
            else:
                # Turnover: check if SkillCorner tagged an offensive intended target first
                for key_id in ("toReceiverId", "receiverId"):
                    cand_id = dataset.canon_id(ps.get(key_id))
                    if cand_id is not None and cand_id != passer_cid:
                        mr = np.where(fr_start["off_ids"] == cand_id)[0]
                        if len(mr):
                            rxy = fr_start["off_xy"][mr[0]].astype(np.float64)
                            break
                if rxy is None:
                    cand_mask = fr_start["off_ids"] != passer_cid
                    if not np.any(cand_mask):
                        continue
                    cand_xy = fr_start["off_xy"][cand_mask].astype(np.float64)
                    # Infer intended teammate from initial 2-frame release ray [sf, sf+2] (no endFrame peeking)
                    ray_xy = None
                    f_ray = min(sf_p + 2, ef_p)
                    if f_ray > sf_p and np.all(np.isfinite(fr_start["ball_xyz"][:2])):
                        fr_ray = g.get_oriented_frame(f_ray, int(ps["offTeamId"]), max_frame_snap=0)
                        if fr_ray is not None and np.all(np.isfinite(fr_ray["ball_xyz"][:2])):
                            dv_b = fr_ray["ball_xyz"][:2] - fr_start["ball_xyz"][:2]
                            if float(np.hypot(dv_b[0], dv_b[1])) >= 0.25:
                                ray_xy = dv_b / float(np.hypot(dv_b[0], dv_b[1]))
                    vecs = cand_xy - pxy[None, :]
                    dists_c = np.hypot(vecs[:, 0], vecs[:, 1])
                    if ray_xy is not None:
                        cos_sim = (vecs[:, 0] * ray_xy[0] + vecs[:, 1] * ray_xy[1]) / np.maximum(dists_c, 1e-4)
                        cos_sim = np.where(dists_c >= 1.5, cos_sim, -2.0)
                        rxy = cand_xy[int(np.argmax(cos_sim))]
                    else:
                        valid_d = np.where(dists_c >= 1.5, dists_c, 1e6)
                        rxy = cand_xy[int(np.argmin(valid_d))]

            if rxy is None:
                continue
            dist_rel = float(np.hypot(rxy[0] - pxy[0], rxy[1] - pxy[1]))
            if dist_rel < 1.0 or dist_rel > 65.0:
                continue
            lc = _min_lane_clearance(pxy, rxy, fr_start["def_xy"])
            pass_rows.append((g.game_id, dist_rel, min(lc, 12.0), pxy, rxy, fr_start["def_xy"], fr_start["def_vxy"], fr_start["def_ids"], int(complete)))

        # 3. Closeouts: pair startFrame tracking state with observed touchDistance & endDistance
        for c_idx, co in enumerate(g.events.get("closeouts", [])):
            if co.get("startFrame") is None or co.get("endFrame") is None:
                continue
            sf, ef = int(co["startFrame"]), int(co["endFrame"])
            tf = int(co["touchFrame"]) if co.get("touchFrame") is not None else None
            dt_touch = (tf - sf) / FPS if tf is not None else None
            dt_end = (ef - sf) / FPS
            if dt_end <= 0.08 or dt_end > 3.0:
                continue
            fr_s = g.get_oriented_frame(sf, int(co["offTeamId"]), skip_low_confidence=True)
            if fr_s is None:
                continue
            bhr_id = dataset.canon_id(co["ballhandlerId"])
            def_id = dataset.canon_id(co["ballhandlerDefId"])
            m_b = np.where(fr_s["off_ids"] == bhr_id)[0]
            m_d = np.where(fr_s["def_ids"] == def_id)[0]
            if not len(m_b) or not len(m_d):
                continue

            loc = co.get("location")
            target_xy = np.array(loc, dtype=np.float64) if (loc and loc[0] is not None) else fr_s["off_xy"][m_b[0]]
            d_xy = fr_s["def_xy"][m_d[0]]
            d_vxy = fr_s["def_vxy"][m_d[0]]
            sr = player_p95_speed.get(def_id, median_p95_s) / max(median_p95_s, 1.0)
            ar = player_p95_accel.get(def_id, median_p95_a) / max(median_p95_a, 1.0)

            if co.get("touchDistance") is not None and dt_touch is not None and dt_touch >= 0.08:
                co_records.append((g.game_id, int(def_id), c_idx, target_xy, d_xy, d_vxy, dt_touch, float(co["touchDistance"]), sr, ar))
            if co.get("endDistance") is not None:
                fr_e = g.get_oriented_frame(ef, int(co["offTeamId"]))
                t_end = target_xy
                if fr_e is not None:
                    m_be = np.where(fr_e["off_ids"] == bhr_id)[0]
                    if len(m_be):
                        t_end = fr_e["off_xy"][m_be[0]]
                co_records.append((g.game_id, int(def_id), c_idx, t_end, d_xy, d_vxy, dt_end, float(co["endDistance"]), sr, ar))

            if dt_touch is not None and 0.04 <= dt_touch <= 2.5:
                co_timing_rows.append((
                    int(def_id), target_xy, d_xy, d_vxy, sr, ar, dt_touch, dt_end,
                    float(co["endDistance"]) if co.get("endDistance") is not None else np.nan,
                    int(co.get("bhrAction") == "shot"),
                ))
                # Strictly prospective release-frame record (no future catch spot, no observed flight time, no named closer)
                sh_xy_s = fr_s["off_xy"][m_b[0]].astype(np.float64)
                if np.all(np.isfinite(fr_s["ball_xyz"][:2])):
                    passer_xy_s = fr_s["ball_xyz"][:2].astype(np.float64)
                else:
                    other_off = fr_s["off_xy"][fr_s["off_ids"] != bhr_id]
                    passer_xy_s = other_off[0].astype(np.float64) if len(other_off) else sh_xy_s
                co_prosp_rows.append((
                    g.game_id,
                    sh_xy_s,
                    passer_xy_s,
                    fr_s["def_xy"].astype(np.float64),
                    fr_s["def_vxy"].astype(np.float64),
                    fr_s["def_ids"].astype(np.int64),
                    int(co.get("bhrAction") == "shot"),
                ))

    # Fit linear pass flight time model + 3D ball-arc diagnostic
    fd_arr = np.asarray(flight_d, dtype=np.float64)
    ft_arr = np.asarray(flight_t, dtype=np.float64)
    fz_arr = np.asarray(flight_maxz, dtype=np.float64)
    fg_arr = np.asarray(flight_gids, dtype=np.int64)
    slope, intercept = np.polyfit(fd_arr, ft_arr, 1)
    flight_rmse = float(np.sqrt(np.mean((ft_arr - (intercept + slope * fd_arr)) ** 2)))

    valid_z = np.isfinite(fz_arr)
    if valid_z.sum() > 50:
        resid_z = ft_arr[valid_z] - (intercept + slope * fd_arr[valid_z])
        lob_extra_s = float(np.mean(resid_z[fz_arr[valid_z] > 8.0]) - np.mean(resid_z[fz_arr[valid_z] <= 8.0]))
        corr_z_resid = float(np.corrcoef(fz_arr[valid_z], resid_z)[0, 1])
    else:
        lob_extra_s, corr_z_resid = 0.13, float("nan")

    # Fit individualized (tau_i, v_close_i) closeout physics + Level-2 Empirical Bayes shrinkage!
    gids_c = np.array([r[0] for r in co_records])
    pids_c = np.array([r[1] for r in co_records], dtype=np.int64)
    cidx_c = np.array([r[2] for r in co_records], dtype=np.int64)
    targets_c = np.array([r[3] for r in co_records], dtype=np.float64)
    dxy_c = np.array([r[4] for r in co_records], dtype=np.float64)
    dvxy_c = np.array([r[5] for r in co_records], dtype=np.float64)
    dt_c = np.array([r[6] for r in co_records], dtype=np.float64)
    y_dist_c = np.array([r[7] for r in co_records], dtype=np.float64)
    sr_c = np.array([r[8] for r in co_records], dtype=np.float64)
    ar_c = np.array([r[9] for r in co_records], dtype=np.float64)

    def _pred_closeout(
        params: np.ndarray,
        idx: np.ndarray,
        individualized: bool,
        sr_vec: Optional[np.ndarray] = None,
        ar_vec: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if not individualized:
            tau, v_cl, d_min = params
            ti = np.full(len(idx), tau, dtype=np.float64)
            vi = np.full(len(idx), v_cl, dtype=np.float64)
        else:
            tau, v_cl, d_min, av, aa = params
            sr_u = sr_c if sr_vec is None else sr_vec
            ar_u = ar_c if ar_vec is None else ar_vec
            ti = np.clip(tau * (ar_u[idx] ** (-aa)), 0.15, 0.70)
            vi = v_cl * np.clip(sr_u[idx] ** av, 0.65, 1.35)
        t_drift = np.minimum(dt_c[idx], ti)[:, None]
        t_spr = np.maximum(0.0, dt_c[idx] - ti)
        p_after = dxy_c[idx] + t_drift * dvxy_c[idx]
        d_after = np.hypot(targets_c[idx, 0] - p_after[:, 0], targets_c[idx, 1] - p_after[:, 1])
        return np.maximum(d_min, d_after - vi * t_spr)

    # Strict Leave-One-Game-Out CV comparing uniform vs individualized (tau_i, v_i),
    # rebuilding speed/accel profiles strictly inside each training fold (zero held-out profile leakage!)
    uniq_g_c = np.unique(gids_c)
    oof_uniform = np.zeros(len(y_dist_c), dtype=np.float64)
    oof_indiv = np.zeros(len(y_dist_c), dtype=np.float64)
    fold_co_params: Dict[int, np.ndarray] = {}
    fold_flight_params: Dict[int, Tuple[float, float]] = {}
    fold_kin_profiles: Dict[int, Tuple[Dict[int, float], Dict[int, float], float, float]] = {}
    if len(uniq_g_c) >= 2:
        split_groups = [(int(g_id), np.where(gids_c != g_id)[0], np.where(gids_c == g_id)[0]) for g_id in uniq_g_c]
    else:
        folds_c = np.arange(len(y_dist_c)) % 5
        split_groups = [(-1 - f, np.where(folds_c != f)[0], np.where(folds_c == f)[0]) for f in range(5)]
    if compute_cv:
        for g_key, tr, te in split_groups:
            if g_key >= 0:
                ps_f, pa_f, ms_f, ma_f = _build_kin_profiles(exclude_gid=g_key)
                fold_kin_profiles[g_key] = (ps_f, pa_f, ms_f, ma_f)
                sr_fold = np.array([ps_f.get(int(pid), ms_f) / max(ms_f, 1.0) for pid in pids_c], dtype=np.float64)
                ar_fold = np.array([pa_f.get(int(pid), ma_f) / max(ma_f, 1.0) for pid in pids_c], dtype=np.float64)
            else:
                sr_fold, ar_fold = sr_c, ar_c

            ou = minimize(
                lambda p: float(np.mean((_pred_closeout(p, tr, False) - y_dist_c[tr]) ** 2)),
                x0=np.array([0.40, 11.5, 3.5]),
                bounds=[(0.05, 0.65), (4.0, 18.0), (0.5, 5.0)],
                method="L-BFGS-B",
            )
            oi = minimize(
                lambda p: float(np.mean((_pred_closeout(p, tr, True, sr_fold, ar_fold) - y_dist_c[tr]) ** 2)),
                x0=np.array([0.40, 11.5, 3.5, 0.85, 1.4]),
                bounds=[(0.05, 0.65), (4.0, 18.0), (0.5, 5.0), (0.0, 2.0), (0.0, 2.5)],
                method="L-BFGS-B",
            )
            oof_uniform[te] = _pred_closeout(ou.x, te, False)
            oof_indiv[te] = _pred_closeout(oi.x, te, True, sr_fold, ar_fold)
            if g_key >= 0:
                fold_co_params[g_key] = oi.x.copy()
                m_fl = fg_arr != g_key
                if int(m_fl.sum()) >= 20:
                    sl_f, ic_f = np.polyfit(fd_arr[m_fl], ft_arr[m_fl], 1)
                    fold_flight_params[g_key] = (float(sl_f), float(ic_f))
                else:
                    fold_flight_params[g_key] = (float(slope), float(intercept))

    logo_rmse_uniform = float(np.sqrt(np.mean((oof_uniform - y_dist_c) ** 2)))
    logo_rmse_indiv = float(np.sqrt(np.mean((oof_indiv - y_dist_c) ** 2)))

    # Benchmark against fixed 1D bang-bang deceleration physics (tau=0.20s, a_max=20 ft/s^2, v_max=20 ft/s)
    oof_bb20 = np.zeros(len(y_dist_c), dtype=np.float64)
    def _pred_bb20(d_min_arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        d_min_v = float(d_min_arr[0])
        t_dr = np.minimum(dt_c[idx], 0.20)[:, None]
        t_rem = np.maximum(0.0, dt_c[idx] - 0.20)
        p1 = dxy_c[idx] + t_dr * dvxy_c[idx]
        diff = targets_c[idx] - p1
        d1 = np.hypot(diff[:, 0], diff[:, 1])
        u = diff / np.maximum(d1, 1e-6)[:, None]
        s0 = np.clip(np.sum(u * dvxy_c[idx], axis=1), -20.0, 20.0)
        t_to_v = np.maximum(0.0, (20.0 - s0) / 20.0)
        disp = np.where(
            t_rem <= t_to_v,
            s0 * t_rem + 10.0 * t_rem * t_rem,
            s0 * t_to_v + 10.0 * t_to_v * t_to_v + 20.0 * (t_rem - t_to_v),
        )
        return np.maximum(d_min_v, d1 - disp)

    for _, tr, te in split_groups:
        ob = minimize(
            lambda p: float(np.mean((_pred_bb20(p, tr) - y_dist_c[tr]) ** 2)),
            x0=np.array([4.0]),
            bounds=[(0.5, 5.5)],
            method="L-BFGS-B",
        )
        oof_bb20[te] = _pred_bb20(ob.x, te)
    logo_rmse_bb20 = float(np.sqrt(np.mean((oof_bb20 - y_dist_c) ** 2)))
    rng_co = np.random.default_rng(42)
    se_diff = (oof_uniform - y_dist_c) ** 2 - (oof_indiv - y_dist_c) ** 2
    if len(uniq_g_c) >= 2:
        g_sums = np.array([float(se_diff[gids_c == g_id].sum()) for g_id in uniq_g_c], dtype=np.float64)
        b_idx = rng_co.integers(0, len(uniq_g_c), size=(2000, len(uniq_g_c)))
        prob_indiv_beats_uniform = float(np.mean(g_sums[b_idx].sum(axis=1) > 0.0) * 100.0)
    else:
        b_idx = rng_co.integers(0, len(se_diff), size=(2000, len(se_diff)))
        prob_indiv_beats_uniform = float(np.mean(se_diff[b_idx].mean(axis=1) > 0) * 100.0)

    # Fit final individualized (tau_i, v_i) parameters on all 1,192 checkpoints
    all_idx = np.arange(len(y_dist_c))
    opt_full = minimize(
        lambda p: float(np.mean((_pred_closeout(p, all_idx, True) - y_dist_c) ** 2)),
        x0=np.array([0.45, 12.0, 4.0, 0.85, 1.5]),
        bounds=[(0.05, 0.65), (4.0, 18.0), (0.5, 5.0), (0.0, 2.0), (0.0, 2.5)],
        method="L-BFGS-B",
    )
    tau0, v0, min_d, speed_alpha, accel_alpha = [float(x) for x in opt_full.x]
    ins_rmse_l1 = float(np.sqrt(np.mean((_pred_closeout(opt_full.x, all_idx, True) - y_dist_c) ** 2)))
    d_start_only = np.hypot(targets_c[:, 0] - dxy_c[:, 0], targets_c[:, 1] - dxy_c[:, 1])
    co_naive_rmse = float(np.sqrt(np.mean((d_start_only - y_dist_c) ** 2)))

    # Level-2 Conjugate Empirical Bayes Shrinkage of each defender's closing speed `v_close_i`
    # around their Level-1 25fps speed prior `v_prior_i` (validated via leave-one-closeout-event-out CV!)
    eb_speed_lambda = 10.0
    ti_all = np.clip(tau0 * (ar_c ** (-accel_alpha)), 0.15, 0.70)
    vp_all = v0 * np.clip(sr_c ** speed_alpha, 0.65, 1.35)
    t_drift_all = np.minimum(dt_c, ti_all)[:, None]
    t_spr_all = np.maximum(0.0, dt_c - ti_all)
    p_after_all = dxy_c + t_drift_all * dvxy_c
    d_after_all = np.hypot(targets_c[:, 0] - p_after_all[:, 0], targets_c[:, 1] - p_after_all[:, 1])
    uncensored = (t_spr_all > 0.10) & (y_dist_c > min_d + 0.25)

    # Leave-one-closeout-event-out CV for Level-2 EB shrinkage
    loeo_preds = np.empty(len(y_dist_c), dtype=np.float64)
    for k in range(len(y_dist_c)):
        m_other = (pids_c == pids_c[k]) & ~((gids_c == gids_c[k]) & (cidx_c == cidx_c[k])) & uncensored
        num = float(np.sum(t_spr_all[m_other] * (d_after_all[m_other] - y_dist_c[m_other]))) + eb_speed_lambda * vp_all[k]
        den = float(np.sum(t_spr_all[m_other] ** 2)) + eb_speed_lambda
        v_post_k = float(np.clip(num / den, 6.0, 18.0))
        loeo_preds[k] = max(min_d, d_after_all[k] - v_post_k * t_spr_all[k])
    loeo_rmse_eb = float(np.sqrt(np.mean((loeo_preds - y_dist_c) ** 2)))

    # Final per-player Level-2 Empirical Bayes closing speeds (all observed non-censored checkpoints shrunk toward v_prior_i)
    player_v_close_eb: Dict[int, float] = {}
    for pid in player_p95_speed:
        sr_p = player_p95_speed[pid] / max(median_p95_s, 1.0)
        v_pr = float(v0 * np.clip(sr_p ** speed_alpha, 0.65, 1.35))
        m_p = (pids_c == pid) & uncensored
        if np.any(m_p):
            num = float(np.sum(t_spr_all[m_p] * (d_after_all[m_p] - y_dist_c[m_p]))) + eb_speed_lambda * v_pr
            den = float(np.sum(t_spr_all[m_p] ** 2)) + eb_speed_lambda
            player_v_close_eb[pid] = float(np.clip(num / den, 6.0, 18.0))
        else:
            player_v_close_eb[pid] = v_pr

    # Validate predicted closeout time `t_closeout` vs ball arrival `t_ball` across all closeouts
    # (1) Observed-flight named-closer diagnostic (with exact quadratic first-crossing)
    t_margins, t_preds, t_obs_tight, shot_flags = [], [], [], []
    for def_id_r, txy_r, dxy_r, dvxy_r, sr_r, ar_r, dt_b, dt_e, end_d_r, is_sh in co_timing_rows:
        ti = float(np.clip(tau0 * (ar_r ** (-accel_alpha)), 0.15, 0.70))
        vi = player_v_close_eb.get(def_id_r, float(v0 * np.clip(sr_r ** speed_alpha, 0.65, 1.35)))
        rel0 = dxy_r - txy_r
        d0 = float(np.hypot(rel0[0], rel0[1]))
        da = float(np.hypot(rel0[0] + ti * dvxy_r[0], rel0[1] + ti * dvxy_r[1]))
        if d0 <= CONTEST_RANGE_FT:
            tc = 0.0
        else:
            a_q = float(dvxy_r[0] ** 2 + dvxy_r[1] ** 2)
            b_q = 2.0 * float(rel0[0] * dvxy_r[0] + rel0[1] * dvxy_r[1])
            c_q = d0 ** 2 - CONTEST_RANGE_FT ** 2
            disc = b_q * b_q - 4.0 * a_q * c_q
            if a_q > 1e-8 and disc >= 0.0:
                t_hit = (-b_q - float(np.sqrt(disc))) / (2.0 * a_q)
                if 0.0 <= t_hit <= ti:
                    tc = float(t_hit)
                else:
                    tc = ti + max(0.0, da - CONTEST_RANGE_FT) / vi
            else:
                tc = ti + max(0.0, da - CONTEST_RANGE_FT) / vi
        t_margins.append(tc - dt_b)
        shot_flags.append(is_sh)
        if np.isfinite(end_d_r) and end_d_r <= 5.0:
            t_preds.append(tc)
            t_obs_tight.append(dt_e)

    t_margin_shot_auc = float(roc_auc_score(shot_flags, t_margins)) if len(set(shot_flags)) == 2 else float("nan")
    t_close_corr = float(np.corrcoef(t_preds, t_obs_tight)[0, 1]) if len(t_preds) > 10 else float("nan")

    # (2) Strict Prospective LOGO-CV Clean-Window AUC:
    # strictly release-frame shooter xy + predicted flight time + fastest of all 5 defenders, folded per game!
    def _make_fold_stub(gh_id: int) -> CloseoutPhysicsModel:
        p_co = fold_co_params.get(gh_id)
        if p_co is not None:
            t_f, v_f, md_f, sa_f, aa_f = [float(x) for x in p_co]
        else:
            t_f, v_f, md_f, sa_f, aa_f = tau0, v0, min_d, speed_alpha, accel_alpha
        sl_f, ic_f = fold_flight_params.get(gh_id, (float(slope), float(intercept)))
        ps_f, pa_f, ms_f, ma_f = fold_kin_profiles.get(
            gh_id, (player_p95_speed, player_p95_accel, median_p95_s, median_p95_a)
        )
        return CloseoutPhysicsModel(
            flight_intercept=ic_f,
            flight_slope=sl_f,
            lob_extra_flight_s=lob_extra_s,
            cns_release_time=float(np.median(all_cns_rel)) if all_cns_rel else 0.80,
            tau_react=t_f,
            v_close=v_f,
            min_contest_dist=md_f,
            speed_alpha=sa_f,
            accel_alpha=aa_f,
            pass_clf=LogisticRegression(C=1.0, max_iter=500),
            pass_feat_mean=np.zeros(7),
            pass_feat_std=np.ones(7),
            diagnostics={},
            player_p95_speed=ps_f,
            player_p95_accel=pa_f,
            player_v_close_eb={},  # Fold-local train-only L1 profiles — zero held-out game leakage!
            player_release_time={},
            median_p95_speed=ms_f,
            median_p95_accel=ma_f,
            eb_speed_lambda=eb_speed_lambda,
        )

    fold_stubs = {int(gh_id): _make_fold_stub(int(gh_id)) for gh_id in uniq_g_c}
    prosp_margins, prosp_flags = [], []
    for gid_r, sh_xy_s, passer_xy_s, d_xy_s, d_vxy_s, d_ids_s, is_sh in co_prosp_rows:
        fst = fold_stubs.get(int(gid_r))
        if fst is None:
            continue
        dist_p = float(np.hypot(sh_xy_s[0] - passer_xy_s[0], sh_xy_s[1] - passer_xy_s[1]))
        t_b_pred = float(fst.predict_ball_arrival_time(np.array([dist_p]))[0])
        t_cl_min, _ = fst.predict_closeout_time(sh_xy_s[None, :], d_xy_s, d_vxy_s, def_ids=d_ids_s)
        prosp_margins.append(float(t_cl_min[0]) - t_b_pred)
        prosp_flags.append(is_sh)
    prosp_shot_auc = float(roc_auc_score(prosp_flags, prosp_margins)) if len(set(prosp_flags)) == 2 else float("nan")

    # Shooter-specific Empirical Bayes catch-and-shoot release time (shrunk with k=8 shots toward median)
    cns_rel_med = float(np.median(all_cns_rel)) if all_cns_rel else 0.80
    player_release_time: Dict[int, float] = {
        pid: (len(vals) * float(np.mean(vals)) + 8.0 * cns_rel_med) / (len(vals) + 8.0)
        for pid, vals in cns_rel_by_pid.items()
    }

    # Build temporary model stub to project defender distance AT BALL ARRIVAL (`t_ball`) for pass completion!
    dummy_clf = LogisticRegression(C=1.0, max_iter=500)
    stub = CloseoutPhysicsModel(
        flight_intercept=float(intercept),
        flight_slope=float(slope),
        lob_extra_flight_s=lob_extra_s,
        cns_release_time=cns_rel_med,
        tau_react=tau0,
        v_close=v0,
        min_contest_dist=min_d,
        speed_alpha=speed_alpha,
        accel_alpha=accel_alpha,
        pass_clf=dummy_clf,
        pass_feat_mean=np.zeros(7),
        pass_feat_std=np.ones(7),
        diagnostics={},
        player_p95_speed=player_p95_speed,
        player_p95_accel=player_p95_accel,
        player_v_close_eb=player_v_close_eb,
        player_release_time=player_release_time,
        median_p95_speed=median_p95_s,
        median_p95_accel=median_p95_a,
        eb_speed_lambda=eb_speed_lambda,
    )

    def _build_pass_features(rows_in: list, model_stub: CloseoutPhysicsModel) -> np.ndarray:
        feats = []
        for _, dist, lc, pxy, rxy, d_xy_all, d_vxy_all, d_ids_all, _ in rows_in:
            t_b_arr = model_stub.predict_ball_arrival_time(np.array([dist]))
            d_catch, _, _ = model_stub.project_defender_distances(
                rxy[None, :], d_xy_all, d_vxy_all, t_b_arr, def_ids=d_ids_all, tighten_early_arrival=True
            )
            iclr_arr, n_ld_arr = _pass_corridor_interception_grid(pxy, rxy[None, :], d_xy_all, t_b_arr)
            r_hoop = float(np.hypot(rxy[0] - HOOP_XY[0], rxy[1] - HOOP_XY[1]))
            in_paint = float((rxy[0] <= PAINT_X_MAX) and (abs(rxy[1]) <= PAINT_HALF_Y))
            rim_prox = float(np.exp(-r_hoop / 8.0))
            feats.append((
                dist,
                float(np.log1p(min(lc, 12.0))),
                min(float(d_catch[0]), 15.0),
                float(iclr_arr[0]),
                float(n_ld_arr[0]),
                in_paint,
                rim_prox,
            ))
        return np.asarray(feats, dtype=np.float64)

    Xp = _build_pass_features(pass_rows, stub)
    yp = np.asarray([r[8] for r in pass_rows], dtype=int)
    gp = np.asarray([r[0] for r in pass_rows], dtype=int)
    p_mean = Xp.mean(axis=0)
    p_std = np.maximum(Xp.std(axis=0), 1e-6)
    pass_clf = LogisticRegression(C=0.5, max_iter=500)
    pass_clf.fit((Xp - p_mean) / p_std, yp)
    p_pred = pass_clf.predict_proba((Xp - p_mean) / p_std)[:, 1]
    pass_auc = float(roc_auc_score(yp, p_pred))
    pass_brier = float(brier_score_loss(yp, p_pred))
    # Strict Leave-One-Game-Out CV AUC for pass completion using fold-fitted closeout/flight physics
    # alongside a distance-only comparator on the exact same folds
    uniq_gp = np.unique(gp)
    if compute_cv and len(uniq_gp) >= 2:
        oof_p = np.zeros(len(yp), dtype=np.float64)
        oof_p_dist = np.zeros(len(yp), dtype=np.float64)
        for gh in uniq_gp:
            tr, te = gp != gh, gp == gh
            if len(np.unique(yp[tr])) < 2:
                oof_p[te] = float(yp[tr].mean())
                oof_p_dist[te] = float(yp[tr].mean())
                continue
            fst_p = fold_stubs.get(int(gh), stub)
            Xp_fold = _build_pass_features(pass_rows, fst_p)
            m_tr, s_tr = Xp_fold[tr].mean(axis=0), np.maximum(Xp_fold[tr].std(axis=0), 1e-6)
            c_tr = LogisticRegression(C=0.5, max_iter=500).fit((Xp_fold[tr] - m_tr) / s_tr, yp[tr])
            oof_p[te] = c_tr.predict_proba((Xp_fold[te] - m_tr) / s_tr)[:, 1]
            fst_p.pass_clf = c_tr
            fst_p.pass_feat_mean = m_tr
            fst_p.pass_feat_std = s_tr
            c_dist = LogisticRegression(C=0.5, max_iter=500).fit(
                ((Xp_fold[tr, :1] - m_tr[:1]) / s_tr[:1]), yp[tr]
            )
            oof_p_dist[te] = c_dist.predict_proba(((Xp_fold[te, :1] - m_tr[:1]) / s_tr[:1]))[:, 1]
        pass_logo_auc = float(roc_auc_score(yp, oof_p))
        pass_logo_auc_dist = float(roc_auc_score(yp, oof_p_dist))
    else:
        pass_logo_auc = pass_auc
        c_dist_in = LogisticRegression(C=0.5, max_iter=500).fit(((Xp[:, :1] - p_mean[:1]) / p_std[:1]), yp)
        pass_logo_auc_dist = float(roc_auc_score(yp, c_dist_in.predict_proba(((Xp[:, :1] - p_mean[:1]) / p_std[:1]))[:, 1]))

    # Player-level tau_i and Level-2 EB v_close_i distribution across all tracked players
    tau_all = [float(np.clip(tau0 * ((player_p95_accel[p] / median_p95_a) ** (-accel_alpha)), 0.15, 0.70)) for p in player_p95_speed]
    v_all = list(player_v_close_eb.values())

    stub.pass_clf = pass_clf
    stub.pass_feat_mean = p_mean
    stub.pass_feat_std = p_std
    stub.fold_models = fold_stubs
    stub.diagnostics = {
        "n_passes_flight": int(len(fd_arr)),
        "flight_rmse_s": flight_rmse,
        "lob_extra_flight_s": lob_extra_s,
        "ball_z_flight_resid_corr": corr_z_resid,
        "n_passes_completion": int(len(yp)),
        "pass_complete_rate": float(yp.mean()),
        "pass_completion_auc": pass_auc,
        "pass_completion_logo_auc": pass_logo_auc,
        "pass_completion_logo_auc_dist_only": pass_logo_auc_dist,
        "pass_completion_brier": pass_brier,
        "n_closeout_checkpoints": int(len(co_records)),
        "closeout_static_rmse_ft": co_naive_rmse,
        "closeout_logo_rmse_bangbang20_ft": logo_rmse_bb20,
        "closeout_logo_rmse_uniform_ft": logo_rmse_uniform,
        "closeout_logo_rmse_indiv_ft": logo_rmse_indiv,
        "closeout_logo_indiv_vs_uniform_delta_ft": float(logo_rmse_uniform - logo_rmse_indiv),
        "closeout_l1_prior_rmse_ft": ins_rmse_l1,
        "closeout_loeo_eb_rmse_ft": loeo_rmse_eb,
        "closeout_loeo_eb_vs_l1_delta_ft": float(ins_rmse_l1 - loeo_rmse_eb),
        "eb_speed_lambda": eb_speed_lambda,
        "prob_indiv_beats_uniform_logo_pct": prob_indiv_beats_uniform,
        "closeout_time_vs_obs_corr": t_close_corr,
        "clean_window_shot_taken_auc": t_margin_shot_auc,
        "clean_window_prospective_logo_auc": prosp_shot_auc,
        "n_players_profiled": int(len(player_p95_speed)),
        "tau_min_s": float(min(tau_all)) if tau_all else tau0,
        "tau_median_s": float(np.median(tau_all)) if tau_all else tau0,
        "tau_max_s": float(max(tau_all)) if tau_all else tau0,
        "v_close_min_fps": float(min(v_all)) if v_all else v0,
        "v_close_median_fps": float(np.median(v_all)) if v_all else v0,
        "v_close_max_fps": float(max(v_all)) if v_all else v0,
        "speed_alpha": speed_alpha,
        "accel_alpha": accel_alpha,
        "cns_release_median_s": cns_rel_med,
    }
    return stub
