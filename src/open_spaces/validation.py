"""Rigorous Empirical Validation Suite for Basketball Live Expected Points (BLEP).

Implements three complementary out-of-sample and robustness validations across all 10 Liga ACB
2025-26 games (strictly excluding broadcast camera cutaway frames):

  1. Unified Action Currency & Defensive Repair Half-Life (`evaluate_unified_action_currency`):
     Evaluates all SkillCorner event tables (picks, drives, off-ball screens, handoffs, isolations,
     passes, closeouts) on a single 5 Hz Option-Weighted `Team BLEP(t)` curve using mean-to-mean
     windows `mean(0..+1.5s) - mean(-1.0..0s)` vs. a no-action null, plus repair half-life and
     context-label splits (and ball-conditioned receiver `ΔBLEP` for passes/skip passes).

  2. SkillCorner `predError` Tracking-Noise Perturbation Stress Test (`evaluate_tracking_noise_robustness`):
     Resamples every player's tracked `(x, y)` (both shooter and defenders) from SkillCorner's
     documented 90% positional error radius `N(0, (predError / 2.145966)^2)` (exact 2D Rayleigh
     90th percentile, 1.5x inflated when extrapolated) across shots and action windows, quantifying
     stability of shot `BLEP`, shooter xPts/PoE rankings, and per-event `ΔBLEP`.

  3. Prospective Next-3-Seconds LOGO-CV Validation (`evaluate_prospective_next_3s`):
     Tests via strict nested 10-fold Leave-One-Game-Out CV whether live `Team BLEP(t)` summaries
     (scored strictly out-of-fold by fold-fitted BLEP/closeout models on pre-shot-censored frames)
     improve prediction of what happens in the next 3.0 s beyond a 16-feature spacing baseline.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .closeout import fit_closeout_physics
from .data import FPS, HOOP_XY, PAINT_HALF_Y, PAINT_X_MAX, GameBundle, SkillCornerDataset
from .priors import PlayerShootingPriors
from .xpts import OpenSpacesModel, fit_open_spaces_model

BASELINE_16_COLS = [
    "ball_x",
    "ball_y",
    "ball_rim_dist",
    "handler_rim_dist",
    "handler_ndd",
    "ndd_mean",
    "ndd_max",
    "n_open6",
    "off_hull",
    "def_hull",
    "off_spread_y",
    "off_depth_x",
    "def_mean_rim",
    "off_speed_mean",
    "def_speed_mean",
    "shot_clock",
]

BLEP_LIVE_COLS = [
    "team_blep",
    "best_blep",
    "second_blep",
    "sum_blep",
    "bh_blep",
    "best_tm_blep",
    "pass_upside",
    "max_t_margin",
    "mean_t_margin",
    "best_pass_prob",
]

BLEP_DYN_COLS = [
    "d_team_blep_1s",
    "d_best_blep_1s",
    "d_sum_blep_1s",
]


def _convex_hull_area_5(pts: np.ndarray) -> float:
    """Fast exact 2D convex hull area for a small point set (5 players) via Andrew's monotone chain."""
    p = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    if len(p) < 3:
        return 0.0

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: List[np.ndarray] = []
    for pt in p:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], pt) <= 0.0:
            lower.pop()
        lower.append(pt)
    upper: List[np.ndarray] = []
    for pt in p[::-1]:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], pt) <= 0.0:
            upper.pop()
        upper.append(pt)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    h = np.asarray(hull, dtype=np.float64)
    return 0.5 * float(abs(np.dot(h[:, 0], np.roll(h[:, 1], -1)) - np.dot(h[:, 1], np.roll(h[:, 0], -1))))


def _option_weighted_blep(xpts_5: np.ndarray, temp: float = 0.30) -> float:
    """Exact Option-Weighted Team BLEP = sum_i softmax(xpts_i / T) * xpts_i."""
    z = (xpts_5 - np.max(xpts_5)) / temp
    w = np.exp(z)
    w /= np.sum(w)
    return float(np.dot(w, xpts_5))


def _first_shot_frame_by_chance(g: GameBundle) -> Dict[str, int]:
    """Earliest shot release frame (`startFrame`) for each chance in game `g`."""
    first_sh: Dict[str, int] = {}
    for s in g.events.get("shots", []):
        cid = s.get("chanceId")
        sf = s.get("startFrame")
        if cid is None or sf is None:
            continue
        cid_s = str(cid)
        sf_i = int(sf)
        if cid_s not in first_sh or sf_i < first_sh[cid_s]:
            first_sh[cid_s] = sf_i
    return first_sh


def build_halfcourt_frame_table(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: Optional[OpenSpacesModel] = None,
    step_frames: int = 5,
    fold_models: Optional[Dict[int, OpenSpacesModel]] = None,
) -> pd.DataFrame:
    """Build a 5 Hz table of pre-shot, non-cutaway half-court frames with baseline + BLEP summaries.

    Strictly censors every chance at its earliest shot release frame (`first_shot_frame`) so
    post-release shot-flight frames are never included. Excludes broadcast camera cutaway frames
    (`skip_low_confidence=True`). When `fold_models` is supplied (`{game_id: oof_model}`), each
    game is scored strictly out-of-fold by a model trained on the other games!
    """
    rows = []
    for g in games:
        m_use = fold_models.get(g.game_id) if fold_models is not None else model
        if m_use is None:
            raise ValueError(f"No OpenSpacesModel available for game_id={g.game_id}")
        first_shot = _first_shot_frame_by_chance(g)

        # Map live frame -> canonical ball handler ID from SkillCorner `touches` intervals
        touches = g.events.get("touches", [])
        t_starts = np.array([int(t["startFrame"]) for t in touches if t.get("startFrame") is not None and t.get("endFrame") is not None], dtype=np.int64)
        t_ends = np.array([int(t["endFrame"]) for t in touches if t.get("startFrame") is not None and t.get("endFrame") is not None], dtype=np.int64)
        t_pids = np.array([int(dataset.canon_id(t["playerId"]) or -1) for t in touches if t.get("startFrame") is not None and t.get("endFrame") is not None], dtype=np.int64)
        order = np.argsort(t_starts) if len(t_starts) else np.array([], dtype=np.int64)
        t_starts, t_ends, t_pids = t_starts[order], t_ends[order], t_pids[order]

        max_f = int(g.frame_idx.max()) if len(g.frame_idx) else 0
        handler_by_frame = np.full(max_f + 2, -1, dtype=np.int64)
        for s_f, e_f, pid in zip(t_starts, t_ends, t_pids):
            if e_f >= s_f and s_f >= 0:
                hi = min(e_f + 1, len(handler_by_frame))
                if s_f < hi:
                    handler_by_frame[s_f:hi] = pid

        for ch_idx, ch in enumerate(g.events.get("chances", [])):
            if ch.get("usable") is False:
                continue
            sf_raw = ch.get("frontcourtFrame")
            ef_raw = ch.get("endFrame")
            if sf_raw is None or ef_raw is None:
                continue
            cid = str(ch["id"])
            sf, ef = int(sf_raw), min(int(ef_raw), int(sf_raw) + 650)
            if cid in first_shot:
                ef = min(ef, first_shot[cid] - 1)
            if ef - sf < 5:
                continue
            otid = int(ch["offTeamId"])

            for fi in range(sf, ef + 1, step_frames):
                fr = g.get_oriented_frame(fi, otid, max_frame_snap=0, skip_low_confidence=True)
                if fr is None:
                    continue
                hid = int(handler_by_frame[fi]) if 0 <= fi < len(handler_by_frame) else -1
                bh_arg = hid if hid > 0 else None
                ev = m_use.evaluate_frame_players(fr, ball_handler_id=bh_arg, compute_agnostic=False)

                off_xy = fr["off_xy"]
                def_xy = fr["def_xy"]
                off_v = fr["off_vxy"]
                def_v = fr["def_vxy"]
                ball = fr["ball_xyz"]

                # Nearest defender distance for each of the 5 offensive players
                dx = off_xy[:, None, 0] - def_xy[None, :, 0]
                dy = off_xy[:, None, 1] - def_xy[None, :, 1]
                ndd = np.min(np.hypot(dx, dy), axis=1)

                bh_idx = int(ev["bh_idx"])
                hx, hy = float(off_xy[bh_idx, 0]), float(off_xy[bh_idx, 1])
                bx = float(ball[0]) if np.isfinite(ball[0]) else hx
                by = float(ball[1]) if np.isfinite(ball[1]) else hy

                xpts_p = ev["xpts_pass"]
                s_xpts = np.sort(xpts_p)
                tm_mask = np.arange(5) != bh_idx
                best_tm = float(np.max(xpts_p[tm_mask]))
                best_tm_idx = int(np.where(tm_mask)[0][int(np.argmax(xpts_p[tm_mask]))])
                bh_val = float(xpts_p[bh_idx])
                t_marg = ev["t_margin"]

                rows.append({
                    "game_id": g.game_id,
                    "chance_id": cid,
                    "chance_idx": ch_idx,
                    "frame": int(fr["frame"]),
                    "off_team_id": otid,
                    "shot_clock": float(fr["shot_clock"]) if np.isfinite(fr["shot_clock"]) else np.nan,
                    # 16 baseline spatial/spacing features
                    "ball_x": bx,
                    "ball_y": by,
                    "ball_rim_dist": float(np.hypot(bx - HOOP_XY[0], by - HOOP_XY[1])),
                    "handler_rim_dist": float(np.hypot(hx - HOOP_XY[0], hy - HOOP_XY[1])),
                    "handler_ndd": float(ndd[bh_idx]),
                    "ndd_mean": float(np.mean(ndd)),
                    "ndd_max": float(np.max(ndd)),
                    "n_open6": float(np.sum(ndd > 6.0)),
                    "off_hull": _convex_hull_area_5(off_xy),
                    "def_hull": _convex_hull_area_5(def_xy),
                    "off_spread_y": float(np.std(off_xy[:, 1])),
                    "off_depth_x": float(np.std(off_xy[:, 0])),
                    "def_mean_rim": float(np.mean(np.hypot(def_xy[:, 0] - HOOP_XY[0], def_xy[:, 1] - HOOP_XY[1]))),
                    "off_speed_mean": float(np.mean(np.hypot(off_v[:, 0], off_v[:, 1]))),
                    "def_speed_mean": float(np.mean(np.hypot(def_v[:, 0], def_v[:, 1]))),
                    # Live EP summaries (Learned Next-Shot Team EP = sum_i P_hat_i * EP_i)
                    "team_blep": m_use.compute_team_ep(
                        xpts_p, bh_idx, ev["pass_prob"], voronoi_share=ev["voronoi_share"]
                    )[0],
                    "best_blep": float(s_xpts[-1]),
                    "second_blep": float(s_xpts[-2]),
                    "sum_blep": float(np.sum(xpts_p)),
                    "bh_blep": bh_val,
                    "best_tm_blep": best_tm,
                    "pass_upside": best_tm - bh_val,
                    "max_t_margin": float(np.max(t_marg[tm_mask])),
                    "mean_t_margin": float(np.mean(t_marg[tm_mask])),
                    "best_pass_prob": float(ev["pass_prob"][best_tm_idx]),
                })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values(["game_id", "chance_idx", "frame"]).reset_index(drop=True)
    lag_steps = max(1, int(round(FPS / step_frames)))  # 5 steps at 5 Hz = 1.0 s
    grp = df.groupby(["game_id", "chance_idx"])
    df["d_team_blep_1s"] = df["team_blep"] - grp["team_blep"].shift(lag_steps)
    df["d_best_blep_1s"] = df["best_blep"] - grp["best_blep"].shift(lag_steps)
    df["d_sum_blep_1s"] = df["sum_blep"] - grp["sum_blep"].shift(lag_steps)
    return df


def build_nested_logo_frame_table(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    priors: PlayerShootingPriors,
    step_frames: int = 5,
) -> pd.DataFrame:
    """Build strictly nested out-of-fold 5 Hz half-court frames across all games.

    For each held-out game `g`, fits BOTH `CloseoutPhysicsModel` and `OpenSpacesModel`
    (including shot-target choice weights) strictly on the remaining games (with `priors`
    already excluding all 10 held-out games), then scores game `g` strictly out-of-fold.
    """
    glist = list(games)
    if len(glist) < 2:
        co_all = fit_closeout_physics(glist, dataset)
        m_all = fit_open_spaces_model(glist, dataset, priors, co_all)
        return build_halfcourt_frame_table(glist, dataset, model=m_all, step_frames=step_frames)

    fold_models: Dict[int, OpenSpacesModel] = {}
    for g_ho in glist:
        tr_games = [g for g in glist if g.game_id != g_ho.game_id]
        co_f = fit_closeout_physics(tr_games, dataset, compute_cv=False)
        fold_models[g_ho.game_id] = fit_open_spaces_model(tr_games, dataset, priors, co_f, compute_target_cv=False)

    return build_halfcourt_frame_table(glist, dataset, model=None, step_frames=step_frames, fold_models=fold_models)


def _boot_cluster_mean_ci(
    vals: np.ndarray,
    clusters: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> Tuple[float, float, float]:
    """Possession-clustered block bootstrap 95% CI for a mean."""
    ok = np.isfinite(vals)
    x = vals[ok]
    cl = clusters[ok]
    if len(x) < 5:
        return float("nan"), float("nan"), float("nan")
    codes, uniq = pd.factorize(cl)
    n_cl = len(uniq)
    if n_cl < 5:
        idx = rng.integers(0, len(x), size=(n_boot, len(x)))
        means = x[idx].mean(axis=1)
        return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    c_cnt = np.bincount(codes, minlength=n_cl).astype(np.float64)
    c_sum = np.bincount(codes, weights=x, minlength=n_cl).astype(np.float64)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    means = c_sum[idx].sum(axis=1) / np.maximum(c_cnt[idx].sum(axis=1), 1.0)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _boot_cluster_diff_p(
    vals_a: np.ndarray,
    cl_a: np.ndarray,
    vals_b: np.ndarray,
    cl_b: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> float:
    """Two-sided possession-clustered block bootstrap p-value for mean(a) - mean(b) != 0."""
    oka, okb = np.isfinite(vals_a), np.isfinite(vals_b)
    xa, ca = vals_a[oka], cl_a[oka]
    xb, cb = vals_b[okb], cl_b[okb]
    if len(xa) < 5 or len(xb) < 5:
        return float("nan")
    cd_a, u_a = pd.factorize(ca)
    cd_b, u_b = pd.factorize(cb)
    na, nb = len(u_a), len(u_b)
    cnt_a = np.bincount(cd_a, minlength=na).astype(np.float64)
    sum_a = np.bincount(cd_a, weights=xa, minlength=na).astype(np.float64)
    cnt_b = np.bincount(cd_b, minlength=nb).astype(np.float64)
    sum_b = np.bincount(cd_b, weights=xb, minlength=nb).astype(np.float64)
    ia = rng.integers(0, na, size=(n_boot, na))
    ib = rng.integers(0, nb, size=(n_boot, nb))
    diffs = (sum_a[ia].sum(axis=1) / np.maximum(cnt_a[ia].sum(axis=1), 1.0)) - (
        sum_b[ib].sum(axis=1) / np.maximum(cnt_b[ib].sum(axis=1), 1.0)
    )
    p_pos = (int(np.sum(diffs <= 0.0)) + 1) / (n_boot + 1)
    p_neg = (int(np.sum(diffs >= 0.0)) + 1) / (n_boot + 1)
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def evaluate_unified_action_currency(
    frame_df: pd.DataFrame,
    games: Iterable[GameBundle],
    passes_df: pd.DataFrame | None = None,
    pre_s: float = 1.0,
    post_s: float = 1.5,
    horizon_s: float = 3.0,
    step_s: float = 0.2,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Score ALL SkillCorner event types in one unified Option-Weighted `Team BLEP` currency.

    Computes mean-to-mean window deltas `mean(0..+1.5s) - mean(-1.0..0s)` against a no-action
    null (>= 1.0 s from any marked action), gain to peak within 3 s, defensive repair half-life,
    and detailed context splits (PnR coverages, off-ball coverages, pass distances, closeout actions).
    """
    if frame_df.empty:
        return {"action_summary": pd.DataFrame(), "context_splits": pd.DataFrame(), "event_windows": pd.DataFrame()}

    offs = np.arange(-pre_s, horizon_s + 1e-9, step_s)
    pre_mask = offs <= 0.0
    post_mask = (offs > 0.0) & (offs <= post_s)
    after_mask = offs > 0.0
    t_after = offs[after_mask]
    rng = np.random.default_rng(seed)

    # Event table extraction specs: (kind, table_name, frame_col, extra_cols)
    event_specs = [
        ("pick", "picks", "frame", ["bhrDefType", "scrDefType", "locationType", "direct"]),
        ("drive", "drives", "startFrame", ["blowby", "category", "endType"]),
        ("off_ball_screen", "off_ball_screens", "frame", ["cutterDefType", "screenerDefType", "ledToShot"]),
        ("handoff", "handoffs", "frame", ["direct"]),
        ("isolation", "isolations", "startFrame", ["direct"]),
        ("pass", "passes", "startFrame", ["complete", "assistOpp", "distance", "inbounds", "backcourt"]),
        ("closeout", "closeouts", "startFrame", ["bhrAction"]),
    ]

    # Map pass_id -> receiver xPts created from `passes_df` (if provided) so we report both team-floor & pass-cash-in
    pass_created_map: Dict[str, float] = {}
    if passes_df is not None and not passes_df.empty and "pass_id" in passes_df.columns:
        comp = passes_df[passes_df["complete"] & passes_df["xpts_created"].notna()]
        pass_created_map = dict(zip(comp["pass_id"].astype(str), comp["xpts_created"].astype(float)))

    game_lookup = {g.game_id: g for g in games}
    all_rows = []

    for gid, gdf in frame_df.groupby("game_id"):
        g = game_lookup.get(int(gid))
        if g is None:
            continue
        gdf = gdf.sort_values("frame")
        frames = gdf["frame"].values
        cids = gdf["chance_id"].values
        t_blep = gdf["team_blep"].values
        b_blep = gdf["best_blep"].values

        ev_frames_all: List[int] = []
        ev_items: List[dict] = []
        for kind, tbl, fcol, extras in event_specs:
            for e in g.events.get(tbl, []):
                if kind == "pass" and (e.get("inbounds") or e.get("backcourt")):
                    continue
                f0 = e.get(fcol)
                cid = e.get("chanceId")
                if f0 is None or cid is None:
                    continue
                f0_i = int(f0)
                ev_frames_all.append(f0_i)
                rec = {
                    "game_id": int(gid),
                    "kind": kind,
                    "event_id": str(e.get("id", "")),
                    "chance_id": str(cid),
                    "frame": f0_i,
                    "pass_receiver_delta": pass_created_map.get(str(e.get("id", "")), np.nan) if kind == "pass" else np.nan,
                }
                for ex in extras:
                    rec[ex] = e.get(ex)
                ev_items.append(rec)

        # Include shots in exclusion list so no-action null windows have zero actions OR shots
        # across the entire [-pre_s, +horizon_s] span!
        for sh in g.events.get("shots", []):
            if sh.get("startFrame") is not None:
                ev_frames_all.append(int(sh["startFrame"]))

        # Sample no-action null frames strictly free of marked events/shots across [-pre_s, +horizon_s]
        if ev_frames_all:
            ev_sorted = np.sort(np.asarray(ev_frames_all, dtype=np.int64))
            idx_s = np.searchsorted(ev_sorted, frames, side="right")
            prev_f = np.where(idx_s > 0, ev_sorted[np.clip(idx_s - 1, 0, len(ev_sorted) - 1)], -10**9)
            next_f = np.where(idx_s < len(ev_sorted), ev_sorted[np.clip(idx_s, 0, len(ev_sorted) - 1)], 10**9)
            pre_f_excl = int(round(pre_s * FPS))
            hor_f_excl = int(round(horizon_s * FPS))
            far = ((frames - prev_f) > pre_f_excl) & ((next_f - frames) > hor_f_excl)
            cand_idx = np.where(far & np.isfinite(gdf["shot_clock"].values))[0]
            if len(cand_idx) < 10:
                post_f_excl = int(round(post_s * FPS))
                far = ((frames - prev_f) > pre_f_excl) & ((next_f - frames) > post_f_excl)
                cand_idx = np.where(far & np.isfinite(gdf["shot_clock"].values))[0]
            if len(cand_idx):
                take = rng.choice(cand_idx, size=min(200, len(cand_idx)), replace=False)
                for k_i in take:
                    ev_items.append({
                        "game_id": int(gid),
                        "kind": "no_action_null",
                        "event_id": f"null-{gid}-{k_i}",
                        "chance_id": str(cids[k_i]),
                        "frame": int(frames[k_i]),
                        "pass_receiver_delta": np.nan,
                    })

        for item in ev_items:
            f0 = item["frame"]
            cid = item["chance_id"]
            targets = f0 + np.round(offs * FPS).astype(np.int64)
            # True nearest-neighbor matching (checks both pos-1 and pos within the same chance_id!)
            pos_r = np.clip(np.searchsorted(frames, targets), 0, len(frames) - 1)
            pos_l = np.clip(pos_r - 1, 0, len(frames) - 1)
            dl = np.where(cids[pos_l] == cid, np.abs(frames[pos_l] - targets), 10**9)
            dr = np.where(cids[pos_r] == cid, np.abs(frames[pos_r] - targets), 10**9)
            pos = np.where(dl <= dr, pos_l, pos_r)
            ok = np.minimum(dl, dr) <= 3
            if int(ok.sum()) < 6:
                continue
            w = np.where(ok, t_blep[pos], np.nan)
            wb = np.where(ok, b_blep[pos], np.nan)
            # Require at least 3 valid frontcourt samples (~0.6 s) on BOTH sides of t_0
            # so transition/frontcourt-entry frames never bias pre-event means downward
            if int(np.isfinite(w[pre_mask]).sum()) < 3 or int(np.isfinite(w[post_mask]).sum()) < 3:
                continue
            pre_v = float(np.nanmean(w[pre_mask]))
            post_v = float(np.nanmean(w[post_mask]))
            after_w = w[after_mask]
            peak_v = float(np.nanmax(after_w))
            pk_pos = int(np.nanargmax(after_w))
            t_pk = float(t_after[pk_pos])

            # Defensive repair half-life: first time after peak when Team BLEP drops halfway back to pre_v
            hl = np.nan
            if peak_v > pre_v + 1e-4:
                thr = pre_v + 0.5 * (peak_v - pre_v)
                repaired_mask = (t_after > t_pk) & np.isfinite(after_w) & (after_w <= thr)
                hl = float(t_after[repaired_mask][0] - t_pk) if np.any(repaired_mask) else np.inf

            item["pre_blep"] = pre_v
            item["post_blep"] = post_v
            item["delta_blep"] = post_v - pre_v
            item["gain_to_peak"] = peak_v - pre_v
            item["best_delta_blep"] = float(np.nanmean(wb[post_mask]) - np.nanmean(wb[pre_mask]))
            item["half_life_s"] = hl
            item["n_valid"] = int(ok.sum())
            all_rows.append(item)

    ev_df = pd.DataFrame(all_rows)
    if ev_df.empty:
        return {"action_summary": pd.DataFrame(), "context_splits": pd.DataFrame(), "event_windows": ev_df}

    ev_df["cluster_id"] = ev_df["game_id"].astype(str) + "|" + ev_df["chance_id"].astype(str)
    null_grp = ev_df[ev_df["kind"] == "no_action_null"]
    null_d = null_grp["delta_blep"].dropna().values
    null_cl = null_grp.loc[null_grp["delta_blep"].notna(), "cluster_id"].values
    null_mean = float(np.mean(null_d)) if len(null_d) else 0.0

    def _summarize_group(label: str, grp: pd.DataFrame, is_null: bool = False) -> dict:
        valid_g = grp[grp["delta_blep"].notna()]
        d = valid_g["delta_blep"].values
        cl = valid_g["cluster_id"].values
        m, lo, hi = _boot_cluster_mean_ci(d, cl, rng)
        hl_all = grp["half_life_s"].dropna()
        hl_fin = hl_all.replace(np.inf, np.nan).dropna()
        p_mw = float(stats.mannwhitneyu(d, null_d).pvalue) if (not is_null and len(d) >= 5 and len(null_d) >= 5) else np.nan
        p_boot = _boot_cluster_diff_p(d, cl, null_d, null_cl, rng) if (not is_null and len(d) >= 5 and len(null_d) >= 5) else np.nan
        rec_d = grp["pass_receiver_delta"].dropna().values if "pass_receiver_delta" in grp.columns else np.array([])
        return {
            "action": label,
            "n": int(len(d)),
            "pre_blep": float(grp["pre_blep"].mean()),
            "post_blep": float(grp["post_blep"].mean()),
            "delta_blep": m,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "excess_over_null": 0.0 if is_null else float(m - null_mean),
            "pct_positive": float(np.mean(d > 0.0)) if len(d) else np.nan,
            "gain_to_peak": float(grp["gain_to_peak"].mean()),
            "repaired_within_3s": float(len(hl_fin) / max(len(hl_all), 1)),
            "median_half_life_s": float(hl_fin.median()) if len(hl_fin) else np.nan,
            "pass_receiver_delta_blep": float(np.mean(rec_d)) if len(rec_d) >= 5 else np.nan,
            "boot_p_vs_null": p_boot,
            "mw_p_vs_null": p_mw,
        }

    # Main table across all action kinds
    order_kinds = ["pick", "drive", "off_ball_screen", "handoff", "isolation", "pass", "closeout", "no_action_null"]
    sum_rows = []
    for k in order_kinds:
        grp = ev_df[ev_df["kind"] == k]
        if len(grp):
            sum_rows.append(_summarize_group(k, grp, is_null=(k == "no_action_null")))
    summary_df = pd.DataFrame(sum_rows)

    # Context-label splits matching coaching vocabulary
    split_rows = []
    pk = ev_df[ev_df["kind"] == "pick"]
    for col, vals in [
        ("direct", [True, False]),
        ("bhrDefType", ["over", "switch", "under"]),
        ("scrDefType", ["show", "soft", "switch"]),
        ("locationType", ["stepUp", "middle", "wing"]),
    ]:
        if col in pk.columns:
            for v in vals:
                sub = pk[pk[col] == v]
                if len(sub) >= 15:
                    split_rows.append(_summarize_group(f"pick | {col}={v}", sub))

    dr = ev_df[ev_df["kind"] == "drive"]
    for col, vals in [("blowby", [True, False]), ("category", ["pick", "closeout", "iso", "handoff"])]:
        if col in dr.columns:
            for v in vals:
                sub = dr[dr[col] == v]
                if len(sub) >= 15:
                    split_rows.append(_summarize_group(f"drive | {col}={v}", sub))

    obs = ev_df[ev_df["kind"] == "off_ball_screen"]
    for col, vals in [("cutterDefType", ["trail", "whip", "switch"]), ("screenerDefType", ["show", "drop", "jam", "switch"])]:
        if col in obs.columns:
            for v in vals:
                sub = obs[obs[col] == v]
                if len(sub) >= 15:
                    split_rows.append(_summarize_group(f"off_ball_screen | {col}={v}", sub))

    ps = ev_df[ev_df["kind"] == "pass"].copy()
    if not ps.empty and "distance" in ps.columns:
        ps["dist_num"] = pd.to_numeric(ps["distance"], errors="coerce")
        ps["dist_bin"] = pd.cut(ps["dist_num"], [0, 12, 20, 30, 120], labels=["<12ft", "12-20ft", "20-30ft", ">30ft_skip"])
        for v in ["<12ft", "12-20ft", "20-30ft", ">30ft_skip"]:
            sub = ps[ps["dist_bin"] == v]
            if len(sub) >= 15:
                split_rows.append(_summarize_group(f"pass | dist={v}", sub))
        for v in [True, False]:
            sub = ps[ps["assistOpp"] == v]
            if len(sub) >= 15:
                split_rows.append(_summarize_group(f"pass | assistOpp={v}", sub))

    co = ev_df[ev_df["kind"] == "closeout"]
    if "bhrAction" in co.columns:
        for v in ["shot", "pass", "drive"]:
            sub = co[co["bhrAction"] == v]
            if len(sub) >= 15:
                split_rows.append(_summarize_group(f"closeout | action={v}", sub))

    splits_df = pd.DataFrame(split_rows)
    return {
        "action_summary": summary_df,
        "context_splits": splits_df,
        "event_windows": ev_df,
    }


def evaluate_tracking_noise_robustness(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    n_draws: int = 5,
    n_events_per_kind: int = 40,
    seed: int = 42,
) -> Dict[str, object]:
    """Monte Carlo tracking-noise stress test using SkillCorner's stated 90% `predError` radius.

    Resamples BOTH shooter/offensive players and all 5 defenders' `(x, y)` from isotropic 2D
    Gaussian noise `N(0, (eta_i * predError_i / 2.145966)^2)` (exact 2D Rayleigh 90th-percentile
    radius divisor `sqrt(-2 ln 0.1) = 2.145966`, with `eta_i = 1.5` for extrapolated players and
    `1.0` for detected players), propagating perturbations through the exact production BLEP path:
      (a) All shot frames in `model.shot_table` via `model.evaluate_single_shot_context`
          (including `centroid_to_foot_xy`, 3PT arc classification, smooth zone priors, and heave decay),
          reporting shot BLEP correlation/MAE, shooter total xPts rank rho, and shooter PoE rank rho.
      (b) Pre-shot-censored stratified action windows via production `model.compute_team_ep`
          (pre-event Team BLEP r, per-event delta BLEP r, action-kind Spearman rank rho, sign agreement).
    """
    rng = np.random.default_rng(seed)
    game_map = {g.game_id: g for g in games}
    rayleigh_90 = 2.145966  # sqrt(-2 ln 0.1): exact 2D isotropic 90% radius divisor

    def _perturb_frame(fr: dict) -> dict:
        fr_p = dict(fr)
        for side in ("off", "def"):
            pe = np.where(np.isfinite(fr[f"{side}_err"]), np.clip(fr[f"{side}_err"], 0.0, 12.0), 0.8)
            eta = np.where(fr[f"{side}_det"] > 0.5, 1.0, 1.5)
            sd_xy = (pe * eta / rayleigh_90)[:, None]
            fr_p[f"{side}_xy"] = fr[f"{side}_xy"] + rng.normal(0.0, 1.0, size=fr[f"{side}_xy"].shape) * sd_xy
        return fr_p

    # --- Part A: Shot-level BLEP robustness perturbing BOTH shooter and all 5 defenders ---
    st = model.shot_table
    shot_ref_records = []
    for _, r in st.iterrows():
        g = game_map.get(int(r["game_id"]))
        if g is None:
            continue
        fr = g.get_oriented_frame(int(r["start_frame"]), int(r["off_team_id"]))
        if fr is None:
            continue
        sid = int(r["shooter_id"])
        ms = np.where(fr["off_ids"] == sid)[0]
        if not len(ms):
            continue
        shot_ref_records.append((
            fr,
            sid,
            int(ms[0]),
            bool(r["cns"]),
            float(r["pts"]),
        ))

    def _eval_shots(perturb: bool) -> np.ndarray:
        out = np.empty(len(shot_ref_records), dtype=np.float64)
        for idx, (fr, sid, sh_idx, cns_flag, _) in enumerate(shot_ref_records):
            f_use = _perturb_frame(fr) if perturb else fr
            out[idx] = model.evaluate_single_shot_context(
                sid,
                f_use["off_xy"][sh_idx],
                f_use["def_xy"],
                f_use["def_vxy"],
                catch_and_shoot=cns_flag,
            )
        return out

    shot_ref = _eval_shots(perturb=False)
    sids_arr = np.array([r[1] for r in shot_ref_records])
    pts_arr = np.array([r[4] for r in shot_ref_records])
    ref_xpts_by_player = pd.Series(shot_ref).groupby(sids_arr).sum()
    ref_poe_by_player = pd.Series(pts_arr - shot_ref).groupby(sids_arr).sum()

    # --- Part B: Pre-shot-censored Action-window Team EP robustness via production compute_team_ep ---
    sample_specs = [
        ("pick", "picks", "frame"),
        ("drive", "drives", "startFrame"),
        ("off_ball_screen", "off_ball_screens", "frame"),
        ("pass", "passes", "startFrame"),
        ("closeout", "closeouts", "startFrame"),
    ]
    win_items = []
    for g in games:
        first_shot = _first_shot_frame_by_chance(g)
        ch_bounds = {}
        for c in g.events.get("chances", []):
            if c.get("startFrame") is not None and c.get("endFrame") is not None:
                cid_s = str(c["id"])
                cs_i = int(c.get("frontcourtFrame") or c["startFrame"])
                ce_i = int(c["endFrame"])
                if cid_s in first_shot:
                    ce_i = min(ce_i, first_shot[cid_s])
                ch_bounds[cid_s] = (cs_i, ce_i)
        for kind, tbl, fcol in sample_specs:
            evs = [
                e for e in g.events.get(tbl, [])
                if e.get(fcol) is not None and str(e.get("chanceId")) in ch_bounds
                and not (kind == "pass" and (e.get("inbounds") or e.get("backcourt")))
            ]
            if not evs:
                continue
            take_n = min(max(4, n_events_per_kind // max(len(game_map), 1)), len(evs))
            chosen = rng.choice(len(evs), size=take_n, replace=False)
            for ci in chosen:
                e = evs[int(ci)]
                f0 = int(e[fcol])
                cs, ce = ch_bounds[str(e["chanceId"])]
                otid = int(e["offTeamId"])
                pre_fs = [f for f in range(f0 - 25, f0 + 1, 5) if cs <= f <= ce]
                post_fs = [f for f in range(f0 + 5, f0 + 38, 5) if cs <= f <= ce]
                pre_states = [g.get_oriented_frame(f, otid, max_frame_snap=1, skip_low_confidence=True) for f in pre_fs]
                post_states = [g.get_oriented_frame(f, otid, max_frame_snap=1, skip_low_confidence=True) for f in post_fs]
                pre_states = [s for s in pre_states if s is not None]
                post_states = [s for s in post_states if s is not None]
                if len(pre_states) >= 2 and len(post_states) >= 2:
                    win_items.append((kind, pre_states, post_states))

    def _frame_team_blep(s: dict, perturb: bool) -> float:
        ev = model.evaluate_frame_players(_perturb_frame(s) if perturb else s, compute_agnostic=False)
        return float(
            model.compute_team_ep(ev["xpts_pass"], int(ev["bh_idx"]), ev["pass_prob"], voronoi_share=ev["voronoi_share"])[0]
        )

    def _eval_windows(perturb: bool) -> Tuple[np.ndarray, np.ndarray]:
        pre_v = np.empty(len(win_items), dtype=np.float64)
        del_v = np.empty(len(win_items), dtype=np.float64)
        for i, (_, prs, pos) in enumerate(win_items):
            p_vals = [_frame_team_blep(s, perturb) for s in prs]
            q_vals = [_frame_team_blep(s, perturb) for s in pos]
            pre_v[i] = float(np.mean(p_vals))
            del_v[i] = float(np.mean(q_vals) - pre_v[i])
        return pre_v, del_v

    ref_pre, ref_del = _eval_windows(perturb=False)
    kinds_arr = np.array([w[0] for w in win_items])
    ref_kind_means = pd.Series(ref_del).groupby(kinds_arr).mean()

    draw_rows = []
    for d_idx in range(1, n_draws + 1):
        sh_p = _eval_shots(perturb=True)
        xpts_p = pd.Series(sh_p).groupby(sids_arr).sum().reindex(ref_xpts_by_player.index)
        poe_p = pd.Series(pts_arr - sh_p).groupby(sids_arr).sum().reindex(ref_poe_by_player.index)
        p_pre, p_del = _eval_windows(perturb=True)
        p_kind_means = pd.Series(p_del).groupby(kinds_arr).mean().reindex(ref_kind_means.index)

        draw_rows.append({
            "draw": d_idx,
            "n_shots": int(len(shot_ref)),
            "shot_blep_r": float(np.corrcoef(shot_ref, sh_p)[0, 1]),
            "shot_blep_mae": float(np.mean(np.abs(shot_ref - sh_p))),
            "shooter_xpts_spearman": float(stats.spearmanr(ref_xpts_by_player, xpts_p).correlation),
            "shooter_poe_spearman": float(stats.spearmanr(ref_poe_by_player, poe_p).correlation),
            "n_windows": int(len(win_items)),
            "window_pre_blep_r": float(np.corrcoef(ref_pre, p_pre)[0, 1]),
            "window_delta_blep_r": float(np.corrcoef(ref_del, p_del)[0, 1]),
            "action_kind_rank_spearman": float(stats.spearmanr(ref_kind_means, p_kind_means).correlation),
            "delta_sign_agreement": float(np.mean(np.sign(ref_del) == np.sign(p_del))),
        })

    draws_df = pd.DataFrame(draw_rows)
    summary = {
        "n_draws": int(n_draws),
        "n_shots": int(len(shot_ref)),
        "n_action_windows": int(len(win_items)),
        "mean_shot_blep_r": float(draws_df["shot_blep_r"].mean()),
        "mean_shot_blep_mae": float(draws_df["shot_blep_mae"].mean()),
        "mean_shooter_xpts_spearman": float(draws_df["shooter_xpts_spearman"].mean()),
        "mean_shooter_poe_spearman": float(draws_df["shooter_poe_spearman"].mean()),
        "mean_window_pre_blep_r": float(draws_df["window_pre_blep_r"].mean()),
        "mean_window_delta_blep_r": float(draws_df["window_delta_blep_r"].mean()),
        "mean_action_kind_rank_spearman": float(draws_df["action_kind_rank_spearman"].mean()),
        "mean_delta_sign_agreement": float(draws_df["delta_sign_agreement"].mean()),
    }
    return {"draws": draws_df, "summary": summary}


def evaluate_prospective_next_3s(
    frame_df: pd.DataFrame,
    games: Iterable[GameBundle],
    horizon_s: float = 3.0,
) -> pd.DataFrame:
    """Strict 10-fold Leave-One-Game-Out CV predicting next-3s events from live half-court frames.

    Compares nested feature sets (ball_only, baseline_16, baseline_16+BLEP, baseline_16+BLEP+1s_dyn,
    and BLEP_only) under both Linear (Logistic/Ridge) and Gradient-Boosted (HistGradientBoosting)
    learners across 7 downstream targets.
    """
    if frame_df.empty:
        return pd.DataFrame()

    hz_frames = int(round(horizon_s * FPS))
    game_map = {g.game_id: g for g in games}

    # Construct future-event targets within `horizon_s` seconds of the SAME chance
    target_parts = []
    for gid, gdf in frame_df.groupby("game_id", sort=False):
        g = game_map.get(int(gid))
        if g is None:
            continue
        frames = gdf["frame"].values
        cids = gdf["chance_id"].values
        n = len(gdf)

        # Build chance_id -> array of row positions in gdf for O(1) per-event lookup
        cid_to_rows: Dict[str, np.ndarray] = {}
        for cid_u, idx_arr in pd.Series(np.arange(n)).groupby(cids):
            cid_to_rows[str(cid_u)] = idx_arr.values

        def _within_mask(events_list: list, fcol: str, pred_fn=None) -> np.ndarray:
            out = np.zeros(n, dtype=bool)
            for e in events_list:
                if pred_fn is not None and not pred_fn(e):
                    continue
                f_ev = e.get(fcol)
                cid_e = e.get("chanceId")
                if f_ev is None or cid_e is None:
                    continue
                rpos = cid_to_rows.get(str(cid_e))
                if rpos is None:
                    continue
                f_ev_i = int(f_ev)
                fs = frames[rpos]
                hit = (fs < f_ev_i) & (fs >= f_ev_i - hz_frames)
                if np.any(hit):
                    out[rpos[hit]] = True
            return out

        # Compute true geometric first-paint-entry frame for each paint touch (not touch start outside paint!)
        paint_entries = []
        for t in g.events.get("touches", []):
            if not any(r in ("key", "ra") for r in (t.get("regionsIn") or [])):
                continue
            sf_t, ef_t = t.get("startFrame"), t.get("endFrame")
            cid_t, otid_t, pid_t = t.get("chanceId"), t.get("offTeamId"), t.get("playerId")
            if sf_t is None or ef_t is None or cid_t is None or otid_t is None or pid_t is None:
                continue
            sf_i, ef_i = int(sf_t), int(ef_t)
            pid_i = g.alias_map.get(int(pid_t), int(pid_t))
            otid_i = int(otid_t)
            entry_f = None
            for fi_t in range(sf_i, ef_i + 1, 2):
                fr_t = g.get_oriented_frame(fi_t, otid_i, max_frame_snap=0)
                if fr_t is None:
                    continue
                mp = np.where(fr_t["off_ids"] == pid_i)[0]
                if len(mp):
                    px, py = float(fr_t["off_xy"][mp[0], 0]), float(fr_t["off_xy"][mp[0], 1])
                    if px <= PAINT_X_MAX and abs(py) <= PAINT_HALF_Y:
                        entry_f = fi_t
                        break
            if entry_f is not None:
                paint_entries.append({"chanceId": cid_t, "entryFrame": entry_f})

        shots = g.events.get("shots", [])
        t_dict = {
            "shot_3s": _within_mask(shots, "startFrame"),
            "open_shot_3s": _within_mask(shots, "startFrame", lambda s: s.get("contestLevel") in ("open", "light")),
            "rim_shot_3s": _within_mask(shots, "startFrame", lambda s: s.get("distance") is not None and float(s["distance"]) < 6.0),
            "assist_opp_3s": _within_mask(g.events.get("passes", []), "startFrame", lambda p: bool(p.get("assistOpp"))),
            "paint_touch_3s": _within_mask(paint_entries, "entryFrame"),
        }

        # Continuous target 1: SkillCorner `shotQuality` of the next shot within 3 s
        sq = np.full(n, np.nan, dtype=np.float64)
        shots_sorted = sorted(
            [s for s in shots if s.get("startFrame") is not None and s.get("shotQuality") is not None],
            key=lambda s: int(s["startFrame"]),
        )
        for s in shots_sorted:
            rpos = cid_to_rows.get(str(s.get("chanceId")))
            if rpos is None:
                continue
            f_ev_i = int(s["startFrame"])
            fs = frames[rpos]
            hit = (fs < f_ev_i) & (fs >= f_ev_i - hz_frames) & np.isnan(sq[rpos])
            if np.any(hit):
                sq[rpos[hit]] = float(s["shotQuality"])
        t_dict["next_shot_quality"] = sq

        # Continuous target 2: final chance points scored (honest benchmark)
        ch_pts = {str(c["id"]): float(c.get("ptsScored") or 0.0) for c in g.events.get("chances", [])}
        t_dict["chance_points"] = np.array([ch_pts.get(str(c), np.nan) for c in cids], dtype=np.float64)

        target_parts.append(pd.DataFrame(t_dict, index=gdf.index))

    T = pd.concat(target_parts).loc[frame_df.index]

    feature_sets = {
        "ball_only": ["ball_x", "ball_y", "ball_rim_dist", "shot_clock"],
        "baseline_16": BASELINE_16_COLS,
        "baseline_16+BLEP": BASELINE_16_COLS + BLEP_LIVE_COLS,
        "baseline_16+BLEP+dyn": BASELINE_16_COLS + BLEP_LIVE_COLS + BLEP_DYN_COLS,
        "BLEP_only": BLEP_LIVE_COLS,
    }

    n_games = frame_df["game_id"].nunique()
    gkf = GroupKFold(n_splits=max(2, min(10, n_games)))
    groups_all = frame_df["game_id"].values

    results = []
    targets_spec = [
        ("shot_3s", "clf"),
        ("open_shot_3s", "clf"),
        ("rim_shot_3s", "clf"),
        ("assist_opp_3s", "clf"),
        ("paint_touch_3s", "clf"),
        ("next_shot_quality", "reg"),
        ("chance_points", "reg"),
    ]

    for tname, kind in targets_spec:
        y_raw = T[tname].values.astype(np.float64)
        ok = np.isfinite(y_raw)
        if int(ok.sum()) < 50:
            continue
        y = y_raw[ok].astype(int) if kind == "clf" else y_raw[ok]
        grp = groups_all[ok]
        if kind == "clf" and len(np.unique(y)) < 2:
            continue

        for fs_name, cols in feature_sets.items():
            X = frame_df.loc[ok, cols].values.astype(np.float64)
            X = np.where(np.isfinite(X), X, np.nan)

            # Strictly in-fold median imputation inside Pipeline (zero test-fold leakage!)
            if kind == "clf":
                learners = [
                    ("logit", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=500)), X),
                    (
                        "gbm",
                        HistGradientBoostingClassifier(
                            max_iter=60,
                            learning_rate=0.08,
                            max_leaf_nodes=15,
                            min_samples_leaf=50,
                            max_bins=64,
                            early_stopping=False,
                            random_state=42,
                        ),
                        X,
                    ),
                ]
            else:
                learners = [
                    ("ridge", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0)), X),
                    (
                        "gbm",
                        HistGradientBoostingRegressor(
                            max_iter=60,
                            learning_rate=0.08,
                            max_leaf_nodes=15,
                            min_samples_leaf=50,
                            max_bins=64,
                            early_stopping=False,
                            random_state=42,
                        ),
                        X,
                    ),
                ]

            splits = list(gkf.split(X, y, grp))

            for mname, clf, X_use in learners:
                pred = np.full(len(y), np.nan, dtype=np.float64)
                fold_scores = []
                for tr_idx, te_idx in splits:
                    m_fold = clone(clf)
                    m_fold.fit(X_use[tr_idx], y[tr_idx])
                    if kind == "clf":
                        p_te = m_fold.predict_proba(X_use[te_idx])[:, 1]
                        pred[te_idx] = p_te
                        if 0.0 < y[te_idx].mean() < 1.0:
                            fold_scores.append(float(roc_auc_score(y[te_idx], p_te)))
                    else:
                        p_te = m_fold.predict(X_use[te_idx])
                        pred[te_idx] = p_te
                        fold_scores.append(float(r2_score(y[te_idx], p_te)))

                if kind == "clf":
                    results.append({
                        "target": tname,
                        "kind": kind,
                        "model": mname,
                        "features": fs_name,
                        "n": int(len(y)),
                        "rate": float(y.mean()),
                        "auc": float(roc_auc_score(y, pred)),
                        "auc_fold_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else np.nan,
                        "logloss": float(log_loss(y, np.clip(pred, 1e-6, 1.0 - 1e-6))),
                        "r2": np.nan,
                        "r2_fold_sd": np.nan,
                    })
                else:
                    results.append({
                        "target": tname,
                        "kind": kind,
                        "model": mname,
                        "features": fs_name,
                        "n": int(len(y)),
                        "rate": np.nan,
                        "auc": np.nan,
                        "auc_fold_sd": np.nan,
                        "logloss": np.nan,
                        "r2": float(r2_score(y, pred)),
                        "r2_fold_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else np.nan,
                    })

    return pd.DataFrame(results)
