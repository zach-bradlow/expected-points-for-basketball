"""Data loading, GitHub auto-fetching, player ID canonicalization, and court orientation normalization.

Supports zero-setup reproducibility directly from SkillCorner/opendata-basketball on GitHub
while transparently using a local checkout or cache directory when available.
"""

from __future__ import annotations

import gzip
import json
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit

# FIBA / Liga ACB court geometry in SkillCorner coordinates (feet, origin at center court)
# Verified empirically to 0.0000 ft median residual against SkillCorner `shots.distance`.
HOOP_XY = np.array([-40.75, 0.0], dtype=np.float64)
COURT_HALF_X = 45.93  # 28m / 2 = 14m = 45.93 ft
COURT_HALF_Y = 24.61  # 15m / 2 = 7.5m = 24.61 ft
THREE_PT_ARC_FT = 22.15  # 6.75m FIBA 3-point arc
THREE_PT_CORNER_FT = 21.65  # 6.60m FIBA corner 3 distance from hoop center
THREE_PT_CORNER_Y_FT = 21.65  # |y| threshold for corner 3 straight line
THREE_PT_CORNER_X_MAX = float(HOOP_XY[0] + np.sqrt(THREE_PT_ARC_FT**2 - THREE_PT_CORNER_Y_FT**2))  # -36.07 ft exact FIBA tangent join
RESTRICTED_AREA_FT = 4.10  # 1.25m FIBA no-charge semicircle
PAINT_X_MAX = -26.90  # baseline (-45.93) + 5.80m (19.03 ft)
PAINT_HALF_Y = 8.04  # 4.90m / 2 = 2.45m = 8.04 ft

FPS = 25.0
MAX_PLAYER_SPEED_FPS = 25.0  # physical sprint cap (~17 mph) for velocity smoothing

GAME_IDS: List[int] = [
    114086,
    114099,
    114169,
    114234,
    114243,
    178442,
    179612,
    184439,
    188630,
    191313,
]

RAW_BASE = "https://raw.githubusercontent.com/SkillCorner/opendata-basketball/main/data"
MEDIA_BASE = "https://media.githubusercontent.com/media/SkillCorner/opendata-basketball/main/data"


def is_three_pointer(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return boolean mask indicating FIBA 3-point territory relative to offensive hoop (-40.75, 0)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dist = np.hypot(x - HOOP_XY[0], y - HOOP_XY[1])
    # Corner straight lines run parallel to sidelines at |y| >= 21.65 ft up to exact arc join (-36.07 ft)
    in_corner_three = (x <= THREE_PT_CORNER_X_MAX) & (np.abs(y) >= THREE_PT_CORNER_Y_FT)
    beyond_arc = dist >= THREE_PT_ARC_FT
    return in_corner_three | beyond_arc


def centroid_to_foot_xy(xy: np.ndarray, max_offset_ft: float = 1.0) -> np.ndarray:
    """Shift tracked overhead player body centroids outward along hoop-to-player ray near the 3PT arc.

    SkillCorner tracks overhead torso centroids, which sit ~0.8-1.0 ft closer to the basket than
    planted feet when squaring up for a jumper. A smooth radial ramp applies 0.0 ft shift in the
    paint (hd <= 14 ft) and +max_offset_ft near the 3PT arc (hd >= 20 ft), cutting live 3PT
    centroid misclassifications in half (81 -> 38 across 1,322 shots, 97.1% accuracy) without
    distorting rim/paint coordinates or painted court lines.
    """
    pts = np.atleast_2d(np.asarray(xy, dtype=np.float64))
    dx = pts[:, 0] - HOOP_XY[0]
    dy = pts[:, 1] - HOOP_XY[1]
    hd = np.hypot(dx, dy)
    safe_hd = np.maximum(hd, 1e-6)
    shift = max_offset_ft * expit((hd - 17.0) / 1.5)
    out = pts.copy()
    out[:, 0] = pts[:, 0] + shift * (dx / safe_hd)
    out[:, 1] = pts[:, 1] + shift * (dy / safe_hd)
    return out


def is_low_confidence_frame(
    frame_state: dict,
    max_extrap: int = 8,
    max_mean_err: float = 4.0,
) -> bool:
    """Return True for broadcast camera cutaway frames where tracking is effectively blind.

    Flags frames where >= `max_extrap` of 10 players are extrapolated (`isDetected == 0`)
    or mean `predError` across all 10 players exceeds `max_mean_err` ft (~2.1% of half-court play).
    """
    n_extrap = int(10 - np.sum(frame_state["off_det"]) - np.sum(frame_state["def_det"]))
    mean_err = float(0.5 * (np.mean(frame_state["off_err"]) + np.mean(frame_state["def_err"])))
    return (n_extrap >= max_extrap) or (mean_err > max_mean_err)


def point_value(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return shot point value (2.0 or 3.0) for each court coordinate (x, y)."""
    return np.where(is_three_pointer(x, y), 3.0, 2.0)


ZONES_8: Tuple[str, ...] = (
    "rim",
    "paint_non_ra",
    "mid_range",
    "corner_3_left",
    "corner_3_right",
    "wing_3_left",
    "wing_3_right",
    "top_3",
)
ZONES_5: Tuple[str, ...] = (
    "rim",
    "paint_non_ra",
    "mid_range",
    "corner_3",
    "above_break_3",
)

# Exact polar angle thresholds (degrees from hoop center) matching SkillCorner ACB shot regions (100% match)
CORNER_3_ANGLE_DEG = 78.0
WING_3_ANGLE_DEG = 23.15


def classify_court_zone(x: np.ndarray, y: np.ndarray, n_zones: int = 8) -> np.ndarray:
    """Map oriented (x, y) coordinates into canonical SkillCorner shooting zones.

    Default `n_zones=8`: 'rim', 'paint_non_ra', 'mid_range', 'corner_3_left',
    'corner_3_right', 'wing_3_left', 'wing_3_right', 'top_3' (matches SkillCorner's
    labeled 3PT shot regions with 100% accuracy using polar angle from hoop center).
    Also supports `n_zones=5` ('rim', 'paint_non_ra', 'mid_range', 'corner_3', 'above_break_3').
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    dist = np.hypot(x - HOOP_XY[0], y - HOOP_XY[1])
    ang = np.degrees(np.arctan2(y - HOOP_XY[1], x - HOOP_XY[0]))
    three = is_three_pointer(x, y)

    zones = np.full(x.shape, "mid_range", dtype=object)
    # Paint & rim
    in_paint = (x >= -COURT_HALF_X - 2.0) & (x <= PAINT_X_MAX) & (np.abs(y) <= PAINT_HALF_Y)
    zones = np.where(in_paint, "paint_non_ra", zones)
    zones = np.where(dist <= RESTRICTED_AREA_FT + 0.5, "rim", zones)

    if n_zones == 5:
        is_corner = three & (np.abs(ang) >= CORNER_3_ANGLE_DEG)
        zones = np.where(three & (~is_corner), "above_break_3", zones)
        zones = np.where(is_corner, "corner_3", zones)
        return zones

    # 8-zone partition (attacking -x -> left side is +y, right side is -y)
    zones = np.where(three, "top_3", zones)
    zones = np.where(three & (ang >= WING_3_ANGLE_DEG), "wing_3_left", zones)
    zones = np.where(three & (ang <= -WING_3_ANGLE_DEG), "wing_3_right", zones)
    zones = np.where(three & (ang >= CORNER_3_ANGLE_DEG), "corner_3_left", zones)
    zones = np.where(three & (ang <= -CORNER_3_ANGLE_DEG), "corner_3_right", zones)
    return zones


def compute_smooth_zone_weights(
    x: np.ndarray,
    y: np.ndarray,
    n_zones: int = 8,
    sigma_ang_deg: float = 8.0,
) -> np.ndarray:
    """Compute continuous spatial zone weights summing to 1.0 everywhere on the half court.

    Adapts Shortridge, Goldsberry & Adams (2014) and Miller, Bornn, Adams & Goldsberry (2014):
    smoothly blends shooting priors across interior 2PT zones and across all 5 perimeter 3PT
    zones (using ordered cumulative sigmoids along polar hoop angle) while preserving the exact
    physical 2PT -> 3PT scoring jump at the FIBA 3-point arc.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    hd = np.hypot(x - HOOP_XY[0], y - HOOP_XY[1])
    ang = np.degrees(np.arctan2(y - HOOP_XY[1], x - HOOP_XY[0]))
    three = is_three_pointer(x, y)

    # Inside 2PT territory: smooth rim radius + radial short-paint extent (~4.5..9 ft) fading into mid-range by the FT line
    w_rim_raw = expit((4.6 - hd) / 1.4)
    in_paint_box = expit(np.minimum(PAINT_X_MAX - x, PAINT_HALF_Y - np.abs(y)) / 2.0)
    short_paint_rad = expit((9.0 - hd) / 1.8)
    in_paint_soft = in_paint_box * short_paint_rad
    w_rim = np.where(~three, w_rim_raw, 0.0)
    w_paint = np.where(~three, (1.0 - w_rim_raw) * in_paint_soft, 0.0)
    w_mid = np.where(~three, (1.0 - w_rim_raw) * (1.0 - in_paint_soft), 0.0)

    if n_zones == 5:
        w_c3 = np.where(three, expit((np.abs(ang) - CORNER_3_ANGLE_DEG) / sigma_ang_deg), 0.0)
        w_ab3 = np.where(three, 1.0 - w_c3, 0.0)
        return np.stack([w_rim, w_paint, w_mid, w_c3, w_ab3], axis=-1)

    # Inside 3PT territory: ordered cumulative sigmoids along polar angle (-180..+180 deg)
    # Guarantees non-negative weights summing identically to 1.0 with symmetric left/right blending.
    c1 = expit((ang + CORNER_3_ANGLE_DEG) / sigma_ang_deg)
    c2 = expit((ang + WING_3_ANGLE_DEG) / sigma_ang_deg)
    c3 = expit((ang - WING_3_ANGLE_DEG) / sigma_ang_deg)
    c4 = expit((ang - CORNER_3_ANGLE_DEG) / sigma_ang_deg)

    w_c3_r = np.where(three, 1.0 - c1, 0.0)
    w_w3_r = np.where(three, c1 - c2, 0.0)
    w_top = np.where(three, c2 - c3, 0.0)
    w_w3_l = np.where(three, c3 - c4, 0.0)
    w_c3_l = np.where(three, c4, 0.0)

    return np.stack([w_rim, w_paint, w_mid, w_c3_l, w_c3_r, w_w3_l, w_w3_r, w_top], axis=-1)


@dataclass
class GameBundle:
    """Container for one game's metadata, dynamic events, and compact 25 fps tracking arrays."""

    game_id: int
    game_data: dict
    events: dict
    home_team_id: int
    away_team_id: int
    home_team_name: str
    away_team_name: str
    player_names: Dict[int, str]
    player_teams: Dict[int, int]
    attack_sign: Dict[Tuple[int, int], int]
    # Compact live-frame tracking arrays (only frames with exact 5v5 players)
    frame_idx: np.ndarray  # (T,) int32
    frame_to_pos: Dict[int, int]
    period: np.ndarray  # (T,) int8
    game_clock: np.ndarray  # (T,) float32
    shot_clock: np.ndarray  # (T,) float32
    home_ids: np.ndarray  # (T, 5) int32 (canonicalized)
    away_ids: np.ndarray  # (T, 5) int32 (canonicalized)
    home_xy: np.ndarray  # (T, 5, 2) float32 (raw camera coordinates)
    away_xy: np.ndarray  # (T, 5, 2) float32
    home_vxy: np.ndarray  # (T, 5, 2) float32 (smoothed 2D velocity in raw coords, ft/s)
    away_vxy: np.ndarray  # (T, 5, 2) float32
    home_err: np.ndarray  # (T, 5) float32
    away_err: np.ndarray  # (T, 5) float32
    home_det: np.ndarray  # (T, 5) uint8
    away_det: np.ndarray  # (T, 5) uint8
    ball_xyz: np.ndarray  # (T, 3) float32 (raw camera xy + real height z)
    ball_err: np.ndarray  # (T,) float32
    alias_map: Dict[int, int] = field(default_factory=dict)

    def _ensure_cns_index(self) -> None:
        """Lazily build strictly causal per-player catch-and-shoot frame windows (0 dribbles, <= 1.5s hold)."""
        if hasattr(self, "_cns_windows"):
            return
        # Map raw touch player IDs to canonical IDs present in tracking arrays
        first_drib: Dict[str, int] = {}
        for d in self.events.get("dribbles", []):
            tid = d.get("touchId")
            if tid:
                df = int(d.get("startFrame", d.get("frame", 10**9)))
                if tid not in first_drib or df < first_drib[tid]:
                    first_drib[tid] = df
        max_hold_f = int(round(1.5 * FPS))
        windows: Dict[int, List[Tuple[int, int]]] = {}
        for t in self.events.get("touches", []):
            pid = t.get("playerId")
            sf = t.get("startFrame")
            ef = t.get("endFrame")
            if pid is None or sf is None or ef is None:
                continue
            s_i, e_i = int(sf), int(ef)
            fd = first_drib.get(t.get("id", ""), 10**9)
            cns_end = min(e_i, fd - 1, s_i + max_hold_f)
            if cns_end >= s_i:
                cid = self.alias_map.get(int(pid), int(pid))
                windows.setdefault(cid, []).append((s_i, cns_end))
        for pid in windows:
            windows[pid].sort()
        self._cns_windows = windows

    def is_player_cns_at_frame(self, frame: int, player_id: int) -> bool:
        """Strictly causal check: True iff player caught ball <=1.5s ago with zero dribbles so far."""
        self._ensure_cns_index()
        wins = self._cns_windows.get(int(player_id))
        if not wins:
            return False
        # Binary search for latest window starting <= frame
        lo, hi = 0, len(wins) - 1
        ans = -1
        while lo <= hi:
            mid = (lo + hi) >> 1
            if wins[mid][0] <= frame:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return ans >= 0 and wins[ans][0] <= frame <= wins[ans][1]

    def get_oriented_frame(
        self,
        frame: int,
        off_team_id: int,
        max_frame_snap: int = 2,
        skip_low_confidence: bool = False,
    ) -> Optional[dict]:
        """Return tracking state at `frame` oriented so offensive hoop is at (-40.75, 0.0).

        Returns None if no live 5v5 frame exists within `max_frame_snap` frames, or if
        `skip_low_confidence=True` and the frame is a broadcast camera cutaway.
        """
        pos = self.frame_to_pos.get(frame)
        if pos is None and max_frame_snap > 0:
            for d in range(1, max_frame_snap + 1):
                if (frame + d) in self.frame_to_pos:
                    pos = self.frame_to_pos[frame + d]
                    break
                if (frame - d) in self.frame_to_pos:
                    pos = self.frame_to_pos[frame - d]
                    break
        if pos is None:
            return None

        per = int(self.period[pos])
        sign = float(self.attack_sign.get((per, off_team_id), 1))
        home_is_off = off_team_id == self.home_team_id

        if home_is_off:
            off_ids, def_ids = self.home_ids[pos], self.away_ids[pos]
            off_xy, def_xy = self.home_xy[pos] * sign, self.away_xy[pos] * sign
            off_vxy, def_vxy = self.home_vxy[pos] * sign, self.away_vxy[pos] * sign
            off_err, def_err = self.home_err[pos], self.away_err[pos]
            off_det, def_det = self.home_det[pos], self.away_det[pos]
        else:
            off_ids, def_ids = self.away_ids[pos], self.home_ids[pos]
            off_xy, def_xy = self.away_xy[pos] * sign, self.home_xy[pos] * sign
            off_vxy, def_vxy = self.away_vxy[pos] * sign, self.home_vxy[pos] * sign
            off_err, def_err = self.away_err[pos], self.home_err[pos]
            off_det, def_det = self.away_det[pos], self.home_det[pos]

        ball = self.ball_xyz[pos].copy()
        ball[0] *= sign
        ball[1] *= sign

        cur_f = int(self.frame_idx[pos])
        state = {
            "frame": cur_f,
            "period": per,
            "game_clock": float(self.game_clock[pos]),
            "shot_clock": float(self.shot_clock[pos]),
            "off_ids": off_ids,
            "def_ids": def_ids,
            "off_cns_mask": np.array([self.is_player_cns_at_frame(cur_f, int(pid)) for pid in off_ids], dtype=bool),
            "off_xy": off_xy.astype(np.float64),
            "def_xy": def_xy.astype(np.float64),
            "off_vxy": off_vxy.astype(np.float64),
            "def_vxy": def_vxy.astype(np.float64),
            "off_err": off_err.astype(np.float64),
            "def_err": def_err.astype(np.float64),
            "off_det": off_det,
            "def_det": def_det,
            "ball_xyz": ball.astype(np.float64),
            "ball_err": float(self.ball_err[pos]),
        }
        low_conf = is_low_confidence_frame(state)
        state["low_confidence"] = low_conf
        if skip_low_confidence and low_conf:
            return None
        return state


def _compute_player_velocities(
    frame_idx: np.ndarray, ids: np.ndarray, xy: np.ndarray, half_window: int = 2
) -> np.ndarray:
    """Compute smoothed 2D velocity (vx, vy) per player across continuous 25 fps trajectories.

    Matches by canonical player ID between frame `t - k` and `t + k` (up to `half_window` frames)
    so lineup order permutations never corrupt derivatives, and caps extreme outlier spikes.
    """
    n_frames, n_players = ids.shape
    vxy = np.zeros((n_frames, n_players, 2), dtype=np.float32)

    # Collect frame positions per unique player_id for fast vectorized finite differences
    unique_pids = np.unique(ids)
    for pid in unique_pids:
        if pid < 0:
            continue
        rows, cols = np.where(ids == pid)
        if len(rows) < 2:
            continue
        f_seq = frame_idx[rows]
        p_seq = xy[rows, cols]  # (M, 2)

        # Split into contiguous 25 fps segments (gaps > 2 frames break segment)
        gaps = np.diff(f_seq)
        breaks = np.where(gaps > 2)[0] + 1
        starts = np.concatenate([[0], breaks])
        ends = np.concatenate([breaks, [len(rows)]])

        for s, e in zip(starts, ends):
            m = e - s
            if m < 2:
                continue
            seg_f = f_seq[s:e].astype(np.float64)
            seg_p = p_seq[s:e].astype(np.float64)
            seg_v = np.zeros_like(seg_p)

            # Symmetric finite difference with radius `half_window` (~0.16s span at 25fps)
            idx = np.arange(m)
            lo = np.maximum(0, idx - half_window)
            hi = np.minimum(m - 1, idx + half_window)
            dt = (seg_f[hi] - seg_f[lo]) / FPS
            valid = dt > 0
            seg_v[valid] = (seg_p[hi[valid]] - seg_p[lo[valid]]) / dt[valid, None]

            # Speed clip to physical sprint bound
            spd = np.hypot(seg_v[:, 0], seg_v[:, 1])
            over = spd > MAX_PLAYER_SPEED_FPS
            if np.any(over):
                seg_v[over] *= (MAX_PLAYER_SPEED_FPS / spd[over])[:, None]

            vxy[rows[s:e], cols[s:e]] = seg_v.astype(np.float32)

    return vxy


def _infer_attack_signs(
    events: dict,
    frame_to_pos: Dict[int, int],
    period: np.ndarray,
    home_ids: np.ndarray,
    away_ids: np.ndarray,
    home_xy: np.ndarray,
    away_xy: np.ndarray,
    home_team_id: int,
    away_team_id: int,
    alias_map: Dict[int, int],
) -> Tuple[Dict[Tuple[int, int], int], float]:
    """Infer exact orientation sign (+1 = id, -1 = 180-deg rotation) per (period, off_team_id)."""
    votes: Dict[Tuple[int, int], List[int]] = {}
    residuals: List[float] = []

    for s in events.get("shots", []):
        loc = s.get("location")
        if not loc or loc[0] is None or loc[1] is None:
            continue
        pos = frame_to_pos.get(s["startFrame"])
        if pos is None:
            continue
        sid = alias_map.get(s["shooterId"], s["shooterId"])
        sx, sy = float(loc[0]), float(loc[1])

        # Find shooter in home or away
        tx, ty = None, None
        m_h = np.where(home_ids[pos] == sid)[0]
        if len(m_h):
            tx, ty = float(home_xy[pos, m_h[0], 0]), float(home_xy[pos, m_h[0], 1])
        else:
            m_a = np.where(away_ids[pos] == sid)[0]
            if len(m_a):
                tx, ty = float(away_xy[pos, m_a[0], 0]), float(away_xy[pos, m_a[0], 1])
        if tx is None:
            continue

        d_pos = np.hypot(tx - sx, ty - sy)
        d_neg = np.hypot(-tx - sx, -ty - sy)
        sign = 1 if d_pos <= d_neg else -1
        residuals.append(min(d_pos, d_neg))
        votes.setdefault((int(s["period"]), int(s["offTeamId"])), []).append(sign)

    attack_sign: Dict[Tuple[int, int], int] = {}
    for key, vals in votes.items():
        attack_sign[key] = 1 if sum(vals) >= 0 else -1

    # Ensure both teams have opposite signs in every period present in tracking
    for per in np.unique(period):
        p = int(per)
        kh, ka = (p, home_team_id), (p, away_team_id)
        if kh in attack_sign and ka not in attack_sign:
            attack_sign[ka] = -attack_sign[kh]
        elif ka in attack_sign and kh not in attack_sign:
            attack_sign[kh] = -attack_sign[ka]
        elif kh not in attack_sign and ka not in attack_sign:
            attack_sign[kh], attack_sign[ka] = 1, -1

    med_res = float(np.median(residuals)) if residuals else float("nan")
    return attack_sign, med_res


class SkillCornerDataset:
    """Unified interface to SkillCorner ACB 2025-26 aggregates, dynamic events, and 25fps tracking."""

    def __init__(
        self,
        repo_dir: Optional[Path | str] = None,
        cache_dir: Optional[Path | str] = None,
    ) -> None:
        sibling_root = Path(__file__).resolve().parents[3]
        if repo_dir is not None:
            self.repo_dir = Path(repo_dir)
        elif os.environ.get("OPEN_SPACES_REPO_DIR"):
            self.repo_dir = Path(os.environ["OPEN_SPACES_REPO_DIR"])
        else:
            sibling_repo = sibling_root / "opendata-basketball"
            self.repo_dir = sibling_repo if sibling_repo.exists() else None

        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        elif os.environ.get("OPEN_SPACES_CACHE_DIR"):
            self.cache_dir = Path(os.environ["OPEN_SPACES_CACHE_DIR"])
        else:
            sibling_cache = sibling_root / "cache"
            self.cache_dir = sibling_cache if sibling_cache.exists() else Path.home() / ".cache" / "expected-points-for-basketball"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "npz").mkdir(parents=True, exist_ok=True)

        self._alias_map: Optional[Dict[int, int]] = None
        self._canonical_names: Optional[Dict[int, str]] = None

    def _ensure_file(self, rel_path: str, is_lfs: bool = False) -> Path:
        """Locate file in local checkout or cache, downloading from GitHub if needed."""
        # 1. Local repo checkout (skip if LFS pointer)
        if self.repo_dir is not None and not is_lfs:
            p = self.repo_dir / "data" / rel_path
            if p.exists():
                return p
        # 2. Flat cache for tracking files (matches existing cache/{gid}_tracking_data.jsonl.gz)
        if is_lfs:
            flat = self.cache_dir / Path(rel_path).name
            if flat.exists() and flat.stat().st_size > 1_000_000:
                return flat
            if self.repo_dir is not None:
                p = self.repo_dir / "data" / rel_path
                if p.exists() and p.stat().st_size > 1_000_000:
                    return p
            target = flat
        else:
            target = self.cache_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                return target

        url = f"{MEDIA_BASE if is_lfs else RAW_BASE}/{rel_path}"
        tmp = target.with_name(f".{target.name}.part")
        try:
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, target)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
        return target

    @property
    def alias_map(self) -> Dict[int, int]:
        if self._alias_map is None:
            df = pd.read_csv(self._ensure_file("player_id_aliases.csv"))
            self._alias_map = dict(zip(df["player_id"].astype(int), df["canonical_player_id"].astype(int)))
            self._canonical_names = dict(zip(df["canonical_player_id"].astype(int), df["canonical_player_name"]))
        return self._alias_map

    def canon_id(self, pid: Optional[int]) -> Optional[int]:
        if pid is None or (isinstance(pid, float) and np.isnan(pid)):
            return None
        ipid = int(pid)
        return self.alias_map.get(ipid, ipid)

    def load_aggregates(self) -> Dict[str, pd.DataFrame]:
        """Load the three 293-game ACB 2025-26 season aggregate tables with canonical_player_id."""
        out = {}
        for key, fname in [
            ("shots", "aggregates/acb_shotsaggregates_20252026.csv"),
            ("drives", "aggregates/acb_drivesaggregates_20252026.csv"),
            ("picks", "aggregates/acb_picksaggregates_20252026.csv"),
        ]:
            df = pd.read_csv(self._ensure_file(fname)).copy()
            canon_col = pd.Series(
                [self.alias_map.get(int(x), int(x)) for x in df["player_id"]],
                index=df.index,
                name="canonical_player_id",
            )
            df = pd.concat([df, canon_col], axis=1)
            out[key] = df
        return out

    def load_game(self, game_id: int, force_rebuild_npz: bool = False) -> GameBundle:
        """Load one game's metadata, canonicalized events, and fast 25 fps tracking arrays."""
        gd_path = self._ensure_file(f"matches/{game_id}/{game_id}_game_data.json")
        ev_path = self._ensure_file(f"matches/{game_id}/{game_id}_dynamic_events.json")
        game_data = json.loads(gd_path.read_text())
        events = json.loads(ev_path.read_text())

        home_team_id = int(game_data["homeTeam"]["teamId"])
        away_team_id = int(game_data["awayTeam"]["teamId"])
        home_team_name = game_data["homeTeam"]["teamName"]
        away_team_name = game_data["awayTeam"]["teamName"]

        amap = self.alias_map
        player_names: Dict[int, str] = {}
        player_teams: Dict[int, int] = {}
        for team in (game_data["homeTeam"], game_data["awayTeam"]):
            tid = int(team["teamId"])
            for pl in team["players"]:
                cid = amap.get(int(pl["playerId"]), int(pl["playerId"]))
                full = f"{pl.get('firstName', '').strip()} {pl.get('lastName', '').strip()}".strip()
                player_names[cid] = self._canonical_names.get(cid, full) if self._canonical_names else full
                player_teams[cid] = tid

        npz_path = self.cache_dir / "npz" / f"{game_id}.npz"
        if npz_path.exists() and not force_rebuild_npz:
            z = np.load(npz_path)
            frame_idx = z["frame_idx"]
            period = z["period"]
            game_clock = z["game_clock"]
            shot_clock = z["shot_clock"]
            home_ids = z["home_ids"]
            away_ids = z["away_ids"]
            home_xy = z["home_xy"]
            away_xy = z["away_xy"]
            home_vxy = z["home_vxy"]
            away_vxy = z["away_vxy"]
            home_err = z["home_err"]
            away_err = z["away_err"]
            home_det = z["home_det"]
            away_det = z["away_det"]
            ball_xyz = z["ball_xyz"]
            ball_err = z["ball_err"]
        else:
            tr_path = self._ensure_file(f"matches/{game_id}/{game_id}_tracking_data.jsonl.gz", is_lfs=True)
            f_idx, f_per, f_gc, f_sc = [], [], [], []
            h_ids, a_ids = [], []
            h_xy, a_xy = [], []
            h_err, a_err = [], []
            h_det, a_det = [], []
            b_xyz, b_err = [], []

            with gzip.open(tr_path, "rt") as f:
                for line in f:
                    r = json.loads(line)
                    hp = r["homePlayers"]
                    ap = r["awayPlayers"]
                    if len(hp) != 5 or len(ap) != 5:
                        continue
                    f_idx.append(r["frameIdx"])
                    f_per.append(r["period"])
                    f_gc.append(r["gameClock"] if r["gameClock"] is not None else np.nan)
                    f_sc.append(r["shotClock"] if r["shotClock"] is not None else np.nan)

                    h_ids.append([amap.get(int(p["playerId"]), int(p["playerId"])) for p in hp])
                    a_ids.append([amap.get(int(p["playerId"]), int(p["playerId"])) for p in ap])
                    h_xy.append([p["xyz"][:2] for p in hp])
                    a_xy.append([p["xyz"][:2] for p in ap])
                    h_err.append([p["predError"] if p.get("predError") is not None else np.nan for p in hp])
                    a_err.append([p["predError"] if p.get("predError") is not None else np.nan for p in ap])
                    h_det.append([int(bool(p.get("isDetected", 0))) for p in hp])
                    a_det.append([int(bool(p.get("isDetected", 0))) for p in ap])

                    b = r.get("ball") or {}
                    if "xyz" in b and b["xyz"] is not None:
                        b_xyz.append(b["xyz"][:3])
                        b_err.append(b["predError"] if b.get("predError") is not None else np.nan)
                    else:
                        b_xyz.append([np.nan, np.nan, np.nan])
                        b_err.append(np.nan)

            frame_idx = np.asarray(f_idx, dtype=np.int32)
            period = np.asarray(f_per, dtype=np.int8)
            game_clock = np.asarray(f_gc, dtype=np.float32)
            shot_clock = np.asarray(f_sc, dtype=np.float32)
            home_ids = np.asarray(h_ids, dtype=np.int32)
            away_ids = np.asarray(a_ids, dtype=np.int32)
            home_xy = np.asarray(h_xy, dtype=np.float32)
            away_xy = np.asarray(a_xy, dtype=np.float32)
            home_err = np.asarray(h_err, dtype=np.float32)
            away_err = np.asarray(a_err, dtype=np.float32)
            home_det = np.asarray(h_det, dtype=np.uint8)
            away_det = np.asarray(a_det, dtype=np.uint8)
            ball_xyz = np.asarray(b_xyz, dtype=np.float32)
            ball_err = np.asarray(b_err, dtype=np.float32)

            home_vxy = _compute_player_velocities(frame_idx, home_ids, home_xy)
            away_vxy = _compute_player_velocities(frame_idx, away_ids, away_xy)

            np.savez_compressed(
                npz_path,
                frame_idx=frame_idx,
                period=period,
                game_clock=game_clock,
                shot_clock=shot_clock,
                home_ids=home_ids,
                away_ids=away_ids,
                home_xy=home_xy,
                away_xy=away_xy,
                home_vxy=home_vxy,
                away_vxy=away_vxy,
                home_err=home_err,
                away_err=away_err,
                home_det=home_det,
                away_det=away_det,
                ball_xyz=ball_xyz,
                ball_err=ball_err,
            )

        frame_to_pos = {int(f): i for i, f in enumerate(frame_idx)}
        attack_sign, _ = _infer_attack_signs(
            events,
            frame_to_pos,
            period,
            home_ids,
            away_ids,
            home_xy,
            away_xy,
            home_team_id,
            away_team_id,
            amap,
        )

        return GameBundle(
            game_id=game_id,
            game_data=game_data,
            events=events,
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            home_team_name=home_team_name,
            away_team_name=away_team_name,
            player_names=player_names,
            player_teams=player_teams,
            attack_sign=attack_sign,
            frame_idx=frame_idx,
            frame_to_pos=frame_to_pos,
            period=period,
            game_clock=game_clock,
            shot_clock=shot_clock,
            home_ids=home_ids,
            away_ids=away_ids,
            home_xy=home_xy,
            away_xy=away_xy,
            home_vxy=home_vxy,
            away_vxy=away_vxy,
            home_err=home_err,
            away_err=away_err,
            home_det=home_det,
            away_det=away_det,
            ball_xyz=ball_xyz,
            ball_err=ball_err,
            alias_map=dict(amap),
        )

    def load_all_games(self, game_ids: Iterable[int] = GAME_IDS) -> Dict[int, GameBundle]:
        return {gid: self.load_game(gid) for gid in game_ids}
