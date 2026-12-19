"""Publication-quality static figures, 25fps MP4 animations, and interactive play-by-play HTML.

Visualizes:
  1. Single-player vs. Combined Team 'Wide Open Spaces' 2D court heatmaps (FIBA 28x15m geometry)
  2. Play-level Individual Player xPts_i(t) AND Combined Team Floor Value / Total Openness timelines
  3. Synchronized court-heatmap + live-timeline MP4 animations ready for coaching film & YouTube demos
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Modern editorial sans-serif typography (Big Data Bowl / Next Gen Stats aesthetic)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
})

from .data import (
    COURT_HALF_X,
    COURT_HALF_Y,
    FPS,
    HOOP_XY,
    PAINT_HALF_Y,
    PAINT_X_MAX,
    THREE_PT_ARC_FT,
    THREE_PT_CORNER_Y_FT,
    GameBundle,
)
from .xpts import OpenSpacesModel

# Intuitive basketball colormap ("white -> soft light gray -> rose/red -> amber -> bright green -> deep emerald"):
# Unreachable floor stays clean transparent ivory; outer reachable edges fade softly through cool gray
# into rose/coral-red; ~0.90 EP warms through golden amber; wide-open corner 3s (~1.15 EP) glow bright green;
# elite uncontested rim finishes peak in rich deep emerald (1.60+ EP).
def _make_modern_blep_cmap() -> mcolors.LinearSegmentedColormap:
    stops = [
        (0.00, (0.980, 0.973, 0.957, 0.00)),  # transparent warm ivory court floor (0.00 EP)
        (0.15, (0.760, 0.785, 0.820, 0.28)),  # soft light cool gray (0.24 EP, outer reachable halo)
        (0.30, (0.950, 0.690, 0.690, 0.40)),  # muted rose (0.48 EP, smooth gray-to-red bridge)
        (0.44, (0.925, 0.295, 0.295, 0.52)),  # coral-red (0.70 EP, contested / low-value look)
        (0.56, (0.970, 0.725, 0.145, 0.64)),  # warm golden amber (0.90 EP, average look)
        (0.72, (0.130, 0.805, 0.495, 0.78)),  # bright green (1.15 EP, wide-open corner 3 / paint)
        (1.00, (0.012, 0.475, 0.325, 0.92)),  # rich deep emerald (1.60+ EP, uncontested rim finish)
    ]
    cdict = {"red": [], "green": [], "blue": [], "alpha": []}
    for pos, (r, g, b, a) in stops:
        cdict["red"].append((pos, r, r))
        cdict["green"].append((pos, g, g))
        cdict["blue"].append((pos, b, b))
        cdict["alpha"].append((pos, a, a))
    return mcolors.LinearSegmentedColormap("open_spaces_bdb", cdict)


OPEN_SPACES_CMAP = _make_modern_blep_cmap()

# Five high-contrast, colorblind-friendly colors that pop cleanly over white -> red -> green-bean
PLAYER_PALETTE = ["#1d4ed8", "#0891b2", "#7c3aed", "#db2777", "#b45309"]
COURT_FLOOR_BG = "#faf8f4"
COURT_KEY_BG = "#efebe2"
COURT_LINE_COL = "#475569"


def _badge_surname(full: str) -> str:
    """Short readable surname for court player badges (handles Spanish double surnames & suffixes)."""
    toks = full.strip().split()
    if len(toks) <= 1:
        return full[:10]
    if toks[-1].rstrip(".") in {"II", "III", "IV", "Jr", "Sr"} and len(toks) >= 3:
        return toks[-2][:10]
    # Use primary surname: 2nd token when 3+ tokens and 2nd token isn't a tiny particle/middle initial
    if len(toks) >= 3 and len(toks[1].rstrip(".")) >= 4:
        return toks[1][:10]
    return toks[-1][:10]


def _short_name(full: str) -> str:
    parts = full.strip().split()
    if len(parts) <= 1:
        return full
    return f"{parts[0][0]}. {' '.join(parts[1:])}"[:18]


def draw_fiba_half_court(ax: plt.Axes, line_color: str = COURT_LINE_COL, lw: float = 1.35) -> None:
    """Draw modern architectural FIBA 28x15m half-court (warm ivory floor + tinted key)."""
    # Subtle warm court base + architectural painted key underneath translucent heatmap
    court_rect = mpatches.Rectangle(
        (-COURT_HALF_Y, -COURT_HALF_X), 2 * COURT_HALF_Y, COURT_HALF_X,
        facecolor=COURT_FLOOR_BG, edgecolor="none", zorder=0,
    )
    key_rect = mpatches.Rectangle(
        (-PAINT_HALF_Y, -COURT_HALF_X), 2 * PAINT_HALF_Y, PAINT_X_MAX + COURT_HALF_X,
        facecolor=COURT_KEY_BG, edgecolor="none", zorder=0.4,
    )
    ax.add_patch(court_rect)
    ax.add_patch(key_rect)

    # Outer boundary
    ax.plot([-COURT_HALF_Y, COURT_HALF_Y], [-COURT_HALF_X, -COURT_HALF_X], color=line_color, lw=lw * 1.15, zorder=6)
    ax.plot([-COURT_HALF_Y, COURT_HALF_Y], [0.0, 0.0], color=line_color, lw=lw * 0.9, alpha=0.55, zorder=6)
    ax.plot([-COURT_HALF_Y, -COURT_HALF_Y], [-COURT_HALF_X, 0.0], color=line_color, lw=lw * 1.15, zorder=6)
    ax.plot([COURT_HALF_Y, COURT_HALF_Y], [-COURT_HALF_X, 0.0], color=line_color, lw=lw * 1.15, zorder=6)

    # Paint box
    ax.plot([-PAINT_HALF_Y, PAINT_HALF_Y, PAINT_HALF_Y, -PAINT_HALF_Y, -PAINT_HALF_Y],
            [-COURT_HALF_X, -COURT_HALF_X, PAINT_X_MAX, PAINT_X_MAX, -COURT_HALF_X],
            color=line_color, lw=lw, zorder=6)

    # Free-throw circle (radius 1.80m = 5.91 ft)
    theta = np.linspace(0, 2 * np.pi, 120)
    ax.plot(5.91 * np.cos(theta), PAINT_X_MAX + 5.91 * np.sin(theta), color=line_color, lw=lw * 0.95, alpha=0.75, zorder=6)

    # Restricted area semicircle (4.10 ft)
    th_ra = np.linspace(0, np.pi, 60)
    ax.plot(4.10 * np.cos(th_ra), HOOP_XY[0] + 4.10 * np.sin(th_ra), color=line_color, lw=lw * 0.9, alpha=0.80, zorder=6)

    # Exact FIBA 3-point line: straight corners at |y|=21.65 ft joining arc r=22.15 ft tangentially at x=-36.07 ft
    x_join_3 = float(HOOP_XY[0] + np.sqrt(THREE_PT_ARC_FT**2 - THREE_PT_CORNER_Y_FT**2))
    ax.plot([-THREE_PT_CORNER_Y_FT, -THREE_PT_CORNER_Y_FT], [-COURT_HALF_X, x_join_3], color=line_color, lw=lw * 1.05, zorder=6)
    ax.plot([THREE_PT_CORNER_Y_FT, THREE_PT_CORNER_Y_FT], [-COURT_HALF_X, x_join_3], color=line_color, lw=lw * 1.05, zorder=6)
    ys_arc = np.linspace(-THREE_PT_CORNER_Y_FT, THREE_PT_CORNER_Y_FT, 200)
    xs_arc = HOOP_XY[0] + np.sqrt(np.maximum(0.0, THREE_PT_ARC_FT**2 - ys_arc**2))
    ax.plot(ys_arc, xs_arc, color=line_color, lw=lw * 1.05, zorder=6)

    # Backboard & hoop
    ax.plot([-3.0, 3.0], [-42.0, -42.0], color="#0f172a", lw=lw * 1.7, zorder=14)
    hoop = plt.Circle((0.0, HOOP_XY[0]), 0.85, fill=False, edgecolor="#ea580c", lw=2.3, zorder=15)
    ax.add_patch(hoop)

    ax.set_xlim(-COURT_HALF_Y - 1.0, COURT_HALF_Y + 1.0)
    ax.set_ylim(-COURT_HALF_X - 1.0, 0.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def _overlay_voronoi_boundaries(
    ax: plt.Axes,
    gx: np.ndarray,
    gy: np.ndarray,
    owner_idx: np.ndarray,
    in_range_mask: Optional[np.ndarray] = None,
    line_color: str = "#64748b",
) -> None:
    """Draw refined dotted offensive ownership dividers on the half-court."""
    x_mask = gx[0, :] <= 0.05
    gx_sub = gx[:, x_mask]
    gy_sub = gy[:, x_mask]
    own_sub = owner_idx[:, x_mask]
    if in_range_mask is not None:
        m_sub = in_range_mask[:, x_mask]
    else:
        m_sub = np.hypot(gx_sub - HOOP_XY[0], gy_sub - HOOP_XY[1]) <= 32.0

    for k in range(5):
        region = np.where(m_sub & (own_sub == k), 1.0, 0.0)
        if region.max() > 0.5 and region.min() < 0.5:
            ax.contour(
                gy_sub, gx_sub, region,
                levels=[0.5],
                colors=[line_color],
                linewidths=[0.85],
                linestyles=[":"],
                alpha=0.45,
                zorder=8,
            )


def _smooth_ball_display_xyz(ball_xyz_seq: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Remove 1-frame monocular broadcast parallax kinks during airborne passes/shots (display only)."""
    arr = np.array(ball_xyz_seq, dtype=np.float64, copy=True)
    n = len(arr)
    if n < 5:
        return [arr[i] for i in range(n)]
    # Gentle smoothing ONLY on interior airborne frames so release & rim-impact endpoints stay exact
    for _ in range(2):
        nxt = arr.copy()
        for i in range(1, n - 1):
            if np.all(np.isfinite(arr[i - 1 : i + 2])) and arr[i, 2] > 6.5 and arr[i - 1, 2] > 5.5 and arr[i + 1, 2] > 5.5:
                nxt[i, :2] = 0.22 * arr[i - 1, :2] + 0.56 * arr[i, :2] + 0.22 * arr[i + 1, :2]
        arr = nxt
    return [arr[i] for i in range(n)]


def _draw_basketball_marker(ax: plt.Axes, by: float, bx: float, radius: float = 1.32) -> None:
    """Draw a broadcast-grade basketball (soft shadow + white halo + tangerine body + curved seams)."""
    shadow = plt.Circle((by + 0.25, bx - 0.30), radius * 1.28, facecolor="#0f172a", edgecolor="none", alpha=0.16, zorder=19.5)
    halo = plt.Circle((by, bx), radius * 1.34, facecolor="#ffffff", edgecolor="#0f172a", lw=0.75, alpha=0.96, zorder=20)
    ball = plt.Circle((by, bx), radius, facecolor="#ff6a00", edgecolor="#0f172a", lw=1.45, zorder=21)
    ax.add_patch(shadow)
    ax.add_patch(halo)
    ax.add_patch(ball)
    # Curved basketball seams (equator + meridian + twin side ribs)
    t_rib = np.linspace(-0.78, 0.78, 25)
    ax.plot([by - radius * 0.90, by + radius * 0.90], [bx, bx], color="#1e293b", lw=0.85, zorder=22)
    ax.plot([by, by], [bx - radius * 0.90, bx + radius * 0.90], color="#1e293b", lw=0.85, zorder=22)
    ax.plot(by - radius * (0.48 + 0.16 * (1 - t_rib**2)), bx + radius * t_rib, color="#1e293b", lw=0.7, alpha=0.85, zorder=22)
    ax.plot(by + radius * (0.48 + 0.16 * (1 - t_rib**2)), bx + radius * t_rib, color="#1e293b", lw=0.7, alpha=0.85, zorder=22)


def _spread_badge_positions(positions: List[tuple[float, float]]) -> List[tuple[float, float]]:
    """Lightweight repulsion pass so nearby player tags never overlap on the half-court."""
    pts = [list(p) for p in positions]
    for _ in range(12):
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dy = pts[j][0] - pts[i][0]
                dx = pts[j][1] - pts[i][1]
                # Minimum box separation in court feet (width ~8.2 ft, height ~5.0 ft)
                if abs(dy) < 8.4 and abs(dx) < 5.0:
                    push_y = (8.4 - abs(dy)) * 0.35 * (1.0 if dy >= 0 else -1.0)
                    push_x = (5.0 - abs(dx)) * 0.35 * (1.0 if dx >= 0 else -1.0)
                    if abs(dy) / 8.4 > abs(dx) / 5.0:
                        pts[i][0] -= push_y
                        pts[j][0] += push_y
                    else:
                        pts[i][1] -= push_x
                        pts[j][1] += push_x
        for p in pts:
            p[0] = float(np.clip(p[0], -COURT_HALF_Y + 3.6, COURT_HALF_Y - 3.6))
            p[1] = float(np.clip(p[1], -COURT_HALF_X + 2.0, -3.5))
    return [(p[0], p[1]) for p in pts]


def _overlay_open_pass_lanes(
    ax: plt.Axes,
    frame_state: dict,
    ev: dict,
    ball_xyz_override: Optional[np.ndarray] = None,
) -> None:
    """Draw pass lanes and completion probabilities from the ball handler to every frontcourt teammate."""
    off_xy = frame_state["off_xy"]
    bh_idx = int(ev.get("bh_idx", -1))
    b_xyz = ball_xyz_override if ball_xyz_override is not None else frame_state["ball_xyz"]
    if bh_idx < 0 or bh_idx >= len(off_xy) or not np.all(np.isfinite(b_xyz[:2])):
        return
    bz = float(b_xyz[2]) if len(b_xyz) > 2 and np.isfinite(b_xyz[2]) else 4.0
    if float(np.hypot(off_xy[bh_idx, 0] - b_xyz[0], off_xy[bh_idx, 1] - b_xyz[1])) > 4.0 or bz > 10.5:
        return

    bx0, by0 = float(off_xy[bh_idx, 0]), float(off_xy[bh_idx, 1])
    if bx0 > 0.5:
        return
    xpts_arr = ev["xpts_pass"]
    pp_arr = ev["pass_prob"]
    pills: List[list] = []
    for k in range(len(off_xy)):
        if k == bh_idx:
            continue
        ox, oy = float(off_xy[k, 0]), float(off_xy[k, 1])
        xv, pp = float(xpts_arr[k]), float(pp_arr[k])
        if ox > 0.5:
            continue
        is_hot = (xv >= 1.05) and (pp >= 0.72)
        is_risky = pp < 0.72
        line_col = "#d97706" if is_hot else ("#dc2626" if is_risky else "#3b82f6")
        ls = "--" if not is_risky else ":"
        lw = 1.95 if is_hot else (1.40 if is_risky else 1.15)
        alpha = 0.80 if is_hot else (0.62 if is_risky else 0.44)
        ax.plot([by0, oy], [bx0, ox], color=line_col, ls=ls, lw=lw, alpha=alpha, zorder=9)
        my = by0 + 0.55 * (oy - by0)
        mx = bx0 + 0.55 * (ox - bx0)
        edge_c = "#d97706" if is_hot else ("#ef4444" if is_risky else "#94a3b8")
        txt_c = "#9a3412" if is_hot else ("#b91c1c" if is_risky else "#334155")
        pills.append([my, mx, f"{pp * 100:.0f}%", edge_c, txt_c])

    # Lightweight repulsion so none of the 4 pass-probability pills collide
    for _ in range(8):
        for i in range(len(pills)):
            for j in range(i + 1, len(pills)):
                dy = pills[j][0] - pills[i][0]
                dx = pills[j][1] - pills[i][1]
                if abs(dy) < 4.4 and abs(dx) < 2.6:
                    push = (2.6 - abs(dx)) * 0.42 * (1.0 if dx >= 0 else -1.0)
                    pills[i][1] -= push
                    pills[j][1] += push
    for my, mx, lbl, edge_c, txt_c in pills:
        ax.text(
            my, mx, lbl,
            color=txt_c, fontsize=7.2, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14,rounding_size=0.3", facecolor="#ffffff", alpha=0.92, edgecolor=edge_c, lw=0.85),
            zorder=10,
        )


def _overlay_players(
    ax: plt.Axes,
    frame_state: dict,
    player_names: Optional[Dict[int, str]] = None,
    player_xpts: Optional[np.ndarray] = None,
    label_offense: bool = True,
    id_to_color: Optional[Dict[int, str]] = None,
    ball_trail_xy: Optional[Sequence[tuple[float, float]]] = None,
    bh_idx: Optional[int] = None,
    badge_fontsize: float = 7.0,
    highlight_pid: Optional[int] = None,
    ball_xyz_override: Optional[np.ndarray] = None,
    player_shares: Optional[np.ndarray] = None,
) -> None:
    """Plot sleek BDB-style offensive tokens (scaled by shot share when supplied), dark defender X's, and 3D ball."""
    off_xy = frame_state["off_xy"]
    def_xy = frame_state["def_xy"]
    def_vxy = frame_state["def_vxy"]
    b_xyz = ball_xyz_override if ball_xyz_override is not None else frame_state["ball_xyz"]
    ball_xy = b_xyz[:2]
    ball_z = float(b_xyz[2]) if len(b_xyz) > 2 and np.isfinite(b_xyz[2]) else 4.0

    # Only draw ball-handler ring when ball is actually in hand (never snap mid-air during a pass!)
    bh_has_ball = False
    if bh_idx is not None and 0 <= bh_idx < len(off_xy) and np.all(np.isfinite(ball_xy)):
        d_bh = float(np.hypot(off_xy[bh_idx, 0] - ball_xy[0], off_xy[bh_idx, 1] - ball_xy[1]))
        bh_has_ball = (d_bh <= 4.0) and (ball_z <= 10.5)

    # Defenders: sleek dark charcoal X tokens + smooth tapered closing arrows
    for k in range(len(def_xy)):
        dx, dy = def_xy[k]
        vx, vy = def_vxy[k]
        if np.hypot(vx, vy) > 0.6:
            ax.annotate(
                "",
                xy=(dy + 0.38 * vy, dx + 0.38 * vx),
                xytext=(dy, dx),
                arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.55, mutation_scale=9.5, shrinkA=4, shrinkB=0),
                zorder=11,
            )
    ax.scatter(def_xy[:, 1] + 0.25, def_xy[:, 0] - 0.30, s=130, c="#0f172a", alpha=0.14, edgecolors="none", zorder=11.5)
    ax.scatter(def_xy[:, 1], def_xy[:, 0], s=128, c="#1e293b", edgecolors="#ffffff", linewidths=1.8, zorder=12)
    ax.scatter(def_xy[:, 1], def_xy[:, 0], s=38, c="#ffffff", marker="x", linewidths=1.55, zorder=13)

    # Offense: broadcast tokens scaled smoothly by live shot share (area linear in share -> radius ~ sqrt(share))
    tag_anchors, tag_meta = [], []
    for k, pid in enumerate(frame_state["off_ids"]):
        ox, oy = off_xy[k]
        col = id_to_color.get(int(pid), "#2563eb") if id_to_color else "#2563eb"
        if player_shares is not None and k < len(player_shares):
            wt = float(np.clip(player_shares[k], 0.0, 1.0))
            s_out = 105.0 + 360.0 * wt
            s_in = 65.0 + 275.0 * wt
            s_bh = s_out + 150.0
            s_hi = s_out + 330.0
            y_off = 2.1 + 1.15 * np.sqrt(wt)
        else:
            s_out, s_in, s_bh, s_hi, y_off = 185.0, 125.0, 320.0, 520.0, 2.25
        if highlight_pid is not None and int(pid) == int(highlight_pid):
            ax.scatter([oy], [ox], s=s_hi, facecolors="none", edgecolors="#0f172a", linewidths=2.4, ls="--", alpha=0.88, zorder=13.4)
        if bh_has_ball and bh_idx is not None and k == bh_idx:
            ax.scatter([oy], [ox], s=s_bh, facecolors="none", edgecolors="#ff6a00", linewidths=2.2, alpha=0.94, zorder=13.6)
        ax.scatter([oy + 0.25], [ox - 0.30], s=s_out, c="#0f172a", alpha=0.14, edgecolors="none", zorder=13.7)
        ax.scatter([oy], [ox], s=s_out, c="#ffffff", edgecolors="#0f172a", linewidths=0.8, zorder=14)
        ax.scatter([oy], [ox], s=s_in, c=[col], edgecolors="#ffffff", linewidths=1.35, zorder=15)
        if label_offense and ox <= 0.5:
            parts = []
            if player_names and int(pid) in player_names:
                parts.append(_badge_surname(player_names[int(pid)]))
            if player_xpts is not None:
                parts.append(f"{player_xpts[k]:.2f}")
            if parts:
                tag_anchors.append((float(oy), float(ox + y_off)))
                tag_meta.append((float(oy), float(ox), "\n".join(parts), col))

    if tag_anchors:
        placed = _spread_badge_positions(tag_anchors)
        for (py, px), (oy, ox, txt, col) in zip(placed, tag_meta):
            if np.hypot(py - oy, px - (ox + 2.25)) > 1.8:
                ax.plot([oy, py], [ox, px], color=col, lw=0.95, alpha=0.55, zorder=16)
            ax.text(
                py, px, txt,
                color="#0f172a", fontsize=badge_fontsize, fontweight="bold", ha="center", va="bottom",
                bbox=dict(
                    boxstyle="round,pad=0.25,rounding_size=0.35",
                    facecolor="#ffffff",
                    alpha=0.95,
                    edgecolor=col if id_to_color else "#cbd5e1",
                    lw=1.5,
                ),
                zorder=18,
            )

    # Fading orange flight trail (highlights smooth pass arcs)
    if ball_trail_xy and len(ball_trail_xy) >= 2:
        tr = np.asarray(ball_trail_xy, dtype=float)
        valid = np.all(np.isfinite(tr), axis=1) & (tr[:, 0] <= 1.0)
        if np.sum(valid) >= 2:
            tr_v = tr[valid]
            for j in range(len(tr_v) - 1):
                a_seg = 0.25 + 0.65 * (j + 1) / (len(tr_v) - 1)
                ax.plot(tr_v[j:j+2, 1], tr_v[j:j+2, 0], color="#ff6a00", lw=2.6, alpha=a_seg, solid_capstyle="round", zorder=19)

    if np.all(np.isfinite(ball_xy)) and ball_xy[0] <= 1.0:
        # Subtle 3D altitude cue: ball scales slightly larger when lobbed high in flight
        r_ball = 1.34 * (1.0 + 0.032 * float(np.clip(ball_z - 4.0, 0.0, 8.0)))
        _draw_basketball_marker(ax, float(ball_xy[1]), float(ball_xy[0]), radius=r_ball)


def _plot_surface_on_ax(
    ax: plt.Axes,
    gx: np.ndarray,
    gy: np.ndarray,
    z_grid: np.ndarray,
    vmin: float = 0.40,
    vmax: float = 1.50,
    contours: Optional[Sequence[float]] = (0.80, 1.08),
) -> matplotlib.image.AxesImage:
    # Draw architectural court underneath first, then translucent BLEP probability surface + subtle iso-contours
    draw_fiba_half_court(ax)
    x_mask = gx[0, :] <= 0.05
    z_sub = z_grid[:, x_mask].T  # shape (Nx, Ny) so rows=x, cols=y
    xs = gx[0, x_mask]
    ys = gy[:, 0]
    im = ax.imshow(
        z_sub,
        origin="lower",
        extent=[ys.min(), ys.max(), xs.min(), xs.max()],
        cmap=OPEN_SPACES_CMAP,
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
        zorder=2,
    )
    if contours:
        lvls = [lv for lv in contours if z_sub.min() < lv < z_sub.max()]
        if lvls:
            ax.contour(
                ys, xs, z_sub,
                levels=lvls,
                colors=["#ffffff"],
                linewidths=[0.9],
                alpha=0.58,
                zorder=4,
            )
    return im


def _add_bdb_masthead(fig: plt.Figure, headline: str, subtitle: str, footer: str = "") -> None:
    """Apply clean NFL Big Data Bowl editorial masthead (accent bar, left-aligned title + subtitle, subtle footer)."""
    fig_h = float(fig.get_figheight())
    sub_drop = 0.34 / fig_h  # exact physical 0.34 in gap below headline regardless of aspect ratio
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.985, 0.985], color="#e2e8f0", lw=1.2, transform=fig.transFigure))
    fig.add_artist(plt.Line2D([0.04, 0.145], [0.985, 0.985], color="#2563eb", lw=3.5, transform=fig.transFigure))
    fig.text(0.04, 0.966, headline, ha="left", va="top", color="#0f172a", fontsize=15.0, fontweight="bold")
    fig.text(0.04, 0.966 - sub_drop, subtitle, ha="left", va="top", color="#475569", fontsize=9.8)
    if footer:
        fig.text(0.04, 0.014, footer, ha="left", va="bottom", color="#64748b", fontsize=8.0)


def _style_bdb_chart_ax(ax: plt.Axes) -> None:
    """Minimalist editorial chart styling (horizontal dashed grid, bottom spine only, crisp tabular ticks)."""
    ax.set_facecolor("#ffffff")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.spines["bottom"].set_linewidth(1.1)
    ax.yaxis.grid(True, color="#e2e8f0", linestyle="--", linewidth=0.85, zorder=0)
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors="#475569", labelsize=8.4, length=0)
    ax.tick_params(axis="x", length=3.5, color="#cbd5e1")


def _decollide_y(ys: Sequence[float], min_gap: float, lo: float, hi: float) -> List[float]:
    """Spread right-edge direct line labels vertically so no two player names collide."""
    order = np.argsort(ys)
    vals = [float(np.clip(ys[i], lo, hi)) for i in order]
    for _ in range(18):
        for k in range(1, len(vals)):
            if vals[k] - vals[k - 1] < min_gap:
                shift = 0.5 * (min_gap - (vals[k] - vals[k - 1]))
                vals[k - 1] = max(lo, vals[k - 1] - shift)
                vals[k] = min(hi, vals[k] + shift)
        for k in range(len(vals) - 2, -1, -1):
            if vals[k + 1] - vals[k] < min_gap:
                vals[k] = max(lo, vals[k + 1] - min_gap)
    out = [0.0] * len(ys)
    for rank, orig_i in enumerate(order):
        out[orig_i] = vals[rank]
    return out


def plot_prior_and_team_surface_figure(
    model: OpenSpacesModel,
    game: GameBundle,
    frame: int,
    off_team_id: int,
    sniper_id: int,
    big_id: int,
    out_path: Path | str,
) -> Path:
    """Generate Bonus Figure: Same Defensive Frame -> Sniper vs Non-Shooter vs Live Reachable Team Surface."""
    fr = game.get_oriented_frame(frame, off_team_id)
    assert fr is not None, f"No live tracking frame at {frame}"

    surf_snipe = model.compute_court_surface(fr, sniper_id, grid_step=0.5, pass_adjusted=True)
    surf_big = model.compute_court_surface(fr, big_id, grid_step=0.5, pass_adjusted=True)
    surf_team = model.compute_combined_team_surface(fr, grid_step=0.5, pass_adjusted=True)
    ev = model.evaluate_frame_players(fr)

    pt = model.priors.table
    sn_name = str(pt.loc[sniper_id, "player_name"])
    bg_name = str(pt.loc[big_id, "player_name"])
    sn_p3, sn_rm = pt.loc[sniper_id, "eb_above_break_3"] * 100, pt.loc[sniper_id, "eb_rim"] * 100
    bg_p3, bg_rm = pt.loc[big_id, "eb_above_break_3"] * 100, pt.loc[big_id, "eb_rim"] * 100

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.9), facecolor="#ffffff")
    fig.subplots_adjust(left=0.04, right=0.91, top=0.80, bottom=0.08, wspace=0.09)

    titles = [
        f"Sniper Baseline: {sn_name}\n283g prior: {sn_p3:.1f}% 3PT · {sn_rm:.1f}% Rim",
        f"Non-Shooter Baseline: {bg_name}\n283g prior: {bg_p3:.1f}% 3PT · {bg_rm:.1f}% Rim",
        f"Live Reachable Team EP\nReachable floor value: {surf_team['total_space_ft2']:.0f} EP·ft²",
    ]
    grids = [surf_snipe["xpts"], surf_big["xpts"], surf_team["xpts_reachable"]]
    vlims = [(0.40, 1.60), (0.40, 1.60), (0.00, 1.60)]
    id_to_col = {int(pid): PLAYER_PALETTE[k % len(PLAYER_PALETTE)] for k, pid in enumerate(fr["off_ids"])}

    for ax, title, grid, (v0, v1), show_lbl in zip(axes, titles, grids, vlims, [False, False, True]):
        ax.set_facecolor("#ffffff")
        im = _plot_surface_on_ax(ax, surf_team["gx"], surf_team["gy"], grid, vmin=v0, vmax=v1)
        if show_lbl:
            _overlay_voronoi_boundaries(ax, surf_team["gx"], surf_team["gy"], surf_team["owner_idx"], surf_team["in_range_mask"])
        _overlay_players(
            ax, fr,
            player_names=game.player_names if show_lbl else None,
            player_xpts=ev["xpts_pass"] if show_lbl else None,
            label_offense=show_lbl,
            id_to_color=id_to_col if show_lbl else None,
            bh_idx=int(ev["bh_idx"]) if show_lbl else None,
        )
        ax.set_title(title, color="#0f172a", fontsize=10.0, fontweight="bold", pad=10, loc="left")

    cbar_ax = fig.add_axes([0.925, 0.14, 0.013, 0.62])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label("Expected Points (EP)", color="#334155", fontsize=9.2, fontweight="bold")
    cb.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#475569", labelsize=8.4)
    cb.outline.set_edgecolor("#e2e8f0")

    _add_bdb_masthead(
        fig,
        headline="Same Defensive Shell, Completely Different Shot Quality",
        subtitle=f"{game.home_team_name} vs. {game.away_team_name} (Q{fr['period']}, {fr['game_clock']:.1f}s) — Player-specific 8-zone baselines eliminate fake open pockets for non-shooters",
        footer="Data: SkillCorner Liga ACB 2025–26 (25 fps 3D tracking + 293 season games)  ·  Model: Expected Points (EP) for Basketball",
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out



def plot_play_timeline_figure(
    model: OpenSpacesModel,
    game: GameBundle,
    start_frame: int,
    end_frame: int,
    off_team_id: int,
    title: str,
    out_path: Path | str,
    event_markers: Optional[List[tuple[float, str]]] = None,
    snap_specs: Optional[List[tuple[int, str]]] = None,
) -> tuple[Path, pd.DataFrame]:
    """Generate Modern Big Data Bowl Figure 1: 4 Contoured BLEP Court Snapshots + Option-Weighted Team EP + Individual Curves."""
    tl = model.evaluate_play_timeline(
        game, start_frame, end_frame, off_team_id,
        step_frames=2, include_voronoi_integral=True, voronoi_grid_step=1.0,
    )
    assert not tl.empty, "Empty play timeline"

    lineup_ids = [int(tl[f"p{k}_id"].iloc[0]) for k in range(5)]
    id_to_col = {pid: PLAYER_PALETTE[k] for k, pid in enumerate(lineup_ids)}

    if snap_specs:
        snap_indices = [int(np.argmin(np.abs(tl["frame"].values - sf))) for sf, _ in snap_specs]
        snap_labels = [lbl for _, lbl in snap_specs]
    else:
        idx_0 = min(len(tl) - 1, max(0, int(0.08 * len(tl))))
        idx_1 = min(len(tl) - 1, max(idx_0 + 1, int(0.38 * len(tl))))
        idx_2 = int(tl["court_mean_blep"].idxmax())
        idx_3 = len(tl) - 1
        snap_indices = sorted(set([idx_0, idx_1, idx_2, idx_3]))
        while len(snap_indices) < 4:
            snap_indices.append(len(tl) - 1)
        snap_indices = snap_indices[:4]
        snap_labels = ["1. Setup", "2. Action Trigger", "3. Peak Advantage", "4. Finish"]

    n_snaps = len(snap_indices)
    fig = plt.figure(figsize=(16.8, 10.2), facecolor="#ffffff")
    gs_top = fig.add_gridspec(1, n_snaps, wspace=0.085, left=0.04, right=0.928, top=0.845, bottom=0.515)
    gs_bot = fig.add_gridspec(1, 2, wspace=0.145, left=0.048, right=0.905, top=0.405, bottom=0.088)

    # Top row: Modern architectural half-court snapshots with numbered circular badges
    im = None
    for col, (s_idx, s_lbl) in enumerate(zip(snap_indices, snap_labels)):
        row = tl.iloc[s_idx]
        fr = game.get_oriented_frame(int(row["frame"]), off_team_id)
        ax = fig.add_subplot(gs_top[0, col])
        ax.set_facecolor("#ffffff")
        surf = model.compute_combined_team_surface(fr, grid_step=0.5, pass_adjusted=True)
        ev = model.evaluate_frame_players(fr)
        im = _plot_surface_on_ax(ax, surf["gx"], surf["gy"], surf["xpts_reachable"], vmin=0.00, vmax=1.60)
        _overlay_voronoi_boundaries(ax, surf["gx"], surf["gy"], surf["owner_idx"], surf["in_range_mask"])
        _overlay_players(
            ax, fr, player_names=game.player_names, player_xpts=ev["xpts_pass"],
            label_offense=True, id_to_color=id_to_col, bh_idx=int(ev["bh_idx"]),
        )
        # Clean numbered header with dark badge + light metadata subtitle
        clean_lbl = s_lbl.split(". ", 1)[1] if ". " in s_lbl else s_lbl
        ax.text(
            0.0, 1.078, f" {col + 1} ", transform=ax.transAxes, ha="left", va="bottom",
            color="#ffffff", fontsize=8.4, fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.20", facecolor="#0f172a", edgecolor="none"),
        )
        ax.text(
            0.105, 1.080, f"{clean_lbl}", transform=ax.transAxes, ha="left", va="bottom",
            color="#0f172a", fontsize=9.6, fontweight="bold",
        )
        ax.text(
            0.105, 1.022, f"t = {row['time_s']:.2f}s  ·  Team EP {row['team_floor_soft']:.2f}",
            transform=ax.transAxes, ha="left", va="bottom", color="#64748b", fontsize=8.1,
        )

    if im is not None:
        cbar_ax = fig.add_axes([0.940, 0.525, 0.011, 0.315])
        cb = fig.colorbar(im, cax=cbar_ax)
        cb.set_label("Live EP (xPts)", color="#334155", fontsize=8.6, fontweight="bold")
        cb.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#475569", labelsize=8.0)
        cb.outline.set_edgecolor("#e2e8f0")

    # Sleek unified horizontal player & marker legend strip between top row and bottom timelines (perfect circular dots!)
    strip_y = 0.468
    fig_w, fig_h = fig.get_size_inches()
    dot_w = 0.0082
    dot_h = dot_w * (fig_w / fig_h)
    fig.add_artist(plt.Line2D([0.04, 0.96], [strip_y + 0.022, strip_y + 0.022], color="#e2e8f0", lw=1.0, transform=fig.transFigure))
    fig.add_artist(plt.Line2D([0.04, 0.96], [strip_y - 0.022, strip_y - 0.022], color="#e2e8f0", lw=1.0, transform=fig.transFigure))
    fig.text(0.04, strip_y, "OFFENSE", ha="left", va="center", color="#64748b", fontsize=7.8, fontweight="bold")
    x_cur = 0.105
    for k in range(5):
        nm = _short_name(str(tl[f"p{k}_name"].iloc[0]))
        pk_wt = tl[f"p{k}_opt_weight"].max() * 100.0
        pk_x = tl[f"p{k}_xpts"].max()
        fig.patches.append(mpatches.Ellipse((x_cur, strip_y), width=dot_w, height=dot_h, facecolor=PLAYER_PALETTE[k], edgecolor="#ffffff", lw=0.9, transform=fig.transFigure))
        fig.text(
            x_cur + 0.009, strip_y,
            f"{nm}  ({pk_wt:.0f}% max wt · {pk_x:.2f} peak)",
            ha="left", va="center", color="#0f172a", fontsize=8.2, fontweight="medium",
        )
        x_cur += 0.172

    t = tl["time_s"].values
    t_end = float(t[-1]) if len(t) else 1.0

    # Bottom-left: Option-Weighted Team EP Over the Play (clean stacked editorial area + numbered event pins)
    ax_st = fig.add_subplot(gs_bot[0, 0])
    _style_bdb_chart_ax(ax_st)
    share_arrays = [tl[f"p{k}_opt_share"].values for k in range(5)]
    ax_st.stackplot(t, share_arrays, colors=PLAYER_PALETTE, alpha=0.80, edgecolor="#ffffff", lw=0.95, zorder=2)
    ax_st.plot(t, tl["team_floor_soft"].values, color="#0f172a", lw=2.6, zorder=4)
    ymax_st = max(1.74, float(tl["team_floor_soft"].max()) * 1.24)
    ax_st.set_xlim(0, t_end + 0.08)
    ax_st.set_ylim(0, ymax_st)

    # Peak Team EP callout dot (cleanly positioned in open space above the peak!)
    pk_st_i = int(tl["team_floor_soft"].idxmax())
    pk_st_t, pk_st_v = float(tl.loc[pk_st_i, "time_s"]), float(tl.loc[pk_st_i, "team_floor_soft"])
    ax_st.scatter([pk_st_t], [pk_st_v], s=48, c="#0f172a", edgecolors="#ffffff", linewidths=1.6, zorder=6)
    ax_st.annotate(
        f"Peak {pk_st_v:.2f} EP",
        xy=(pk_st_t, pk_st_v),
        xytext=(pk_st_t, pk_st_v + 0.16),
        color="#0f172a", fontsize=8.4, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="-", color="#475569", lw=1.0, shrinkA=2, shrinkB=4),
        zorder=7,
    )

    # Numbered snapshot markers synced directly to panels 1-4 above
    for col, s_idx in enumerate(snap_indices):
        st_t = float(tl.iloc[s_idx]["time_s"])
        ax_st.axvline(st_t, color="#94a3b8", ls=":", lw=1.05, alpha=0.85, zorder=3)
        ax_st.text(
            st_t, ymax_st * 0.985, f"{col + 1}", ha="center", va="top",
            color="#ffffff", fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.20", facecolor="#0f172a", edgecolor="#ffffff", lw=0.9),
            zorder=8,
        )
    if event_markers:
        for i_m, (et, elbl) in enumerate(event_markers):
            ax_st.axvline(et, color="#ea580c", ls="--", lw=1.0, alpha=0.65, zorder=3)
            short_ev = (elbl.split(". ", 1)[1] if ". " in elbl else elbl).replace("→", "-")
            y_lbl = ymax_st * (0.86 if i_m % 2 == 0 else 0.76)
            near_r = et > 0.72 * t_end
            ax_st.text(
                et - 0.08 if near_r else et + 0.08, y_lbl, short_ev,
                color="#9a3412", fontsize=7.6, fontweight="bold",
                va="center", ha="right" if near_r else "left",
                bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.3", facecolor="#fff7ed", alpha=0.95, edgecolor="#fdba74", lw=0.8),
                zorder=7,
            )
    ax_st.set_title("Team EP Over the Play (Learned Shot-Target Expectation)", color="#0f172a", fontsize=11.0, fontweight="bold", loc="left", pad=12)
    ax_st.text(0.0, 1.012, "Total live team expected points (black curve) split into each player's probability-weighted share", transform=ax_st.transAxes, color="#64748b", fontsize=8.2, ha="left")
    ax_st.set_xlabel("Elapsed Play Time (seconds)", color="#334155", fontsize=9.0, fontweight="bold", labelpad=6)
    ax_st.set_ylabel("Expected Points (EP)", color="#334155", fontsize=9.0, fontweight="bold")

    # Bottom-right: Individual Player Live EP_i(t) with direct end-of-line labels!
    ax_ind = fig.add_subplot(gs_bot[0, 1])
    _style_bdb_chart_ax(ax_ind)
    end_ys, end_meta = [], []
    for k in range(5):
        nm = _badge_surname(str(tl[f"p{k}_name"].iloc[0]))
        vals = tl[f"p{k}_xpts"].values
        ax_ind.plot(t, vals, lw=2.45, color=PLAYER_PALETTE[k], alpha=0.92, zorder=4)
        ax_ind.scatter([t[-1]], [vals[-1]], s=28, c=PLAYER_PALETTE[k], edgecolors="#ffffff", linewidths=1.0, zorder=5)
        end_ys.append(float(vals[-1]))
        end_meta.append((nm, float(vals[-1]), PLAYER_PALETTE[k]))

    ax_ind.plot(t, tl["team_floor_max"].values, color="#0f172a", lw=1.4, ls=":", alpha=0.72, zorder=3)
    ymax_ind = max(1.74, float(tl[[f"p{k}_xpts" for k in range(5)]].max().max()) * 1.12)
    ax_ind.set_xlim(0, t_end + 0.08)
    ax_ind.set_ylim(0, ymax_ind)

    # Numbered snapshot markers synced directly to panels 1-4 above
    for col, s_idx in enumerate(snap_indices):
        st_t = float(tl.iloc[s_idx]["time_s"])
        ax_ind.axvline(st_t, color="#94a3b8", ls=":", lw=1.05, alpha=0.85, zorder=2)
        ax_ind.text(
            st_t, ymax_ind * 0.985, f"{col + 1}", ha="center", va="top",
            color="#ffffff", fontsize=7.6, fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.20", facecolor="#0f172a", edgecolor="#ffffff", lw=0.9),
            zorder=8,
        )
    if event_markers:
        for et, _ in event_markers:
            ax_ind.axvline(et, color="#ea580c", ls="--", lw=1.0, alpha=0.55, zorder=2)

    # Peak individual threat callout (Tavares 1.62)
    pk_i = int(tl["team_floor_max"].idxmax())
    pk_it, pk_iv = float(tl.loc[pk_i, "time_s"]), float(tl.loc[pk_i, "team_floor_max"])
    ax_ind.scatter([pk_it], [pk_iv], s=44, c="#ca8a04", edgecolors="#ffffff", linewidths=1.5, zorder=6)
    ax_ind.annotate(
        f"Best Option Peak: {pk_iv:.2f}",
        xy=(pk_it, pk_iv),
        xytext=(pk_it - 1.35, pk_iv + 0.03),
        color="#0f172a", fontsize=8.2, fontweight="bold", ha="right",
        arrowprops=dict(arrowstyle="-", color="#64748b", lw=1.0, shrinkA=2, shrinkB=4),
        zorder=7,
    )

    # Direct right-edge end-of-line player annotations (de-collided cleanly outside plot edge!)
    placed_ys = _decollide_y(end_ys, min_gap=0.125, lo=0.12, hi=ymax_ind - 0.14)
    for py, (nm, v_end, col) in zip(placed_ys, end_meta):
        ax_ind.text(
            t_end + 0.14, py, f"{nm}  {v_end:.2f}",
            color=col, fontsize=8.4, fontweight="bold", ha="left", va="center", clip_on=False,
        )
    ax_ind.set_title("Individual Player Live EP Over the Play", color="#0f172a", fontsize=11.0, fontweight="bold", loc="left", pad=12)
    ax_ind.text(0.0, 1.012, "Pass-adjusted live shot quality for each player (dotted black = best available option)", transform=ax_ind.transAxes, color="#64748b", fontsize=8.2, ha="left")
    ax_ind.set_xlabel("Elapsed Play Time (seconds)", color="#334155", fontsize=9.0, fontweight="bold", labelpad=6)
    ax_ind.set_ylabel("Player EP (xPts)", color="#334155", fontsize=9.0, fontweight="bold")

    _add_bdb_masthead(
        fig,
        headline="Visualizing Expected Points (EP): Real Madrid 5-Player Live Possession Walkthrough",
        subtitle="Q1 vs. Lenovo Tenerife — Colored O = Offense (orange ring = ball handler) · Dark × + arrow = Defense & closeout · Orange ball = Live 3D basketball · Light court = Defended / unreachable",
        footer="Data: SkillCorner Liga ACB 2025–26 (25 fps 3D tracking + 293 season games)  ·  Model: Expected Points (EP) for Basketball  ·  Interactive 3-play replay in outputs/interactive_campazzo_tavares_pnr.html",
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out, tl


def animate_play_mp4(
    model: OpenSpacesModel,
    game: GameBundle,
    start_frame: int,
    end_frame: int,
    off_team_id: int,
    out_mp4: Path | str,
    title: str,
    step_frames: int = 2,
    grid_step: float = 1.0,
    out_gif: Optional[Path | str] = None,
    phase_notes: Optional[List[tuple[float, str]]] = None,
    pause_moments: Optional[List[dict]] = None,
    pause_seconds: float = 1.9,
    save_pause_previews: Optional[Path | str] = None,
    mp4_pauses: bool = False,
    shot_frame: Optional[int] = None,
    shot_end_frame: Optional[int] = None,
    shot_result: str = "",
    shot_made: Optional[bool] = None,
) -> Path:
    """Render modern Big Data Bowl MP4 (smooth by default) and compact variable-duration GIF (pausing at key moments).

    When `shot_frame` is supplied and `end_frame > shot_frame`, live BLEP surfaces and curves are
    computed through shot release (`f <= shot_frame`) while post-release frames (`f > shot_frame`)
    continue animating all 10 players and the 3D basketball into the hoop with the shot outcome badge.

    Each item in `pause_moments` is a dict:
      {"frame": int, "badge": "1", "heading": "Okeke Off-Ball Screen", "caption": "...", "highlight_pid": Optional[int]}
    """
    from PIL import Image

    live_end = min(end_frame, shot_frame) if shot_frame is not None else end_frame
    tl = model.evaluate_play_timeline(
        game, start_frame, live_end, off_team_id,
        step_frames=step_frames, include_voronoi_integral=False,
    )
    assert not tl.empty, "Empty play timeline for animation"

    lineup_ids = [int(tl[f"p{k}_id"].iloc[0]) for k in range(5)]
    id_to_col = {pid: PLAYER_PALETTE[k] for k, pid in enumerate(lineup_ids)}
    t0_frame = int(tl["frame"].iloc[0])

    # Precompute surfaces + frames through shot release, then append smooth post-shot flight frames
    frames_data = []
    for _, row in tl.iterrows():
        fr = game.get_oriented_frame(int(row["frame"]), off_team_id)
        if fr is None:
            continue
        surf = model.compute_combined_team_surface(fr, grid_step=grid_step, pass_adjusted=True)
        ev = model.evaluate_frame_players(fr)
        frames_data.append((row, fr, surf, ev, 0, float(row["time_s"])))

    last_live_row, _, last_live_surf, last_live_ev, _, shot_t_val = frames_data[-1]
    last_live_f = int(last_live_row["frame"])
    has_shot_flight = (shot_frame is not None and end_frame > last_live_f)
    if has_shot_flight:
        f_cur = last_live_f + step_frames
        while f_cur <= end_frame:
            fr_f = game.get_oriented_frame(f_cur, off_team_id)
            if fr_f is not None:
                sh_st = 2 if (shot_end_frame is not None and f_cur >= shot_end_frame) else 1
                frames_data.append((last_live_row, fr_f, last_live_surf, last_live_ev, sh_st, (f_cur - t0_frame) / FPS))
            f_cur += step_frames
        if int(frames_data[-1][1]["frame"]) < end_frame:
            fr_last = game.get_oriented_frame(end_frame, off_team_id)
            if fr_last is not None:
                sh_st = 2 if (shot_end_frame is None or end_frame >= shot_end_frame) else 1
                frames_data.append((last_live_row, fr_last, last_live_surf, last_live_ev, sh_st, (end_frame - t0_frame) / FPS))

    smooth_ball_xyz = _smooth_ball_display_xyz([fr["ball_xyz"] for _, fr, _, _, _, _ in frames_data])

    # Map pause_moments onto nearest sampled live frame indices
    pause_by_idx: Dict[int, dict] = {}
    if pause_moments:
        sampled_frames = np.array([int(fr["frame"]) for _, fr, _, _, _, _ in frames_data], dtype=int)
        for pm in pause_moments:
            nearest_i = int(np.argmin(np.abs(sampled_frames - int(pm["frame"]))))
            pause_by_idx[nearest_i] = pm

    fig = plt.figure(figsize=(15.0, 8.6), facecolor="#ffffff")
    gs_left = fig.add_gridspec(1, 1, left=0.030, right=0.484, top=0.798, bottom=0.176)
    gs_right = fig.add_gridspec(2, 1, height_ratios=[1.42, 1.08], hspace=0.38, left=0.552, right=0.962, top=0.780, bottom=0.158)
    ax_c = fig.add_subplot(gs_left[0, 0])
    ax_s = fig.add_subplot(gs_right[0, 0])
    ax_card = fig.add_subplot(gs_right[1, 0])

    # Static unified horizontal OFFENSE legend strip (large, crisp, never overlaps data!)
    strip_y = 0.862
    fig_w, fig_h = fig.get_size_inches()
    dot_w = 0.0092
    dot_h = dot_w * (fig_w / fig_h)
    fig.add_artist(plt.Line2D([0.030, 0.966], [strip_y + 0.022, strip_y + 0.022], color="#e2e8f0", lw=1.0, transform=fig.transFigure))
    fig.add_artist(plt.Line2D([0.030, 0.966], [strip_y - 0.022, strip_y - 0.022], color="#e2e8f0", lw=1.0, transform=fig.transFigure))
    fig.text(0.030, strip_y, "OFFENSE", ha="left", va="center", color="#64748b", fontsize=9.2, fontweight="bold")
    x_cur = 0.110
    for k in range(5):
        nm = _short_name(str(tl[f"p{k}_name"].iloc[0]))
        fig.patches.append(mpatches.Ellipse((x_cur, strip_y), width=dot_w, height=dot_h, facecolor=PLAYER_PALETTE[k], edgecolor="#ffffff", lw=1.0, transform=fig.transFigure))
        fig.text(x_cur + 0.011, strip_y, nm, ha="left", va="center", color="#0f172a", fontsize=10.2, fontweight="bold")
        x_cur += 0.169

    _add_bdb_masthead(
        fig,
        headline=title,
        subtitle="Colored O: Offense (size = next-shot prob.; orange ring = ball)  ·  Dark ×: Defense  ·  Dashed: Pass completion %",
        footer="Data: SkillCorner Liga ACB 2025-26 (25 fps 3D tracking + 293 season games)  ·  Model: Expected Points (EP) for Basketball",
    )

    # Sleek horizontal colorbar directly beneath the court (zero collision with right-hand charts!)
    cbar_ax = fig.add_axes([0.112, 0.135, 0.292, 0.014])
    norm = mcolors.Normalize(vmin=0.0, vmax=1.60)
    sm = plt.cm.ScalarMappable(cmap=OPEN_SPACES_CMAP, norm=norm)
    cb = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cb.set_ticks([0.0, 0.4, 0.8, 1.2, 1.6])
    cb.set_ticklabels(["0.0", "0.4", "0.8", "1.2", "1.6+ EP"])
    cb.ax.xaxis.set_tick_params(color="#94a3b8", labelcolor="#475569", labelsize=8.6, pad=2)
    cb.outline.set_edgecolor("#e2e8f0")

    # Bottom dynamic callout banner (cleanly below both the horizontal colorbar and right panel!)
    banner_txt = fig.text(
        0.50, 0.066, "", ha="center", va="center",
        color="#0f172a", fontsize=11.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.46,rounding_size=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.2),
    )

    t_all = tl["time_s"].values
    t_end = float(frames_data[-1][5]) if frames_data else (float(t_all[-1]) if len(t_all) else 1.0)
    ymax_st = max(1.68, float(tl["team_floor_soft"].max()) * 1.24)
    bar_max_xpts = max(1.65, float(tl[[f"p{k}_xpts" for k in range(5)]].max().max()) * 1.08)

    def _active_note(cur_t: float) -> str:
        if not phase_notes:
            return ""
        msg = phase_notes[0][1]
        for pt_t, txt in phase_notes:
            if cur_t >= pt_t - 1e-6:
                msg = txt
        return msg

    def _draw_frame(idx: int, show_pause_callout: bool = True) -> None:
        row, fr, surf, ev, sh_state, cur_t = frames_data[idx]
        in_flight = sh_state > 0
        t_pts = shot_t_val if in_flight else cur_t
        pm = pause_by_idx.get(idx) if show_pause_callout else None
        trail = [tuple(smooth_ball_xyz[j][:2]) for j in range(max(0, idx - (7 if in_flight else 5)), idx + 1)]
        bh_idx_now = -1 if in_flight else int(ev["bh_idx"])
        bh_pid_now = None
        if (not in_flight) and 0 <= bh_idx_now < len(fr["off_ids"]) and np.all(np.isfinite(smooth_ball_xyz[idx][:2])):
            d_bh = float(np.hypot(fr["off_xy"][bh_idx_now, 0] - smooth_ball_xyz[idx][0], fr["off_xy"][bh_idx_now, 1] - smooth_ball_xyz[idx][1]))
            bz_now = float(smooth_ball_xyz[idx][2]) if np.isfinite(smooth_ball_xyz[idx][2]) else 4.0
            if d_bh <= 4.0 and bz_now <= 10.5:
                bh_pid_now = int(fr["off_ids"][bh_idx_now])

        # Left panel: Clean architectural half-court + translucent EP + subtle Voronoi & open pass lanes + BIG tags
        ax_c.clear()
        ax_c.set_facecolor("#ffffff")
        _plot_surface_on_ax(ax_c, surf["gx"], surf["gy"], surf["xpts_reachable"], vmin=0.00, vmax=1.60)
        if not in_flight:
            _overlay_voronoi_boundaries(ax_c, surf["gx"], surf["gy"], surf["owner_idx"], surf["in_range_mask"])
            _overlay_open_pass_lanes(ax_c, fr, ev, ball_xyz_override=smooth_ball_xyz[idx])
        pid_to_share = {int(row[f"p{k}_id"]): float(row[f"p{k}_opt_weight"]) for k in range(5)}
        off_shares_now = np.array([pid_to_share.get(int(pid), 0.2) for pid in fr["off_ids"]], dtype=float)
        _overlay_players(
            ax_c, fr, player_names=game.player_names, player_xpts=None if in_flight else ev["xpts_pass"],
            label_offense=True, id_to_color=id_to_col, ball_trail_xy=trail,
            bh_idx=bh_idx_now, badge_fontsize=10.4,
            highlight_pid=pm.get("highlight_pid") if pm else None,
            ball_xyz_override=smooth_ball_xyz[idx],
            player_shares=off_shares_now,
        )
        if sh_state == 2 and shot_result:
            is_mk = bool(shot_made)
            res_col = "#059669" if is_mk else "#dc2626"
            ax_c.scatter([HOOP_XY[1]], [HOOP_XY[0]], s=340, facecolors=res_col, alpha=0.22, edgecolors=res_col, linewidths=2.2, zorder=7)
            ax_c.text(
                0.0, -3.0, shot_result,
                ha="center", va="center", color="#ffffff", fontsize=11.4, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.30", facecolor=res_col, edgecolor="#ffffff", lw=1.8),
                zorder=25,
            )

        sc_disp = float(fr.get("shot_clock", row["shot_clock"])) if np.isfinite(float(fr.get("shot_clock", np.nan))) else float(row["shot_clock"])
        if pm:
            status_tag = f"PAUSED [{pm['badge']}]  ·  "
        elif sh_state == 2 and shot_result:
            status_tag = f"{shot_result}  ·  "
        elif sh_state == 1:
            status_tag = "SHOT IN FLIGHT  ·  "
        else:
            status_tag = "LIVE  ·  "
        ax_c.set_title(
            f"{status_tag}t = {cur_t:.2f}s (SC {sc_disp:.1f}s)   |   Team EP: {row['team_floor_soft']:.2f}",
            color="#059669" if (sh_state == 2 and shot_made) else ("#1d4ed8" if pm else "#0f172a"),
            fontsize=11.6, fontweight="bold", loc="left", pad=8,
        )

        # Update bottom narrative banner (high-contrast navy pill during key pauses or shot finish!)
        if pm:
            banner_txt.set_text(f"KEY MOMENT {pm['badge']}  |  {pm['heading']}:  {pm['caption']}")
            banner_txt.set_color("#ffffff")
            banner_txt.set_bbox(dict(boxstyle="round,pad=0.50,rounding_size=0.35", facecolor="#0f172a", edgecolor="#2563eb", lw=2.0))
        elif sh_state == 2 and shot_result:
            banner_txt.set_text(f"{'MADE' if shot_made else 'MISSED'} ({shot_result})  |  Shot-release Team EP = {row['team_floor_soft']:.2f}")
            banner_txt.set_color("#ffffff")
            banner_txt.set_bbox(dict(boxstyle="round,pad=0.50,rounding_size=0.35", facecolor="#0f172a", edgecolor="#059669" if shot_made else "#dc2626", lw=2.0))
        else:
            note = _active_note(cur_t)
            banner_txt.set_text(note if note else f"Team EP: {row['team_floor_soft']:.2f}")
            banner_txt.set_color("#1e293b")
            banner_txt.set_bbox(dict(boxstyle="round,pad=0.45,rounding_size=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.2))

        sub = tl[tl["time_s"] <= t_pts + 1e-6]

        # Top-right: Tall, full-width Team EP Over the Play (Learned Shot-Target Expectation)
        ax_s.clear()
        _style_bdb_chart_ax(ax_s)
        shares_sub = [sub[f"p{k}_opt_share"].values for k in range(5)]
        ax_s.stackplot(sub["time_s"], shares_sub, colors=PLAYER_PALETTE, alpha=0.82, edgecolor="#ffffff", lw=1.0, zorder=2)
        ax_s.plot(sub["time_s"], sub["team_floor_soft"], color="#0f172a", lw=2.9, zorder=4)
        ax_s.scatter([t_pts], [row["team_floor_soft"]], s=62, c="#0f172a", edgecolors="#ffffff", linewidths=2.0, zorder=6)
        if has_shot_flight and shot_t_val < t_end - 0.05:
            ax_s.axvspan(shot_t_val, t_end + 0.25, color="#94a3b8", alpha=0.12, zorder=1)
            ax_s.axvline(shot_t_val, color="#ea580c", ls="--", lw=1.5, zorder=5)
            ax_s.text(
                shot_t_val, ymax_st * 0.97, "SHOT", ha="center", va="top",
                color="#ffffff", fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#ea580c", edgecolor="none"),
                zorder=9,
            )
        if show_pause_callout:
            for pi, pinfo in pause_by_idx.items():
                pt_t = float(frames_data[pi][5])
                is_now = (pi == idx)
                ax_s.axvline(pt_t, color="#2563eb" if is_now else "#cbd5e1", ls=":" if not is_now else "--", lw=1.7 if is_now else 1.0, zorder=3)
                ax_s.text(
                    pt_t, ymax_st * 0.96, str(pinfo["badge"]), ha="center", va="top",
                    color="#ffffff", fontsize=9.0, fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.22", facecolor="#2563eb" if is_now else "#64748b", edgecolor="#ffffff", lw=1.0),
                    zorder=8,
                )
        ax_s.set_xlim(0, t_end + 0.25)
        ax_s.set_ylim(0, ymax_st)
        if in_flight:
            ax_s.set_title(f"Team EP Frozen at Shot Release: {row['team_floor_soft']:.2f} xPts (t = {t_pts:.2f}s)", color="#0f172a", fontsize=11.6, fontweight="bold", loc="left", pad=15)
        else:
            ax_s.set_title(f"Team EP Over the Play: {row['team_floor_soft']:.2f} xPts (at t = {cur_t:.2f}s)", color="#0f172a", fontsize=11.8, fontweight="bold", loc="left", pad=15)
        ax_s.text(0.0, 1.018, "At each moment t: Team EP = Sum of (Individual EP × Next-Shot Probability at t)", transform=ax_s.transAxes, color="#475569", fontsize=8.6, fontweight="semibold", ha="left", va="bottom")
        ax_s.set_xlabel("Elapsed Play Time (seconds)", color="#334155", fontsize=9.8, fontweight="bold", labelpad=5)
        ax_s.set_ylabel("Team EP (Expected Points)", color="#334155", fontsize=9.8, fontweight="bold")
        ax_s.tick_params(labelsize=9.4)

        # Bottom-right: Sleek Live 5-Player EP Scorecard showing exact EP x Shot Prob. = Contribution
        ax_card.clear()
        ax_card.set_facecolor("#ffffff")
        ax_card.set_xlim(0.0, 1.0)
        ax_card.set_ylim(-1.18, 5.55)
        ax_card.axis("off")

        # Column headers + subtle divider
        ax_card.text(0.00, 5.26, "PLAYER", color="#64748b", fontsize=8.2, fontweight="bold", ha="left", va="center")
        ax_card.text(0.30, 5.26, "LIVE EP", color="#64748b", fontsize=8.2, fontweight="bold", ha="left", va="center")
        ax_card.text(0.67, 5.26, "EP", color="#64748b", fontsize=8.2, fontweight="bold", ha="right", va="center")
        ax_card.text(0.82, 5.26, "× P(NEXT)", color="#64748b", fontsize=8.2, fontweight="bold", ha="right", va="center")
        ax_card.text(0.99, 5.26, "= CONTRIB", color="#64748b", fontsize=8.2, fontweight="bold", ha="right", va="center")
        ax_card.plot([0.00, 1.00], [4.92, 4.92], color="#e2e8f0", lw=1.1)

        bar_x0, bar_w_max = 0.30, 0.28
        for k in range(5):
            y_pos = 4.26 - k * 0.96
            pid_k = int(row[f"p{k}_id"])
            nm_k = _badge_surname(str(tl[f"p{k}_name"].iloc[0]))
            blep_k = float(row[f"p{k}_xpts"])
            wt_k = float(row[f"p{k}_opt_weight"]) * 100.0
            contrib_k = float(row[f"p{k}_opt_share"])
            col_k = PLAYER_PALETTE[k]
            is_bh = (bh_pid_now is not None and pid_k == bh_pid_now)

            if is_bh:
                ax_card.add_patch(mpatches.FancyBboxPatch(
                    (-0.01, y_pos - 0.37), 1.02, 0.74,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    facecolor="#fff7ed", edgecolor="#fdba74", lw=1.0, zorder=0,
                ))

            # Color dot + player name (+ subtle BALL badge when holding ball)
            ax_card.scatter([0.020], [y_pos], s=74, c=[col_k], edgecolors="#ffffff", linewidths=1.1, zorder=3)
            ax_card.text(0.048, y_pos, nm_k, color="#0f172a", fontsize=9.8, fontweight="bold", ha="left", va="center", zorder=3)
            if is_bh:
                ax_card.text(
                    0.215, y_pos, "BALL", color="#c2410c", fontsize=7.0, fontweight="bold", ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.25", facecolor="#ffedd5", edgecolor="#fb923c", lw=0.8),
                    zorder=3,
                )

            # Background track + proportional BLEP bar
            ax_card.add_patch(mpatches.FancyBboxPatch(
                (bar_x0, y_pos - 0.20), bar_w_max, 0.40,
                boxstyle="round,pad=0.0,rounding_size=0.06",
                facecolor="#f1f5f9", edgecolor="none", zorder=1,
            ))
            fill_w = max(0.012, min(1.0, blep_k / bar_max_xpts) * bar_w_max)
            ax_card.add_patch(mpatches.FancyBboxPatch(
                (bar_x0, y_pos - 0.20), fill_w, 0.40,
                boxstyle="round,pad=0.0,rounding_size=0.06",
                facecolor=col_k, edgecolor="none", alpha=0.86, zorder=2,
            ))

            # Explicit formula columns: BLEP x Share = Contribution
            ax_card.text(0.67, y_pos, f"{blep_k:.2f}", color="#0f172a", fontsize=9.8, fontweight="bold", ha="right", va="center", zorder=3)
            ax_card.text(
                0.82, y_pos, f"× {wt_k:.0f}%",
                color="#0f172a" if wt_k >= 20.0 else "#64748b",
                fontsize=9.5, fontweight="bold" if wt_k >= 20.0 else "medium",
                ha="right", va="center", zorder=3,
            )
            ax_card.text(
                0.99, y_pos, f"= {contrib_k:.2f}",
                color="#0f172a" if wt_k >= 20.0 else "#475569",
                fontsize=9.8, fontweight="bold" if wt_k >= 20.0 else "medium",
                ha="right", va="center", zorder=3,
            )

        # Clean total footer row tying the 5 contributions directly to instantaneous Team EP at t
        ax_card.plot([0.00, 1.00], [-0.14, -0.14], color="#cbd5e1", lw=1.2)
        tot_lbl = f"TEAM EP at release (t = {t_pts:.2f}s · Σ EP × P(Next))" if in_flight else f"TEAM EP at t = {t_pts:.2f}s  (Σ EP × Next-Shot Prob.)"
        ax_card.text(0.00, -0.66, tot_lbl, color="#0f172a", fontsize=9.4, fontweight="bold", ha="left", va="center")
        ax_card.text(0.82, -0.66, "100%", color="#64748b", fontsize=9.2, fontweight="bold", ha="right", va="center")
        ax_card.text(0.99, -0.66, f"= {row['team_floor_soft']:.2f}", color="#0f172a", fontsize=10.4, fontweight="bold", ha="right", va="center")

    fps_out = max(8, int(round(FPS / step_frames)))
    n_pause_reps = max(1, int(round(pause_seconds * fps_out)))
    n_end_reps_mp4 = max(1, int(round((1.4 if mp4_pauses else 0.9) * fps_out)))

    # Render each unique sampled frame cleanly: smooth voiceover-ready MP4 (if ffmpeg available) + pausing GIF
    import shutil
    from contextlib import nullcontext

    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    has_ffmpeg = shutil.which("ffmpeg") is not None
    writer = animation.FFMpegWriter(fps=fps_out, bitrate=2800) if has_ffmpeg else None
    if not has_ffmpeg:
        print(f"[viz] Warning: ffmpeg not found on PATH; skipping MP4 export ({out.name}) and writing GIF only.")

    gif_frames: List[Image.Image] = []
    gif_durations_ms: List[int] = []
    base_ms = int(round(1000.0 / fps_out))
    pause_ms = int(round(pause_seconds * 1000.0))

    if save_pause_previews is not None:
        Path(save_pause_previews).mkdir(parents=True, exist_ok=True)

    ctx = writer.saving(fig, str(out), dpi=120) if writer is not None else nullcontext()
    with ctx:
        for i in range(len(frames_data)):
            is_pause = i in pause_by_idx
            is_last = (i == len(frames_data) - 1)

            if mp4_pauses:
                _draw_frame(i, show_pause_callout=True)
                fig.canvas.draw()
                if writer is not None:
                    reps = n_pause_reps if is_pause else (n_end_reps_mp4 if is_last else 1)
                    for _ in range(reps):
                        writer.grab_frame()
                if is_pause and save_pause_previews is not None:
                    b_tag = pause_by_idx[i]["badge"]
                    fig.savefig(Path(save_pause_previews) / f"pause_{b_tag}.png", dpi=115, facecolor="#ffffff")
                if out_gif is not None:
                    rgba = np.asarray(fig.canvas.buffer_rgba())
                    im_pil = Image.fromarray(rgba[:, :, :3]).resize((1080, 634), Image.Resampling.LANCZOS)
                    gif_frames.append(im_pil)
                    gif_durations_ms.append(pause_ms if is_pause else (1800 if is_last else base_ms))
            else:
                # Smooth continuous MP4 (no mid-play pauses or flashing PAUSED headers)
                _draw_frame(i, show_pause_callout=False)
                fig.canvas.draw()
                if writer is not None:
                    reps = n_end_reps_mp4 if is_last else 1
                    for _ in range(reps):
                        writer.grab_frame()

                if out_gif is not None:
                    if is_pause:
                        # Re-draw only the 4 key-moment frames with the high-contrast navy callout for the pausing GIF
                        _draw_frame(i, show_pause_callout=True)
                        fig.canvas.draw()
                        if save_pause_previews is not None:
                            b_tag = pause_by_idx[i]["badge"]
                            fig.savefig(Path(save_pause_previews) / f"pause_{b_tag}.png", dpi=115, facecolor="#ffffff")
                    rgba = np.asarray(fig.canvas.buffer_rgba())
                    im_pil = Image.fromarray(rgba[:, :, :3]).resize((1080, 634), Image.Resampling.LANCZOS)
                    gif_frames.append(im_pil)
                    gif_durations_ms.append(pause_ms if is_pause else (1800 if is_last else base_ms))

    if out_gif is not None and gif_frames:
        gif_p = Path(out_gif)
        gif_p.parent.mkdir(parents=True, exist_ok=True)
        # Clean dither-free adaptive palette -> razor sharp text on white + compact GitHub-friendly GIF (~2.5 MB)
        q_frames = [fr.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for fr in gif_frames]
        q_frames[0].save(
            str(gif_p),
            save_all=True,
            append_images=q_frames[1:],
            duration=gif_durations_ms,
            loop=0,
            optimize=True,
        )

    plt.close(fig)
    return out




def _save_pil_frames_mp4(frames: list, out_mp4: Path | str, fps: int, end_hold_s: float = 1.8) -> Optional[Path]:
    """Write a list of uniform-size RGB PIL images to a web-compatible H.264 MP4 (skips cleanly if ffmpeg absent)."""
    import shutil
    import subprocess

    out = Path(out_mp4)
    if shutil.which("ffmpeg") is None:
        print(f"[viz] Warning: ffmpeg not found on PATH; skipping MP4 export ({out.name}).")
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    n_end = max(1, int(round(end_hold_s * fps)))
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-movflags", "+faststart", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    for i, im in enumerate(frames):
        raw = im.convert("RGB").tobytes()
        reps = n_end if i == len(frames) - 1 else 1
        for _ in range(reps):
            proc.stdin.write(raw)
    proc.stdin.close()
    proc.wait()
    return out


def animate_split_play_gifs(
    model: OpenSpacesModel,
    game: GameBundle,
    start_frame: int,
    end_frame: int,
    off_team_id: int,
    out_court_gif: Path | str,
    out_timeline_gif: Path | str,
    court_title: str = "Live Half-Court Expected Points (EP): Real Madrid Q1 vs. Tenerife",
    timeline_title: str = "Team Expected Points (EP) & 5-Player Attribution Over the Play",
    step_frames: int = 2,
    grid_step: float = 1.0,
    phase_notes: Optional[List[tuple[float, str]]] = None,
    key_markers: Optional[List[dict]] = None,
    shot_frame: Optional[int] = None,
    shot_end_frame: Optional[int] = None,
    shot_result: str = "",
    shot_made: Optional[bool] = None,
    out_court_mp4: Optional[Path | str] = None,
    out_timeline_mp4: Optional[Path | str] = None,
) -> tuple[Path, Path]:
    """Render TWO separate, smooth (pause only at shot finish) synchronized GIFs (+ optional MP4s):
      1. `out_court_gif`: Full-size Live Half-Court EP Replay (Voronoi, halos, pass completion %, shot prob.).
      2. `out_timeline_gif`: Full-size Team EP Over the Play + Live 5-Player Attribution Scorecard.
    """
    from PIL import Image

    live_end = min(end_frame, shot_frame) if shot_frame is not None else end_frame
    tl = model.evaluate_play_timeline(
        game, start_frame, live_end, off_team_id,
        step_frames=step_frames, include_voronoi_integral=False,
    )
    assert not tl.empty, "Empty play timeline for split GIFs"

    lineup_ids = [int(tl[f"p{k}_id"].iloc[0]) for k in range(5)]
    id_to_col = {pid: PLAYER_PALETTE[k] for k, pid in enumerate(lineup_ids)}
    t0_frame = int(tl["frame"].iloc[0])

    # Precompute surfaces + frames ONCE for both synchronized GIFs
    frames_data = []
    for _, row in tl.iterrows():
        fr = game.get_oriented_frame(int(row["frame"]), off_team_id)
        if fr is None:
            continue
        surf = model.compute_combined_team_surface(fr, grid_step=grid_step, pass_adjusted=True)
        ev = model.evaluate_frame_players(fr)
        frames_data.append((row, fr, surf, ev, 0, float(row["time_s"])))

    last_live_row, _, last_live_surf, last_live_ev, _, shot_t_val = frames_data[-1]
    last_live_f = int(last_live_row["frame"])
    has_shot_flight = (shot_frame is not None and end_frame > last_live_f)
    if has_shot_flight:
        f_cur = last_live_f + step_frames
        while f_cur <= end_frame:
            fr_f = game.get_oriented_frame(f_cur, off_team_id)
            if fr_f is not None:
                sh_st = 2 if (shot_end_frame is not None and f_cur >= shot_end_frame) else 1
                frames_data.append((last_live_row, fr_f, last_live_surf, last_live_ev, sh_st, (f_cur - t0_frame) / FPS))
            f_cur += step_frames
        if int(frames_data[-1][1]["frame"]) < end_frame:
            fr_last = game.get_oriented_frame(end_frame, off_team_id)
            if fr_last is not None:
                sh_st = 2 if (shot_end_frame is None or end_frame >= shot_end_frame) else 1
                frames_data.append((last_live_row, fr_last, last_live_surf, last_live_ev, sh_st, (end_frame - t0_frame) / FPS))

    smooth_ball_xyz = _smooth_ball_display_xyz([fr["ball_xyz"] for _, fr, _, _, _, _ in frames_data])
    marker_by_idx: Dict[int, dict] = {}
    if key_markers:
        sampled_frames = np.array([int(fr["frame"]) for _, fr, _, _, _, _ in frames_data], dtype=int)
        for km in key_markers:
            nearest_i = int(np.argmin(np.abs(sampled_frames - int(km["frame"]))))
            marker_by_idx[nearest_i] = km

    t_end = float(frames_data[-1][5]) if frames_data else 1.0
    ymax_st = max(1.68, float(tl["team_floor_soft"].max()) * 1.24)
    bar_max_xpts = max(1.65, float(tl[[f"p{k}_xpts" for k in range(5)]].max().max()) * 1.08)

    def _active_note(cur_t: float) -> str:
        if not phase_notes:
            return ""
        msg = phase_notes[0][1]
        for pt_t, txt in phase_notes:
            if cur_t >= pt_t - 1e-6:
                msg = txt
        return msg

    fps_out = max(8, int(round(FPS / step_frames)))
    base_ms = int(round(1000.0 / fps_out))
    durations_ms = [base_ms] * len(frames_data)
    if durations_ms:
        durations_ms[-1] = 1800

    # --- GIF 1: Full-size Live Half-Court EP Replay ---
    fig1 = plt.figure(figsize=(8.8, 8.9), facecolor="#ffffff")
    ax_c = fig1.add_axes([0.045, 0.162, 0.910, 0.624])
    _add_bdb_masthead(
        fig1,
        headline=court_title,
        subtitle="Colored O: Offense (size = next-shot prob.; orange ring = ball)  ·  Dark ×: Defense  ·  Dashed: Pass completion %",
        footer="Data: SkillCorner Liga ACB 2025-26 (25 fps 3D tracking + 293 season games)  ·  Expected Points (EP) for Basketball",
    )
    # Offense legend strip
    strip_y = 0.864
    f1w, f1h = fig1.get_size_inches()
    dw1, dh1 = 0.014, 0.014 * (f1w / f1h)
    fig1.add_artist(plt.Line2D([0.040, 0.960], [strip_y + 0.022, strip_y + 0.022], color="#e2e8f0", lw=1.0, transform=fig1.transFigure))
    fig1.add_artist(plt.Line2D([0.040, 0.960], [strip_y - 0.022, strip_y - 0.022], color="#e2e8f0", lw=1.0, transform=fig1.transFigure))
    x_cur = 0.055
    for k in range(5):
        nm = _short_name(str(tl[f"p{k}_name"].iloc[0]))
        fig1.patches.append(mpatches.Ellipse((x_cur, strip_y), width=dw1, height=dh1, facecolor=PLAYER_PALETTE[k], edgecolor="#ffffff", lw=1.0, transform=fig1.transFigure))
        fig1.text(x_cur + 0.015, strip_y, nm, ha="left", va="center", color="#0f172a", fontsize=9.8, fontweight="bold")
        x_cur += 0.184

    cbar_ax = fig1.add_axes([0.20, 0.128, 0.60, 0.015])
    sm = plt.cm.ScalarMappable(cmap=OPEN_SPACES_CMAP, norm=mcolors.Normalize(vmin=0.0, vmax=1.60))
    cb = fig1.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cb.set_ticks([0.0, 0.4, 0.8, 1.2, 1.6])
    cb.set_ticklabels(["0.0", "0.4", "0.8", "1.2", "1.6+ EP"])
    cb.ax.xaxis.set_tick_params(color="#94a3b8", labelcolor="#475569", labelsize=8.8, pad=2)
    cb.outline.set_edgecolor("#e2e8f0")

    banner1 = fig1.text(
        0.50, 0.062, "", ha="center", va="center",
        color="#1e293b", fontsize=9.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.2),
    )

    court_imgs: List[Image.Image] = []
    for idx in range(len(frames_data)):
        row, fr, surf, ev, sh_state, cur_t = frames_data[idx]
        in_flight = sh_state > 0
        trail = [tuple(smooth_ball_xyz[j][:2]) for j in range(max(0, idx - (7 if in_flight else 5)), idx + 1)]
        bh_idx_now = -1 if in_flight else int(ev["bh_idx"])

        ax_c.clear()
        ax_c.set_facecolor("#ffffff")
        _plot_surface_on_ax(ax_c, surf["gx"], surf["gy"], surf["xpts_reachable"], vmin=0.00, vmax=1.60)
        if not in_flight:
            _overlay_voronoi_boundaries(ax_c, surf["gx"], surf["gy"], surf["owner_idx"], surf["in_range_mask"])
            _overlay_open_pass_lanes(ax_c, fr, ev, ball_xyz_override=smooth_ball_xyz[idx])
        pid_to_share = {int(row[f"p{k}_id"]): float(row[f"p{k}_opt_weight"]) for k in range(5)}
        off_shares_now = np.array([pid_to_share.get(int(pid), 0.2) for pid in fr["off_ids"]], dtype=float)
        _overlay_players(
            ax_c, fr, player_names=game.player_names, player_xpts=None if in_flight else ev["xpts_pass"],
            label_offense=True, id_to_color=id_to_col, ball_trail_xy=trail,
            bh_idx=bh_idx_now, badge_fontsize=10.8,
            ball_xyz_override=smooth_ball_xyz[idx],
            player_shares=off_shares_now,
        )
        if sh_state == 2 and shot_result:
            is_mk = bool(shot_made)
            res_col = "#059669" if is_mk else "#dc2626"
            ax_c.scatter([HOOP_XY[1]], [HOOP_XY[0]], s=360, facecolors=res_col, alpha=0.22, edgecolors=res_col, linewidths=2.2, zorder=7)
            ax_c.text(
                0.0, -3.0, shot_result,
                ha="center", va="center", color="#ffffff", fontsize=11.6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.38,rounding_size=0.30", facecolor=res_col, edgecolor="#ffffff", lw=1.8),
                zorder=25,
            )

        sc_disp = float(fr.get("shot_clock", row["shot_clock"])) if np.isfinite(float(fr.get("shot_clock", np.nan))) else float(row["shot_clock"])
        status_tag = f"{shot_result}  ·  " if (sh_state == 2 and shot_result) else ("SHOT IN FLIGHT  ·  " if sh_state == 1 else "LIVE  ·  ")
        ax_c.set_title(
            f"{status_tag}t = {cur_t:.2f}s (SC {sc_disp:.1f}s)   |   Team EP: {row['team_floor_soft']:.2f}",
            color="#059669" if (sh_state == 2 and shot_made) else "#0f172a",
            fontsize=11.4, fontweight="bold", loc="left", pad=8,
        )
        if sh_state == 2 and shot_result:
            banner1.set_text(f"{'MADE' if shot_made else 'MISSED'} ({shot_result})  |  Shot-release Team EP = {row['team_floor_soft']:.2f}")
            banner1.set_color("#ffffff")
            banner1.set_bbox(dict(boxstyle="round,pad=0.46,rounding_size=0.35", facecolor="#0f172a", edgecolor="#059669" if shot_made else "#dc2626", lw=1.8))
        else:
            banner1.set_text(_active_note(cur_t) or f"Team EP: {row['team_floor_soft']:.2f}")
            banner1.set_color("#1e293b")
            banner1.set_bbox(dict(boxstyle="round,pad=0.45,rounding_size=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.2))

        fig1.canvas.draw()
        rgba = np.asarray(fig1.canvas.buffer_rgba())
        court_imgs.append(Image.fromarray(rgba[:, :, :3]).resize((840, 840), Image.Resampling.LANCZOS))

    plt.close(fig1)

    p_court = Path(out_court_gif)
    p_court.parent.mkdir(parents=True, exist_ok=True)
    q1 = [im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for im in court_imgs]
    q1[0].save(str(p_court), save_all=True, append_images=q1[1:], duration=durations_ms, loop=0, optimize=True)
    if out_court_mp4 is not None:
        _save_pil_frames_mp4(court_imgs, out_court_mp4, fps=fps_out, end_hold_s=1.8)

    # --- GIF 2: Full-size Team EP Over the Play + Live 5-Player Attribution Scorecard ---
    fig2 = plt.figure(figsize=(10.2, 7.8), facecolor="#ffffff")
    gs2 = fig2.add_gridspec(2, 1, height_ratios=[1.34, 1.08], hspace=0.33, left=0.085, right=0.955, top=0.772, bottom=0.140)
    ax_s = fig2.add_subplot(gs2[0, 0])
    ax_card = fig2.add_subplot(gs2[1, 0])
    _add_bdb_masthead(
        fig2,
        headline=timeline_title,
        subtitle="Real Madrid Q1 vs. Tenerife  ·  Team EP = Sum of (Individual EP × Next-Shot Probability) via multinomial logistic regression",
        footer="Data: SkillCorner Liga ACB 2025-26 (25 fps 3D tracking + 293 season games)  ·  Expected Points (EP) for Basketball",
    )
    strip_y2 = 0.862
    f2w, f2h = fig2.get_size_inches()
    dw2, dh2 = 0.0115, 0.0115 * (f2w / f2h)
    fig2.add_artist(plt.Line2D([0.040, 0.960], [strip_y2 + 0.024, strip_y2 + 0.024], color="#e2e8f0", lw=1.0, transform=fig2.transFigure))
    fig2.add_artist(plt.Line2D([0.040, 0.960], [strip_y2 - 0.024, strip_y2 - 0.024], color="#e2e8f0", lw=1.0, transform=fig2.transFigure))
    fig2.text(0.040, strip_y2, "OFFENSE", ha="left", va="center", color="#64748b", fontsize=9.0, fontweight="bold")
    x_cur = 0.135
    for k in range(5):
        nm = _short_name(str(tl[f"p{k}_name"].iloc[0]))
        fig2.patches.append(mpatches.Ellipse((x_cur, strip_y2), width=dw2, height=dh2, facecolor=PLAYER_PALETTE[k], edgecolor="#ffffff", lw=1.0, transform=fig2.transFigure))
        fig2.text(x_cur + 0.013, strip_y2, nm, ha="left", va="center", color="#0f172a", fontsize=10.0, fontweight="bold")
        x_cur += 0.165

    banner2 = fig2.text(
        0.50, 0.064, "", ha="center", va="center",
        color="#1e293b", fontsize=10.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.45,rounding_size=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.2),
    )

    tl_imgs: List[Image.Image] = []
    for idx in range(len(frames_data)):
        row, fr, surf, ev, sh_state, cur_t = frames_data[idx]
        in_flight = sh_state > 0
        t_pts = shot_t_val if in_flight else cur_t
        bh_idx_now = -1 if in_flight else int(ev["bh_idx"])
        bh_pid_now = None
        if (not in_flight) and 0 <= bh_idx_now < len(fr["off_ids"]) and np.all(np.isfinite(smooth_ball_xyz[idx][:2])):
            d_bh = float(np.hypot(fr["off_xy"][bh_idx_now, 0] - smooth_ball_xyz[idx][0], fr["off_xy"][bh_idx_now, 1] - smooth_ball_xyz[idx][1]))
            bz_now = float(smooth_ball_xyz[idx][2]) if np.isfinite(smooth_ball_xyz[idx][2]) else 4.0
            if d_bh <= 4.0 and bz_now <= 10.5:
                bh_pid_now = int(fr["off_ids"][bh_idx_now])

        sub = tl[tl["time_s"] <= t_pts + 1e-6]
        ax_s.clear()
        _style_bdb_chart_ax(ax_s)
        shares_sub = [sub[f"p{k}_opt_share"].values for k in range(5)]
        ax_s.stackplot(sub["time_s"], shares_sub, colors=PLAYER_PALETTE, alpha=0.84, edgecolor="#ffffff", lw=1.0, zorder=2)
        ax_s.plot(sub["time_s"], sub["team_floor_soft"], color="#0f172a", lw=3.0, zorder=4)
        ax_s.scatter([t_pts], [row["team_floor_soft"]], s=68, c="#0f172a", edgecolors="#ffffff", linewidths=2.0, zorder=6)
        if has_shot_flight and shot_t_val < t_end - 0.05:
            ax_s.axvspan(shot_t_val, t_end + 0.25, color="#94a3b8", alpha=0.12, zorder=1)
            ax_s.axvline(shot_t_val, color="#ea580c", ls="--", lw=1.6, zorder=5)
            ax_s.text(
                shot_t_val, ymax_st * 0.97, "SHOT", ha="center", va="top",
                color="#ffffff", fontsize=8.4, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#ea580c", edgecolor="none"),
                zorder=9,
            )
        for pi, pinfo in marker_by_idx.items():
            pt_t = float(frames_data[pi][5])
            passed = cur_t >= pt_t - 0.04
            ax_s.axvline(pt_t, color="#94a3b8" if passed else "#cbd5e1", ls=":", lw=1.1, zorder=3)
            ax_s.text(
                pt_t, ymax_st * 0.96, str(pinfo["badge"]), ha="center", va="top",
                color="#ffffff", fontsize=8.8, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.22", facecolor="#2563eb" if passed else "#94a3b8", edgecolor="#ffffff", lw=1.0),
                zorder=8,
            )
        ax_s.set_xlim(0, t_end + 0.25)
        ax_s.set_ylim(0, ymax_st)
        if in_flight:
            ax_s.set_title(f"Team EP Frozen at Shot Release: {row['team_floor_soft']:.2f} EP (t = {t_pts:.2f}s)", color="#0f172a", fontsize=11.6, fontweight="bold", loc="left", pad=8)
        else:
            ax_s.set_title(f"Team EP Over the Play: {row['team_floor_soft']:.2f} EP (at t = {cur_t:.2f}s)", color="#0f172a", fontsize=11.6, fontweight="bold", loc="left", pad=8)
        ax_s.set_xlabel("Elapsed Play Time (seconds)", color="#334155", fontsize=10.0, fontweight="bold", labelpad=5)
        ax_s.set_ylabel("Team EP (Expected Points)", color="#334155", fontsize=10.0, fontweight="bold")
        ax_s.tick_params(labelsize=9.6)

        ax_card.clear()
        ax_card.set_facecolor("#ffffff")
        ax_card.set_xlim(0.0, 1.0)
        ax_card.set_ylim(-1.18, 5.55)
        ax_card.axis("off")
        ax_card.text(0.00, 5.26, "PLAYER", color="#64748b", fontsize=8.6, fontweight="bold", ha="left", va="center")
        ax_card.text(0.28, 5.26, "LIVE EP", color="#64748b", fontsize=8.6, fontweight="bold", ha="left", va="center")
        ax_card.text(0.68, 5.26, "EP", color="#64748b", fontsize=8.6, fontweight="bold", ha="right", va="center")
        ax_card.text(0.83, 5.26, "× P(NEXT)", color="#64748b", fontsize=8.6, fontweight="bold", ha="right", va="center")
        ax_card.text(0.99, 5.26, "= CONTRIB", color="#64748b", fontsize=8.6, fontweight="bold", ha="right", va="center")
        ax_card.plot([0.00, 1.00], [4.92, 4.92], color="#e2e8f0", lw=1.1)

        bar_x0, bar_w_max = 0.28, 0.32
        for k in range(5):
            y_pos = 4.26 - k * 0.96
            pid_k = int(row[f"p{k}_id"])
            nm_k = _badge_surname(str(tl[f"p{k}_name"].iloc[0]))
            ep_k = float(row[f"p{k}_xpts"])
            wt_k = float(row[f"p{k}_opt_weight"]) * 100.0
            contrib_k = float(row[f"p{k}_opt_share"])
            col_k = PLAYER_PALETTE[k]
            is_bh = (bh_pid_now is not None and pid_k == bh_pid_now)
            if is_bh:
                ax_card.add_patch(mpatches.FancyBboxPatch(
                    (-0.01, y_pos - 0.37), 1.02, 0.74,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    facecolor="#fff7ed", edgecolor="#fdba74", lw=1.0, zorder=0,
                ))
            ax_card.scatter([0.018], [y_pos], s=80, c=[col_k], edgecolors="#ffffff", linewidths=1.1, zorder=3)
            ax_card.text(0.044, y_pos, nm_k, color="#0f172a", fontsize=10.2, fontweight="bold", ha="left", va="center", zorder=3)
            if is_bh:
                ax_card.text(
                    0.195, y_pos, "BALL", color="#c2410c", fontsize=7.4, fontweight="bold", ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.25", facecolor="#ffedd5", edgecolor="#fb923c", lw=0.8),
                    zorder=3,
                )
            ax_card.add_patch(mpatches.FancyBboxPatch(
                (bar_x0, y_pos - 0.21), bar_w_max, 0.42,
                boxstyle="round,pad=0.0,rounding_size=0.06",
                facecolor="#f1f5f9", edgecolor="none", zorder=1,
            ))
            fill_w = max(0.012, min(1.0, ep_k / bar_max_xpts) * bar_w_max)
            ax_card.add_patch(mpatches.FancyBboxPatch(
                (bar_x0, y_pos - 0.21), fill_w, 0.42,
                boxstyle="round,pad=0.0,rounding_size=0.06",
                facecolor=col_k, edgecolor="none", alpha=0.88, zorder=2,
            ))
            ax_card.text(0.68, y_pos, f"{ep_k:.2f}", color="#0f172a", fontsize=10.2, fontweight="bold", ha="right", va="center", zorder=3)
            ax_card.text(0.83, y_pos, f"× {wt_k:.0f}%", color="#0f172a" if wt_k >= 20.0 else "#64748b", fontsize=9.8, fontweight="bold" if wt_k >= 20.0 else "medium", ha="right", va="center", zorder=3)
            ax_card.text(0.99, y_pos, f"= {contrib_k:.2f}", color="#0f172a" if wt_k >= 20.0 else "#475569", fontsize=10.2, fontweight="bold" if wt_k >= 20.0 else "medium", ha="right", va="center", zorder=3)

        ax_card.plot([0.00, 1.00], [-0.14, -0.14], color="#cbd5e1", lw=1.2)
        tot_lbl = f"TEAM EP at release (t = {t_pts:.2f}s · Σ EP × P(Next))" if in_flight else f"TEAM EP at t = {t_pts:.2f}s  (Σ EP × Next-Shot Prob.)"
        ax_card.text(0.00, -0.66, tot_lbl, color="#0f172a", fontsize=9.8, fontweight="bold", ha="left", va="center")
        ax_card.text(0.83, -0.66, "100%", color="#64748b", fontsize=9.6, fontweight="bold", ha="right", va="center")
        ax_card.text(0.99, -0.66, f"= {row['team_floor_soft']:.2f}", color="#0f172a", fontsize=10.8, fontweight="bold", ha="right", va="center")

        if sh_state == 2 and shot_result:
            banner2.set_text(f"{'MADE' if shot_made else 'MISSED'} ({shot_result})  |  Shot-release Team EP = {row['team_floor_soft']:.2f}")
            banner2.set_color("#ffffff")
            banner2.set_bbox(dict(boxstyle="round,pad=0.46,rounding_size=0.35", facecolor="#0f172a", edgecolor="#059669" if shot_made else "#dc2626", lw=1.8))
        else:
            banner2.set_text(_active_note(cur_t) or f"Team EP: {row['team_floor_soft']:.2f}")
            banner2.set_color("#1e293b")
            banner2.set_bbox(dict(boxstyle="round,pad=0.45,rounding_size=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.2))

        fig2.canvas.draw()
        rgba2 = np.asarray(fig2.canvas.buffer_rgba())
        tl_imgs.append(Image.fromarray(rgba2[:, :, :3]).resize((920, 704), Image.Resampling.LANCZOS))

    plt.close(fig2)

    p_tl = Path(out_timeline_gif)
    p_tl.parent.mkdir(parents=True, exist_ok=True)
    q2 = [im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in tl_imgs]
    q2[0].save(str(p_tl), save_all=True, append_images=q2[1:], duration=durations_ms, loop=0, optimize=True)
    if out_timeline_mp4 is not None:
        _save_pil_frames_mp4(tl_imgs, out_timeline_mp4, fps=fps_out, end_hold_s=1.8)
    return p_court, p_tl


def _extract_marked_play_events(
    game: GameBundle,
    start_frame: int,
    end_frame: int,
    off_team_id: int,
) -> List[dict]:
    """Collect SkillCorner marked actions inside [start_frame, end_frame] for clickable jump links."""
    specs = [
        ("off_ball_screens", "frame", "Off-Ball Screen", ("cutterId", "screenerId")),
        ("picks", "frame", "Ball Screen (PnR)", ("ballhandlerId", "screenerId")),
        ("handoffs", "frame", "Handoff", ("receiverId", "setterId")),
        ("drives", "startFrame", "Drive", ("ballhandlerId",)),
        ("passes", "startFrame", "Pass", ("passerId", "receiverId")),
        ("closeouts", "startFrame", "Closeout", ("ballhandlerDefId", "ballhandlerId")),
        ("shots", "startFrame", "Shot", ("shooterId",)),
        ("turnovers", "frame", "Turnover", ("turnedOverId", "stealerId")),
        ("fouls", "frame", "Foul", ("foulerId", "fouledId")),
    ]
    raw_evs = []
    for tbl, fcol, label, actor_cols in specs:
        for e in game.events.get(tbl, []):
            f = e.get(fcol)
            if f is None:
                continue
            fi = int(f)
            if fi < start_frame or fi > end_frame:
                continue
            if int(e.get("offTeamId", -1)) != int(off_team_id):
                continue
            if tbl == "passes" and (e.get("inbounds") or e.get("backcourt")):
                continue
            actors = []
            for ac in actor_cols:
                aid = e.get(ac)
                if aid is not None:
                    nm = game.player_names.get(int(aid))
                    if nm:
                        actors.append(_badge_surname(nm))
            detail = " → ".join(actors) if tbl in ("passes", "closeouts", "turnovers") else " / ".join(actors)
            tag = label
            if tbl == "picks" and not e.get("direct"):
                tag = "Secondary PnR"
            elif tbl == "shots":
                if e.get("fouled") and not e.get("outcome"):
                    tag = "3PT Foul (FTs)" if e.get("three") else "2PT Foul (FTs)"
                else:
                    tag = "3PT FGM" if (e.get("three") and e.get("outcome")) else (
                        "2PT FGM" if e.get("outcome") else ("3PT Miss" if e.get("three") else "2PT Miss")
                    )
            elif tbl == "passes" and e.get("assistOpp"):
                tag = "Assist Pass"
            elif tbl == "turnovers":
                tag = "Turnover (Steal)" if e.get("stealerId") is not None else "Turnover"
            elif tbl == "fouls":
                tag = "Shooting Foul" if e.get("shooting") else "Foul"
            raw_evs.append({
                "t": round((fi - start_frame) / FPS, 2),
                "kind": tag,
                "who": detail,
                "cat": tbl,
            })
    raw_evs.sort(key=lambda x: x["t"])
    return raw_evs


def _encode_play_payload(
    model: OpenSpacesModel,
    game: GameBundle,
    start_frame: int,
    end_frame: int,
    off_team_id: int,
    tab_label: str,
    title: str,
    subtitle: str,
    step_frames: int = 2,
    grid_step: float = 1.25,
    phase_notes: Optional[List[tuple[float, str]]] = None,
    pause_moments: Optional[List[dict]] = None,
    quarter: Optional[int] = None,
    team: str = "",
    tags: Optional[Sequence[str]] = None,
    shot_frame: Optional[int] = None,
    shot_end_frame: Optional[int] = None,
    shot_result: str = "",
    shot_made: Optional[bool] = None,
) -> dict:
    """Serialize one possession into a compact base64-packed JSON payload for HTML5 canvas replay.

    When `shot_frame` is supplied and `end_frame > shot_frame`, live BLEP surfaces and curves are
    computed through shot release (`f <= shot_frame`) while post-release frames (`f > shot_frame`)
    continue animating all 10 players and the 3D basketball arcing to the rim with zero extra grid bloat.
    """
    live_end = min(end_frame, shot_frame) if shot_frame is not None else end_frame
    tl = model.evaluate_play_timeline(
        game, start_frame, live_end, off_team_id,
        step_frames=step_frames, include_voronoi_integral=False,
    )
    assert not tl.empty, f"Empty timeline for {tab_label}"

    player_labels = [_short_name(str(tl[f"p{k}_name"].iloc[0])) for k in range(5)]
    player_ids = [int(tl[f"p{k}_id"].iloc[0]) for k in range(5)]
    id_to_slot = {pid: k for k, pid in enumerate(player_ids)}
    id_to_last = {int(pid): _badge_surname(str(game.player_names.get(int(pid), pid))) for pid in player_ids}

    # Build combined frame list: live BLEP frames (f <= live_end) + smooth post-shot flight frames (f > live_end)
    raw_entries: List[tuple[Optional[pd.Series], dict, int]] = []
    for _, row in tl.iterrows():
        fr = game.get_oriented_frame(int(row["frame"]), off_team_id)
        if fr is not None:
            raw_entries.append((row, fr, 0))

    last_live_row = raw_entries[-1][0] if raw_entries else tl.iloc[-1]
    last_live_f = int(last_live_row["frame"])
    t0_frame = int(tl["frame"].iloc[0])

    # Ensure exact shot-release frame is included if stride stepped just past/before it, then append flight frames
    if shot_frame is not None and end_frame > last_live_f:
        flight_step = max(2, min(step_frames, 3))  # crisp 8-12 fps during the 1-second shot arc!
        f_cur = last_live_f + flight_step
        while f_cur <= end_frame:
            fr_f = game.get_oriented_frame(f_cur, off_team_id)
            if fr_f is not None:
                sh_state = 2 if (shot_end_frame is not None and f_cur >= shot_end_frame) else 1
                raw_entries.append((None, fr_f, sh_state))
            f_cur += flight_step
        # Always include final hoop/result frame if available
        if raw_entries[-1][1]["frame"] < end_frame:
            fr_last = game.get_oriented_frame(end_frame, off_team_id)
            if fr_last is not None:
                sh_state = 2 if (shot_end_frame is None or end_frame >= shot_end_frame) else 1
                raw_entries.append((None, fr_last, sh_state))

    smooth_balls = _smooth_ball_display_xyz([fr["ball_xyz"] for _, fr, _ in raw_entries])

    frames_json = []
    xs_out, ys_out = None, None
    grid_bytes_full = bytearray()
    owner_bytes = bytearray()
    grid_scale = 1.65
    n_grids = 0
    last_live_cache: Optional[dict] = None
    shot_t_out: Optional[float] = None

    for idx_r, (row, fr, sh_state) in enumerate(raw_entries):
        sb = smooth_balls[idx_r]
        bz = float(sb[2]) if np.isfinite(sb[2]) else 4.0
        off_occ = [
            1 if (float(fr["off_det"][k]) < 0.5 and float(fr["off_err"][k]) > 3.5) else 0
            for k in range(len(fr["off_ids"]))
        ]

        if sh_state == 0 and row is not None:
            surf = model.compute_combined_team_surface(fr, grid_step=grid_step, pass_adjusted=True)
            ev = model.evaluate_frame_players(fr)
            x_mask = surf["gx"][0, :] <= 0.05
            if xs_out is None:
                xs_out = [round(float(x), 2) for x in surf["gx"][0, x_mask]]
                ys_out = [round(float(y), 2) for y in surf["gy"][:, 0]]

            g_full = np.clip(np.round(surf["xpts_reachable"][:, x_mask] / grid_scale * 255.0), 0, 255).astype(np.uint8)
            slot_map = np.array([id_to_slot.get(int(pid), 0) for pid in surf["off_ids"]], dtype=int)
            raw_own = surf["owner_idx"][:, x_mask]
            own_canon = np.where(raw_own >= 0, slot_map[np.maximum(raw_own, 0)], -1)
            in_r_sub = surf["in_range_mask"][:, x_mask]
            own_u8 = np.where(in_r_sub & (own_canon >= 0), own_canon, 255).astype(np.uint8)
            grid_bytes_full.extend(g_full.tobytes())
            owner_bytes.extend(own_u8.tobytes())
            gi = n_grids
            n_grids += 1

            bh_i = int(ev["bh_idx"])
            bh_has = False
            if 0 <= bh_i < len(fr["off_xy"]) and np.all(np.isfinite(sb[:2])):
                d_bh = float(np.hypot(fr["off_xy"][bh_i, 0] - sb[0], fr["off_xy"][bh_i, 1] - sb[1]))
                bh_has = (d_bh <= 4.0) and (bz <= 10.5)

            t_val = round(float(row["time_s"]), 2)
            shot_t_out = t_val
            last_live_cache = {
                "gi": gi,
                "off_xpts": [round(float(v), 2) for v in ev["xpts_pass"]],
                "pass_prob": [round(float(v), 2) for v in ev["pass_prob"]],
                "p_xpts": [round(float(row[f"p{k}_xpts"]), 3) for k in range(5)],
                "p_shares": [round(float(row[f"p{k}_opt_share"]), 3) for k in range(5)],
                "p_areas": [round(float(row[f"p{k}_opt_weight"] * 100.0), 0) for k in range(5)],
                "court_blep": round(float(row["team_floor_soft"]), 3),
                "team_max": round(float(row["team_floor_max"]), 3),
            }
            frames_json.append({
                "t": t_val,
                "f": int(row["frame"]),
                "gi": gi,
                "sh": 0,
                "sc": round(float(row["shot_clock"]), 1) if np.isfinite(row["shot_clock"]) else 0.0,
                "bh_idx": bh_i if bh_has else -1,
                "off_xy": np.round(fr["off_xy"], 2).tolist(),
                "off_ids": [int(x) for x in fr["off_ids"]],
                "off_slots": [id_to_slot.get(int(x), 0) for x in fr["off_ids"]],
                "off_occ": off_occ,
                "off_xpts": last_live_cache["off_xpts"],
                "pass_prob": last_live_cache["pass_prob"],
                "def_xy": np.round(fr["def_xy"], 2).tolist(),
                "def_ids": [int(x) for x in fr["def_ids"]],
                "def_vxy": np.round(fr["def_vxy"], 2).tolist(),
                "ball_xy": [round(float(sb[0]), 2), round(float(sb[1]), 2)],
                "ball_z": round(bz, 2),
                "p_xpts": last_live_cache["p_xpts"],
                "p_shares": last_live_cache["p_shares"],
                "p_areas": last_live_cache["p_areas"],
                "court_blep": last_live_cache["court_blep"],
                "team_max": last_live_cache["team_max"],
            })
        elif last_live_cache is not None:
            # Post-shot flight / hoop arrival frame: reuse frozen shot-release BLEP & grid!
            sc_v = float(fr["shot_clock"]) if np.isfinite(fr["shot_clock"]) else 0.0
            frames_json.append({
                "t": round((int(fr["frame"]) - t0_frame) / FPS, 2),
                "f": int(fr["frame"]),
                "gi": last_live_cache["gi"],
                "sh": sh_state,
                "sc": round(sc_v, 1),
                "bh_idx": -1,
                "off_xy": np.round(fr["off_xy"], 2).tolist(),
                "off_ids": [int(x) for x in fr["off_ids"]],
                "off_slots": [id_to_slot.get(int(x), 0) for x in fr["off_ids"]],
                "off_occ": off_occ,
                "off_xpts": last_live_cache["off_xpts"],
                "pass_prob": last_live_cache["pass_prob"],
                "def_xy": np.round(fr["def_xy"], 2).tolist(),
                "def_ids": [int(x) for x in fr["def_ids"]],
                "def_vxy": np.round(fr["def_vxy"], 2).tolist(),
                "ball_xy": [round(float(sb[0]), 2), round(float(sb[1]), 2)],
                "ball_z": round(bz, 2),
                "p_xpts": last_live_cache["p_xpts"],
                "p_shares": last_live_cache["p_shares"],
                "p_areas": last_live_cache["p_areas"],
                "court_blep": last_live_cache["court_blep"],
                "team_max": last_live_cache["team_max"],
            })

    # Map pause_moments onto frame indices inside frames_json
    pauses_out = []
    if pause_moments and frames_json:
        f_arr = np.array([fr_j["f"] for fr_j in frames_json], dtype=int)
        for pm in pause_moments:
            ni = int(np.argmin(np.abs(f_arr - int(pm["frame"]))))
            pauses_out.append({
                "idx": ni,
                "t": frames_json[ni]["t"],
                "badge": str(pm["badge"]),
                "heading": str(pm["heading"]),
                "caption": str(pm["caption"]),
                "highlight_pid": int(pm["highlight_pid"]) if pm.get("highlight_pid") is not None else -1,
            })

    inferred_team = team or (game.home_team_name if int(off_team_id) == int(game.home_team_id) else game.away_team_name)
    inferred_q = int(quarter) if quarter is not None else (int(raw_entries[0][1]["period"]) if raw_entries else 1)
    inferred_matchup = f"{game.home_team_name} vs. {game.away_team_name}"
    shot_end_t_out = round((int(shot_end_frame) - t0_frame) / FPS, 2) if (shot_end_frame is not None and shot_frame is not None) else None

    return {
        "tab": tab_label,
        "title": title,
        "subtitle": subtitle,
        "quarter": inferred_q,
        "team": inferred_team,
        "matchup": inferred_matchup,
        "tags": list(tags) if tags else [],
        "peak_blep": round(float(tl["team_floor_soft"].max()), 2),
        "end_blep": round(float(tl["team_floor_soft"].iloc[-1]), 2),
        "shot_t": shot_t_out if shot_frame is not None else None,
        "shot_end_t": shot_end_t_out,
        "shot_result": shot_result,
        "shot_made": shot_made,
        "step_frames": int(step_frames),
        "xs": xs_out,
        "ys": ys_out,
        "ny": len(ys_out or []),
        "nx": len(xs_out or []),
        "grid_scale": grid_scale,
        "grid_full_b64": base64.b64encode(bytes(grid_bytes_full)).decode("ascii"),
        "owner_b64": base64.b64encode(bytes(owner_bytes)).decode("ascii"),
        "players": player_labels,
        "player_ids": player_ids,
        "id_to_last": id_to_last,
        "phase_notes": [[round(float(pt_t), 2), txt] for pt_t, txt in (phase_notes or [])],
        "pauses": pauses_out,
        "events": _extract_marked_play_events(game, t0_frame, end_frame, off_team_id),
        "frames": frames_json,
    }


def export_multi_play_interactive_html(
    model: OpenSpacesModel,
    play_specs: Sequence[dict],
    out_html: Path | str,
    step_frames: int = 2,
    grid_step: float = 1.25,
    page_title: str = "Expected Points (EP) Live Play Replay",
    t3_theme: bool = False,
) -> Path:
    """Export a clean 2-panel Big Data Bowl HTML5 BLEP replay viewer (tabs or full-game film room)."""
    plays_payload = [
        _encode_play_payload(
            model=model,
            game=spec["game"],
            start_frame=int(spec["start_frame"]),
            end_frame=int(spec["end_frame"]),
            off_team_id=int(spec["off_team_id"]),
            tab_label=str(spec.get("tab", spec["title"][:42])),
            title=str(spec["title"]),
            subtitle=str(spec.get("subtitle", "")),
            step_frames=int(spec.get("step_frames", step_frames)),
            grid_step=float(spec.get("grid_step", grid_step)),
            phase_notes=spec.get("phase_notes"),
            pause_moments=spec.get("pause_moments"),
            quarter=spec.get("quarter"),
            team=str(spec.get("team", "")),
            tags=spec.get("tags"),
            shot_frame=spec.get("shot_frame"),
            shot_end_frame=spec.get("shot_end_frame"),
            shot_result=str(spec.get("shot_result", "")),
            shot_made=spec.get("shot_made"),
        )
        for spec in play_specs
    ]
    bundle = {"colors": PLAYER_PALETTE, "plays": plays_payload}

    body_css = (
        """  html, body {
    margin: 0; padding: 0; color: var(--foreground);
    font-family: var(--font-sans, "Avenir Next", "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
  }"""
        if t3_theme
        else """  :root {
    --bg: #f8fafc; --card: #ffffff; --secondary: #f1f5f9; --foreground: #0f172a;
    --muted-foreground: #64748b; --border: #e2e8f0; --primary: #2563eb; --primary-foreground: #ffffff;
  }
  body {
    margin: 0; padding: 14px 16px; background: var(--bg); color: var(--foreground);
    font-family: var(--font-sans, "Avenir Next", "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
  }"""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{page_title}</title>
<style>
  * {{ box-sizing: border-box; }}
{body_css}
  .wrap {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 10px; }}
  .masthead {{ border-top: 2px solid var(--border); padding-top: 9px; position: relative; }}
  .masthead::before {{ content: ""; position: absolute; top: -2px; left: 0; width: 76px; height: 3.5px; background: var(--primary); }}
  .hdr {{ display: flex; flex-direction: column; gap: 2px; }}
  .title {{ font-size: 16px; font-weight: 750; letter-spacing: -0.015em; }}
  .sub {{ font-size: 12px; color: var(--muted-foreground); }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .tab-btn {{
    background: var(--card); color: var(--foreground); border: 1px solid var(--border);
    border-radius: 999px; padding: 5px 12px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
  }}
  .tab-btn.active {{ background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }}
  .film-nav {{
    display: none; flex-direction: column; gap: 8px; padding: 10px 12px;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
  }}
  .film-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; }}
  .pill-grp {{ display: inline-flex; flex-wrap: wrap; gap: 4px; align-items: center; }}
  .fpill {{
    background: var(--secondary); color: var(--foreground); border: 1px solid var(--border);
    border-radius: 999px; padding: 4px 10px; font-size: 11.2px; font-weight: 600; cursor: pointer;
  }}
  .fpill.active {{ background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }}
  select.fselect {{
    background: var(--card); color: var(--foreground); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 9px; font-size: 11.6px; font-weight: 600; cursor: pointer;
  }}
  #play-select {{ flex: 1; min-width: 240px; max-width: 100%; }}
  .main {{ display: grid; grid-template-columns: 1.06fr 1fr; gap: 12px; align-items: start; }}
  @media (max-width: 820px) {{ .main {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }}
  .ctitle {{ font-size: 12.8px; font-weight: 700; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: baseline; gap: 8px; letter-spacing: -0.01em; }}
  .mono {{ font-family: var(--font-mono, ui-monospace, monospace); font-size: 11px; color: var(--muted-foreground); }}
  canvas {{ display: block; width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border); }}
  #court {{ max-width: 540px; margin: 0 auto; aspect-ratio: 540 / 486; }}
  #stack {{ aspect-ratio: 640 / 212; cursor: pointer; }}
  .court-key {{
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    margin-top: 7px; font-size: 11px; color: var(--muted-foreground);
  }}
  .cbar-wrap {{ display: flex; align-items: center; gap: 6px; }}
  .cbar {{
    width: 124px; height: 9px; border-radius: 999px; border: 1px solid var(--border);
    background: linear-gradient(90deg, #faf8f4 0%, #d8dee6 15%, #f2b5b5 30%, #ec4b4b 44%, #f7b925 56%, #21cd7e 72%, #037953 100%);
  }}
  .phase-bar {{
    margin-top: 8px; padding: 9px 12px; border-radius: 8px;
    background: var(--secondary); border: 1px solid var(--border);
    font-size: 12.2px; font-weight: 600; color: var(--foreground); min-height: 36px; line-height: 1.4;
  }}
  .phase-bar.paused {{
    background: #0f172a; border-color: #2563eb; color: #ffffff;
  }}
  .sc-wrap {{ margin-top: 10px; border-top: 1px solid var(--border); padding-top: 8px; display: flex; flex-direction: column; gap: 4px; }}
  .sc-sub {{ font-size: 11.2px; font-weight: 600; color: #475569; margin: -2px 0 6px; }}
  .sc-hdr {{
    display: grid; grid-template-columns: 120px 1fr 42px 54px 68px; gap: 6px; align-items: center;
    font-size: 9.8px; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
    color: var(--muted-foreground); padding: 0 6px 2px; white-space: nowrap;
  }}
  .sc-row {{
    display: grid; grid-template-columns: 120px 1fr 42px 54px 68px; gap: 6px; align-items: center;
    padding: 4px 6px; border-radius: 6px; border: 1px solid transparent; font-size: 11.8px;
  }}
  .sc-row.bh {{ background: rgba(255, 106, 0, 0.09); border-color: rgba(234, 88, 12, 0.35); }}
  .sc-total {{
    display: grid; grid-template-columns: 1fr 54px 68px; gap: 6px; align-items: center;
    margin-top: 3px; padding: 6px 6px 2px; border-top: 1px solid var(--border);
    font-size: 11.8px; font-weight: 750; color: var(--foreground);
  }}
  .sc-name {{ display: flex; align-items: center; gap: 5px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .ball-tag {{
    font-size: 8.6px; font-weight: 800; padding: 1px 4px; border-radius: 4px;
    background: #ffedd5; color: #c2410c; border: 1px solid #fb923c;
  }}
  .sc-track {{ height: 9px; border-radius: 999px; background: var(--secondary); overflow: hidden; }}
  .sc-fill {{ height: 100%; border-radius: 999px; }}
  .sc-val {{ font-family: var(--font-mono, ui-monospace, monospace); font-weight: 700; font-size: 11.8px; text-align: right; }}
  .sc-wt {{ font-family: var(--font-mono, ui-monospace, monospace); font-size: 11.2px; text-align: right; color: var(--muted-foreground); }}
  .sc-wt.hi {{ color: var(--foreground); font-weight: 700; }}
  .sc-contrib {{ font-family: var(--font-mono, ui-monospace, monospace); font-size: 11.8px; text-align: right; color: var(--muted-foreground); }}
  .sc-contrib.hi {{ color: var(--foreground); font-weight: 750; }}
  button.ctrl.on {{ background: var(--primary); color: var(--primary-foreground); border-color: var(--primary); }}
  .ev-list {{
    display: flex; flex-wrap: wrap; gap: 6px; max-height: 150px; overflow-y: auto; margin-top: 4px;
  }}
  .ev-chip {{
    display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--secondary); color: var(--foreground);
    font-size: 11px; font-weight: 500; cursor: pointer;
  }}
  .ev-chip.now {{ border-color: var(--primary); background: var(--primary); color: var(--primary-foreground); font-weight: 700; }}
  .controls {{
    display: flex; align-items: center; gap: 7px; padding: 9px 12px;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; font-size: 12px;
  }}
  button.ctrl {{
    background: var(--primary); color: var(--primary-foreground);
    border: none; border-radius: 6px; padding: 6px 12px; font-size: 12px; font-weight: 650; cursor: pointer;
  }}
  button.ctrl.sec {{ background: var(--secondary); color: var(--foreground); border: 1px solid var(--border); }}
  input[type=range] {{ flex: 1; accent-color: var(--primary); }}
  .sw {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="masthead">
    <div class="hdr">
      <div class="title" id="h-title"></div>
      <div class="sub" id="h-sub"></div>
    </div>
  </div>
  <div class="tabs" id="play-tabs"></div>
  <div class="film-nav" id="film-nav">
    <div class="film-row">
      <select class="fselect" id="game-filter" style="display:none;"></select>
      <div class="pill-grp" id="q-filters"></div>
      <div class="pill-grp" id="t-filters"></div>
      <select class="fselect" id="act-filter">
        <option value="ALL">All Play Types</option>
        <option value="Breakaway">Breakaway / Open Rim</option>
        <option value="PnR">Pick-and-Roll</option>
        <option value="Drive">Drive</option>
        <option value="Off-Ball">Off-Ball Screen</option>
        <option value="Closeout">Closeout</option>
        <option value="3PT">3-Pointers</option>
        <option value="2PT">2-Pointers / Rim</option>
        <option value="Make">Made Shots</option>
        <option value="Miss">Missed Shots</option>
        <option value="Turnover">Turnovers</option>
        <option value="Foul">Fouls (Shooting / Non-Shot)</option>
        <option value="Non-Shot">All Non-Shot Plays</option>
        <option value="PEAK">High Team EP (≥1.20)</option>
        <option value="STOP">Defensive Stops (No Make, Peak &lt;1.00)</option>
      </select>
      <span class="mono" id="match-count" style="margin-left:auto;"></span>
    </div>
    <div class="film-row">
      <button class="ctrl sec" id="prev-play" type="button">◀ Prev</button>
      <select class="fselect" id="play-select"></select>
      <button class="ctrl sec" id="next-play" type="button">Next ▶</button>
      <button class="ctrl sec" id="rand-play" type="button" title="Jump to a random play">Shuffle</button>
    </div>
  </div>
  <div class="main">
    <div class="card">
      <div class="ctitle"><span id="surf-lbl">Live EP Court</span><span class="mono" id="c-meta"></span></div>
      <canvas id="court" width="540" height="486"></canvas>
      <div class="court-key">
        <span><strong>Colored O</strong> Offense (size = Next-Shot Prob.) · <strong>Dark ×</strong> Defense · <strong>Dashed</strong> Pass %</span>
        <span class="cbar-wrap"><span>0.0</span><i class="cbar"></i><span>1.6+ EP</span></span>
      </div>
      <div class="phase-bar" id="phase-note"></div>
    </div>
    <div style="display:flex;flex-direction:column;gap:10px;">
      <div class="card">
        <div class="ctitle"><span>Team EP Over the Play</span><span class="mono" id="s-meta"></span></div>
        <div class="sc-sub">At each moment t: Team EP = Sum of (Individual EP × Next-Shot Probability at t)</div>
        <canvas id="stack" width="640" height="212"></canvas>
        <div class="sc-wrap">
          <div class="sc-hdr"><span>Player</span><span>Live EP</span><span style="text-align:right">EP</span><span style="text-align:right">× P(Next)</span><span style="text-align:right">= Contrib</span></div>
          <div id="scorecard"></div>
          <div class="sc-total" id="scorecard-total"></div>
        </div>
      </div>
      <div class="card">
        <div class="ctitle"><span>Key Moments &amp; Marked Actions (Click to Jump)</span><span class="mono" id="ev-count"></span></div>
        <div class="ev-list" id="ev-list"></div>
      </div>
    </div>
  </div>
  <div class="controls">
    <button class="ctrl" id="play-btn" type="button">Play</button>
    <button class="ctrl sec" id="step-back" type="button">◀</button>
    <button class="ctrl sec" id="step-fwd" type="button">▶</button>
    <input type="range" id="scrubber" min="0" max="1000" value="0">
    <button class="ctrl sec" id="pause-ev-btn" type="button" title="Toggle brief auto-pauses on key moments and marked actions (off by default)">Auto-Pause</button>
    <button class="ctrl sec" id="auto-btn" type="button" title="Automatically play next possession when finished">Auto-Next</button>
    <button class="ctrl sec" id="speed-btn" type="button" title="Playback speed">1×</button>
    <span class="mono" id="t-readout" style="min-width:102px;text-align:right"></span>
  </div>
</div>

<script>
const BUNDLE = {json.dumps(bundle)};
const COLORS = BUNDLE.colors;
const b64u8 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

let playIdx = 0;
let D = null;
let G_FULL = null, OWN = null;
let PAUSE_MAP = new Map();
let ACTION_STOPS = [];
let playT = 0.0;
let tMax = 1.0;
let playing = false;
let pauseActions = false;
let speedMult = 1.0;
let autoNext = false;
let rafId = null;
let lastRafTs = null;
let holdRemaining = 0.0;
let activeHold = null;
let endHoldPending = false;
let triggeredHolds = new Set();
let lastScoreHtml = "";
let lastTotalHtml = "";

// Film-room filter state (used when plays.length > 6)
let gFilter = "ALL";
let qFilter = "ALL";
let tFilter = "ALL";
let actFilter = "ALL";
let filteredIndices = BUNDLE.plays.map((_, i) => i);

const scrub = document.getElementById("scrubber");

// Smooth 256-entry translucent RGBA colormap LUT: ivory -> soft light gray -> rose/red -> amber -> bright green -> deep emerald (0.0 -> 1.6+ EP)
const CMAP_LUT = new Uint8ClampedArray(256 * 4);
{{
  const st = [
    [0.00, [250, 248, 244, 0]],
    [0.15, [194, 200, 209, 71]],
    [0.30, [242, 176, 176, 102]],
    [0.44, [236, 75, 75, 133]],
    [0.56, [247, 185, 37, 163]],
    [0.72, [33, 205, 126, 199]],
    [1.00, [3, 121, 83, 235]],
  ];
  for (let i = 0; i < 256; i++) {{
    const t = i / 255;
    let k = 0;
    while (k < st.length - 2 && t > st[k + 1][0]) k++;
    const u = (t - st[k][0]) / (st[k + 1][0] - st[k][0]);
    const c0 = st[k][1], c1 = st[k + 1][1];
    CMAP_LUT[i*4] = Math.round(c0[0] + u*(c1[0] - c0[0]));
    CMAP_LUT[i*4 + 1] = Math.round(c0[1] + u*(c1[1] - c0[1]));
    CMAP_LUT[i*4 + 2] = Math.round(c0[2] + u*(c1[2] - c0[2]));
    CMAP_LUT[i*4 + 3] = Math.round(c0[3] + u*(c1[3] - c0[3]));
  }}
}}
const heatCanvas = document.createElement("canvas");
const heatCtx = heatCanvas.getContext("2d");

const lerp = (a, b, u) => a + (b - a) * u;

// Smooth C1 Catmull-Rom / cubic Hermite interpolation (damped against jumps > maxJump ft)
function hermite1D(pm1, p0, p1, p2, u, maxJump) {{
  if (!isFinite(p0) || !isFinite(p1)) return isFinite(p0) ? p0 : p1;
  if (Math.abs(p1 - p0) > maxJump) return lerp(p0, p1, u);
  const okPrev = isFinite(pm1) && Math.abs(p0 - pm1) <= maxJump;
  const okNext = isFinite(p2) && Math.abs(p2 - p1) <= maxJump;
  const m0 = okPrev ? 0.5 * (p1 - pm1) : (p1 - p0);
  const m1 = okNext ? 0.5 * (p2 - p0) : (p1 - p0);
  const u2 = u * u, u3 = u2 * u;
  return (2*u3 - 3*u2 + 1)*p0 + (u3 - 2*u2 + u)*m0 + (-2*u3 + 3*u2)*p1 + (u3 - u2)*m1;
}}

function findBracket(t) {{
  const fs = D.frames;
  const n = fs.length;
  if (n <= 1 || t <= fs[0].t) return {{ i0: 0, i1: 0, u: 0 }};
  if (t >= fs[n - 1].t) return {{ i0: n - 1, i1: n - 1, u: 0 }};
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {{
    const mid = (lo + hi) >> 1;
    if (fs[mid].t <= t) lo = mid; else hi = mid;
  }}
  const dt = fs[hi].t - fs[lo].t;
  const u = dt > 1e-6 ? Math.max(0, Math.min(1, (t - fs[lo].t) / dt)) : 0;
  return {{ i0: lo, i1: hi, u }};
}}

function sampleBallAt(t) {{
  const fs = D.frames;
  const {{ i0, i1, u }} = findBracket(t);
  const fm1 = fs[Math.max(0, i0 - 1)];
  const f0 = fs[i0], f1 = fs[i1];
  const fp2 = fs[Math.min(fs.length - 1, i1 + 1)];
  return {{
    xy: [
      hermite1D(fm1.ball_xy[0], f0.ball_xy[0], f1.ball_xy[0], fp2.ball_xy[0], u, 16.0),
      hermite1D(fm1.ball_xy[1], f0.ball_xy[1], f1.ball_xy[1], fp2.ball_xy[1], u, 16.0),
    ],
    z: Math.max(0.4, hermite1D(fm1.ball_z || 4, f0.ball_z || 4, f1.ball_z || 4, fp2.ball_z || 4, u, 12.0)),
  }};
}}

function interpState(t) {{
  const fs = D.frames;
  const {{ i0, i1, u }} = findBracket(t);
  const fm1 = fs[Math.max(0, i0 - 1)];
  const f0 = fs[i0], f1 = fs[i1];
  const fp2 = fs[Math.min(fs.length - 1, i1 + 1)];

  const hasShot = (D.shot_t !== null && D.shot_t !== undefined);
  const inFlight = hasShot && (t > D.shot_t + 0.005);
  const arrived = inFlight && (
    (D.shot_end_t !== null && D.shot_end_t !== undefined && t >= D.shot_end_t - 0.01) ||
    (f0.sh === 2)
  );
  const sh = !inFlight ? 0 : (arrived ? 2 : 1);

  // Build ID lookup maps for smooth player tracking without swaps
  const mapIds = (arr) => {{
    const m = new Map();
    if (arr) for (let j = 0; j < arr.length; j++) m.set(arr[j], j);
    return m;
  }};
  const offM1 = mapIds(fm1.off_ids), off1 = mapIds(f1.off_ids), off2 = mapIds(fp2.off_ids);
  const off_xy = [], off_xpts = [], pass_prob = [];
  for (let k = 0; k < f0.off_xy.length; k++) {{
    const pid = f0.off_ids[k];
    const j1 = off1.has(pid) ? off1.get(pid) : k;
    const jm1 = offM1.has(pid) ? offM1.get(pid) : k;
    const jp2 = off2.has(pid) ? off2.get(pid) : j1;
    const p0 = f0.off_xy[k];
    const p1 = (j1 < f1.off_xy.length) ? f1.off_xy[j1] : p0;
    const pm1 = (jm1 < fm1.off_xy.length) ? fm1.off_xy[jm1] : p0;
    const pp2 = (jp2 < fp2.off_xy.length) ? fp2.off_xy[jp2] : p1;
    off_xy.push([
      hermite1D(pm1[0], p0[0], p1[0], pp2[0], u, 7.5),
      hermite1D(pm1[1], p0[1], p1[1], pp2[1], u, 7.5),
    ]);
    const xv0 = f0.off_xpts[k];
    const xv1 = (!inFlight && j1 < f1.off_xpts.length) ? f1.off_xpts[j1] : xv0;
    off_xpts.push(lerp(xv0, xv1, inFlight ? 0 : u));
    const pp0 = f0.pass_prob ? f0.pass_prob[k] : 1.0;
    const pp1 = (!inFlight && f1.pass_prob && j1 < f1.pass_prob.length) ? f1.pass_prob[j1] : pp0;
    pass_prob.push(lerp(pp0, pp1, inFlight ? 0 : u));
  }}

  const defM1 = mapIds(fm1.def_ids), def1 = mapIds(f1.def_ids), def2 = mapIds(fp2.def_ids);
  const def_xy = [], def_vxy = [];
  for (let k = 0; k < f0.def_xy.length; k++) {{
    const did = f0.def_ids ? f0.def_ids[k] : k;
    const j1 = (f1.def_ids && def1.has(did)) ? def1.get(did) : k;
    const jm1 = (fm1.def_ids && defM1.has(did)) ? defM1.get(did) : k;
    const jp2 = (fp2.def_ids && def2.has(did)) ? def2.get(did) : j1;
    const p0 = f0.def_xy[k];
    const p1 = (j1 < f1.def_xy.length) ? f1.def_xy[j1] : p0;
    const pm1 = (jm1 < fm1.def_xy.length) ? fm1.def_xy[jm1] : p0;
    const pp2 = (jp2 < fp2.def_xy.length) ? fp2.def_xy[jp2] : p1;
    def_xy.push([
      hermite1D(pm1[0], p0[0], p1[0], pp2[0], u, 7.5),
      hermite1D(pm1[1], p0[1], p1[1], pp2[1], u, 7.5),
    ]);
    const v0 = f0.def_vxy[k], v1 = (j1 < f1.def_vxy.length) ? f1.def_vxy[j1] : v0;
    def_vxy.push([lerp(v0[0], v1[0], u), lerp(v0[1], v1[1], u)]);
  }}

  const ball = sampleBallAt(t);
  // Freeze live points metrics cleanly once the shot is in the air!
  const uPts = inFlight ? 0.0 : u;
  const p_xpts = f0.p_xpts.map((v, k) => lerp(v, f1.p_xpts[k], uPts));
  const p_shares = f0.p_shares.map((v, k) => lerp(v, f1.p_shares[k], uPts));
  const p_areas = f0.p_areas.map((v, k) => lerp(v, f1.p_areas[k], uPts));
  const court_blep = lerp(f0.court_blep, f1.court_blep, uPts);
  const team_max = lerp(f0.team_max, f1.team_max, uPts);

  const gi0 = (f0.gi !== undefined ? f0.gi : i0);
  const gi1 = (f1.gi !== undefined ? f1.gi : i1);
  const nearIdx = (u < 0.5) ? i0 : i1;
  const bh_idx = inFlight ? -1 : (u < 0.5 ? f0.bh_idx : (f1.sh === 0 ? f1.bh_idx : f0.bh_idx));

  return {{
    t,
    i0, i1, u, nearIdx,
    gi0, gi1,
    sh, inFlight, arrived,
    sc: lerp(f0.sc, f1.sc, u),
    bh_idx,
    off_xy, off_ids: f0.off_ids, off_slots: f0.off_slots,
    off_occ: (u < 0.5 ? f0.off_occ : f1.off_occ),
    off_xpts, pass_prob,
    def_xy, def_vxy,
    ball_xy: ball.xy, ball_z: ball.z,
    p_xpts, p_shares, p_areas, court_blep, team_max,
  }};
}}

function drawArrow(ctx, x0, y0, x1, y1, color, lw) {{
  const dx = x1 - x0, dy = y1 - y0, len = Math.hypot(dx, dy);
  if (len < 3.0) return;
  const ang = Math.atan2(dy, dx), hl = 5.8;
  ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - hl * Math.cos(ang - 0.45), y1 - hl * Math.sin(ang - 0.45));
  ctx.lineTo(x1 - hl * Math.cos(ang + 0.45), y1 - hl * Math.sin(ang + 0.45));
  ctx.closePath(); ctx.fill();
}}

function activeCuratedPause(t) {{
  if (activeHold && activeHold.isCurated && Math.abs(activeHold.t - t) <= 0.08) return activeHold.pm;
  if (!playing) {{
    for (const pm of PAUSE_MAP.values()) {{
      if (Math.abs(pm.t - t) <= 0.04) return pm;
    }}
  }}
  return null;
}}

function drawCourt(f) {{
  const c = document.getElementById("court"), ctx = c.getContext("2d");
  const W = c.width, H = c.height, pad = 10;
  const xMin = -45.93, xMax = 0.0, yMin = -24.61, yMax = 24.61;
  const tx = (y) => pad + ((y - yMin) / (yMax - yMin)) * (W - 2*pad);
  const ty = (x) => H - pad - ((x - xMin) / (xMax - xMin)) * (H - 2*pad);
  const pm = activeCuratedPause(f.t);
  const inFlight = f.inFlight;

  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#faf8f4";
  ctx.fillRect(tx(yMin), ty(xMax), tx(yMax)-tx(yMin), ty(xMin)-ty(xMax));
  ctx.fillStyle = "#efebe2";
  ctx.fillRect(tx(-8.04), ty(-26.90), tx(8.04)-tx(-8.04), ty(-45.93)-ty(-26.90));

  // Smoothly blended 60 FPS BLEP heatmap + Voronoi dividers ONLY while live (STOPPED when shot is in the air!)
  if (!inFlight) {{
    const ny = D.ny, nx = D.nx, stride = ny * nx;
    const base0 = f.gi0 * stride, base1 = f.gi1 * stride;
    const u = f.u;
    if (heatCanvas.width !== ny || heatCanvas.height !== nx) {{
      heatCanvas.width = ny; heatCanvas.height = nx;
    }}
    const imgData = heatCtx.createImageData(ny, nx);
    const scaleToLut = D.grid_scale / 1.60;
    for (let j = 0; j < ny; j++) {{
      for (let i = 0; i < nx; i++) {{
        const off = j * nx + i;
        const gVal = (base0 === base1) ? G_FULL[base0 + off] : (G_FULL[base0 + off] * (1 - u) + G_FULL[base1 + off] * u);
        const lutIdx = Math.min(255, Math.round(gVal * scaleToLut));
        const p = ((nx - 1 - i) * ny + j) * 4;
        imgData.data[p] = CMAP_LUT[lutIdx * 4];
        imgData.data[p + 1] = CMAP_LUT[lutIdx * 4 + 1];
        imgData.data[p + 2] = CMAP_LUT[lutIdx * 4 + 2];
        imgData.data[p + 3] = CMAP_LUT[lutIdx * 4 + 3];
      }}
    }}
    heatCtx.putImageData(imgData, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    const dyHalf = ny > 1 ? (D.ys[1] - D.ys[0]) * 0.5 : 0.0;
    const dxHalf = nx > 1 ? (D.xs[1] - D.xs[0]) * 0.5 : 0.0;
    ctx.drawImage(
      heatCanvas,
      tx(D.ys[0] - dyHalf),
      ty(D.xs[nx - 1] + dxHalf),
      tx(D.ys[ny - 1] + dyHalf) - tx(D.ys[0] - dyHalf),
      ty(D.xs[0] - dxHalf) - ty(D.xs[nx - 1] + dxHalf)
    );
    ctx.restore();

    if (OWN) {{
      const baseOwn = (u < 0.5 ? f.gi0 : f.gi1) * stride;
      const cw = (W - 2*pad) / Math.max(ny - 1, 1);
      const ch = (H - 2*pad) / Math.max(nx - 1, 1);
      ctx.save();
      ctx.setLineDash([2.5, 3]);
      ctx.strokeStyle = "rgba(100,116,139,0.44)"; ctx.lineWidth = 0.95;
      ctx.beginPath();
      for (let j = 0; j < ny - 1; j++) {{
        for (let i = 0; i < nx - 1; i++) {{
          const o = OWN[baseOwn + j * nx + i];
          if (o === 255) continue;
          const ox = tx(D.ys[j]), oy = ty(D.xs[i]);
          const oR = OWN[baseOwn + (j + 1) * nx + i];
          if (oR !== 255 && oR !== o) {{
            const mx = (ox + tx(D.ys[j+1])) / 2;
            ctx.moveTo(mx, oy - ch/2); ctx.lineTo(mx, oy + ch/2);
          }}
          const oU = OWN[baseOwn + j * nx + (i + 1)];
          if (oU !== 255 && oU !== o) {{
            const my = (oy + ty(D.xs[i+1])) / 2;
            ctx.moveTo(ox - cw/2, my); ctx.lineTo(ox + cw/2, my);
          }}
        }}
      }}
      ctx.stroke();
      ctx.restore();
    }}
  }}

  // Crisp architectural FIBA court lines
  ctx.strokeStyle = "rgba(71,85,105,0.82)"; ctx.lineWidth = 1.45;
  ctx.strokeRect(tx(yMin), ty(xMax), tx(yMax)-tx(yMin), ty(xMin)-ty(xMax));
  ctx.strokeRect(tx(-8.04), ty(-26.90), tx(8.04)-tx(-8.04), ty(-45.93)-ty(-26.90));
  ctx.beginPath();
  ctx.arc(tx(0), ty(-26.90), (5.91/(yMax-yMin))*(W-2*pad), 0, Math.PI*2); ctx.stroke();
  ctx.beginPath();
  ctx.arc(tx(0), ty(-40.75), (4.10/(yMax-yMin))*(W-2*pad), Math.PI, 0); ctx.stroke();
  // Exact FIBA 3-point line: straight sides |y|=21.65 join r=22.15 arc cleanly at x = -40.75 + sqrt(22.15^2 - 21.65^2) = -36.07
  const x3Join = -40.75 + Math.sqrt(22.15*22.15 - 21.65*21.65);
  ctx.beginPath();
  ctx.moveTo(tx(-21.65), ty(-45.93)); ctx.lineTo(tx(-21.65), ty(x3Join));
  for (let y = -21.65; y <= 21.65; y += 0.35) {{
    ctx.lineTo(tx(y), ty(-40.75 + Math.sqrt(Math.max(0, 22.15*22.15 - y*y))));
  }}
  ctx.lineTo(tx(21.65), ty(x3Join)); ctx.lineTo(tx(21.65), ty(-45.93)); ctx.stroke();
  ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 2.6;
  ctx.beginPath(); ctx.moveTo(tx(-3.0), ty(-42.0)); ctx.lineTo(tx(3.0), ty(-42.0)); ctx.stroke();

  // Hoop highlight on shot arrival (emerald ring for make, crimson ring for miss)
  if (f.sh === 2 && D.shot_made !== null && D.shot_made !== undefined) {{
    const hx = tx(0), hy = ty(-40.75);
    const resCol = D.shot_made ? "#059669" : "#dc2626";
    ctx.save();
    ctx.fillStyle = D.shot_made ? "rgba(5,150,105,0.22)" : "rgba(220,38,38,0.18)";
    ctx.beginPath(); ctx.arc(hx, hy, 14.5, 0, Math.PI*2); ctx.fill();
    ctx.strokeStyle = resCol; ctx.lineWidth = 3.2;
    ctx.beginPath(); ctx.arc(hx, hy, 8.2, 0, Math.PI*2); ctx.stroke();
    ctx.restore();
  }}
  ctx.strokeStyle = "#ea580c"; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.arc(tx(0), ty(-40.75), 5.2, 0, Math.PI*2); ctx.stroke();

  // Pass-lane lines & completion % to EVERY frontcourt teammate (hidden during shot flight)
  if (!inFlight && f.bh_idx >= 0 && f.bh_idx < f.off_xy.length) {{
    const [bx0, by0] = f.off_xy[f.bh_idx];
    const passPills = [];
    for (let k = 0; k < f.off_xy.length; k++) {{
      if (k === f.bh_idx) continue;
      const [ox, oy] = f.off_xy[k];
      const xv = f.off_xpts[k], pp = f.pass_prob ? f.pass_prob[k] : 1.0;
      if (ox > 0.5 || bx0 > 0.5) continue;
      const isHot = (xv >= 1.05 && pp >= 0.72);
      const isRisky = (pp < 0.72);
      const x0 = tx(by0), y0 = ty(bx0), x1 = tx(oy), y1 = ty(ox);
      ctx.save();
      ctx.setLineDash(isRisky ? [2.5, 3.5] : [4, 4]);
      ctx.strokeStyle = isHot ? "rgba(217,119,6,0.84)" : (isRisky ? "rgba(220,38,38,0.62)" : "rgba(59,130,246,0.46)");
      ctx.lineWidth = isHot ? 2.1 : (isRisky ? 1.45 : 1.25);
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.restore();
      const mx = x0 + 0.55 * (x1 - x0), my = y0 + 0.55 * (y1 - y0);
      passPills.push({{
        mx, my,
        lbl: `${{Math.round(pp * 100)}}%`,
        edge: isHot ? "#d97706" : (isRisky ? "#ef4444" : "#94a3b8"),
        fg: isHot ? "#9a3412" : (isRisky ? "#b91c1c" : "#334155"),
      }});
    }}
    // Lightweight repulsion so none of the 4 pass-probability pills overlap
    for (let it = 0; it < 8; it++) {{
      for (let i = 0; i < passPills.length; i++) {{
        for (let j = i + 1; j < passPills.length; j++) {{
          const dx = passPills[j].mx - passPills[i].mx;
          const dy = passPills[j].my - passPills[i].my;
          if (Math.abs(dx) < 34 && Math.abs(dy) < 15) {{
            const push = (15 - Math.abs(dy)) * 0.45 * (dy >= 0 ? 1 : -1);
            passPills[i].my -= push;
            passPills[j].my += push;
          }}
        }}
      }}
    }}
    ctx.font = "700 8.8px 'Avenir Next', ui-monospace, sans-serif"; ctx.textAlign = "center";
    for (const pl of passPills) {{
      const px = Math.max(22, Math.min(W - 22, pl.mx));
      const py = Math.max(14, Math.min(H - 14, pl.my));
      ctx.fillStyle = "rgba(255,255,255,0.93)";
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(px - 15.5, py - 6.8, 31, 13, 3.5) : ctx.rect(px - 15.5, py - 6.8, 31, 13);
      ctx.fill();
      ctx.strokeStyle = pl.edge; ctx.lineWidth = 0.9; ctx.stroke();
      ctx.fillStyle = pl.fg;
      ctx.fillText(pl.lbl, px, py + 2.8);
    }}
  }}

  // Defenders: dark charcoal X tokens + smooth velocity arrows
  for (let k = 0; k < f.def_xy.length; k++) {{
    const [dx, dy] = f.def_xy[k], [vx, vy] = f.def_vxy[k];
    const px = tx(dy), py = ty(dx);
    drawArrow(ctx, px, py, tx(dy + 0.36*vy), ty(dx + 0.36*vx), "#334155", 1.7);
    ctx.fillStyle = "rgba(15,23,42,0.14)";
    ctx.beginPath(); ctx.arc(px + 1.5, py + 1.8, 6.8, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#1e293b"; ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.7;
    ctx.beginPath(); ctx.arc(px, py, 6.6, 0, Math.PI*2); ctx.fill(); ctx.stroke();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.65;
    ctx.beginPath();
    ctx.moveTo(px - 2.7, py - 2.7); ctx.lineTo(px + 2.7, py + 2.7);
    ctx.moveTo(px + 2.7, py - 2.7); ctx.lineTo(px - 2.7, py + 2.7);
    ctx.stroke();
  }}

  // Color-matched offense tokens (radius scales smoothly with live shot share!) + crisp tags
  ctx.font = "700 11.2px 'Avenir Next', -apple-system, sans-serif"; ctx.textAlign = "center";
  for (let k = 0; k < f.off_xy.length; k++) {{
    const [ox, oy] = f.off_xy[k];
    const pid = f.off_ids[k];
    const slot = f.off_slots[k];
    const col = COLORS[slot];
    const isOcc = Boolean(f.off_occ && f.off_occ[k]);
    const wt = Math.max(0, Math.min(1, ((f.p_areas && f.p_areas[slot]) || 0) / 100.0));
    const rOut = Math.sqrt(38.0 + 132.0 * wt);
    const rIn = Math.max(4.2, rOut - 2.0);
    const px = tx(oy), py = ty(ox);
    ctx.save();
    if (isOcc) ctx.globalAlpha = 0.56;
    if (pm && pm.highlight_pid === pid) {{
      ctx.save(); ctx.setLineDash([4, 3]); ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.arc(px, py, rOut + 5.8, 0, Math.PI*2); ctx.stroke(); ctx.restore();
    }}
    if (!inFlight && k === f.bh_idx) {{
      ctx.strokeStyle = "#ff6a00"; ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.arc(px, py, rOut + 3.0, 0, Math.PI*2); ctx.stroke();
    }}
    ctx.fillStyle = "rgba(15,23,42,0.14)";
    ctx.beginPath(); ctx.arc(px + 1.5, py + 1.8, rOut, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.0;
    if (isOcc) ctx.setLineDash([3, 2]);
    ctx.beginPath(); ctx.arc(px, py, rOut, 0, Math.PI*2); ctx.fill(); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(px, py, rIn, 0, Math.PI*2); ctx.fill();
    if (ox <= 0.5) {{
      const baseNm = D.id_to_last[pid] || "";
      const lbl = isOcc ? `${{baseNm}} (est)` : (inFlight ? baseNm : `${{baseNm}} ${{f.off_xpts[k].toFixed(2)}}`);
      const tw = ctx.measureText(lbl).width + 12;
      const cx = Math.max(tw/2 + 6, Math.min(W - tw/2 - 6, px));
      const cy = py < 40 ? py + rOut + 16 : py - rOut - 6;
      ctx.fillStyle = "rgba(255,255,255,0.96)";
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(cx - tw/2, cy - 12.5, tw, 16.5, 4.5) : ctx.rect(cx - tw/2, cy - 12.5, tw, 16.5);
      ctx.fill();
      ctx.strokeStyle = col; ctx.lineWidth = 1.45;
      if (isOcc) ctx.setLineDash([3, 2]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#0f172a";
      ctx.fillText(lbl, cx, cy);
    }}
    ctx.restore();
  }}

  // Silky dense 24-segment spline trail + altitude-scaled orange basketball
  if (f.t > 0.02) {{
    const trailSec = inFlight ? 1.15 : 0.48;
    const tStart = Math.max(0, f.t - trailSec);
    const nSeg = inFlight ? 24 : 14;
    let prev = sampleBallAt(tStart).xy;
    for (let s = 1; s <= nSeg; s++) {{
      const ts = tStart + (f.t - tStart) * (s / nSeg);
      const cur = sampleBallAt(ts).xy;
      if (isFinite(prev[0]) && isFinite(cur[0]) && prev[0] <= 1.2 && cur[0] <= 1.2) {{
        const a = (inFlight ? 0.24 : 0.16) + 0.72 * (s / nSeg);
        ctx.strokeStyle = `rgba(255,106,0,${{a.toFixed(2)}})`;
        ctx.lineWidth = inFlight ? 3.3 : 2.6;
        ctx.lineCap = "round";
        ctx.beginPath(); ctx.moveTo(tx(prev[1]), ty(prev[0])); ctx.lineTo(tx(cur[1]), ty(cur[0])); ctx.stroke();
      }}
      prev = cur;
    }}
  }}
  if (isFinite(f.ball_xy[0]) && f.ball_xy[0] <= 1.2) {{
    const bx = tx(f.ball_xy[1]), by = ty(f.ball_xy[0]);
    const zBoost = 1.0 + 0.032 * Math.max(0, Math.min(11, (f.ball_z || 4.0) - 4.0));
    const r = (inFlight ? 8.0 : 7.2) * zBoost;
    ctx.fillStyle = "rgba(15,23,42,0.18)";
    ctx.beginPath(); ctx.arc(bx + 1.8, by + 2.2, r + 2.2, 0, Math.PI*2); ctx.fill();
    ctx.fillStyle = "#ffffff"; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.1;
    ctx.beginPath(); ctx.arc(bx, by, r + 2.5, 0, Math.PI*2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#ff6a00"; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.arc(bx, by, r, 0, Math.PI*2); ctx.fill(); ctx.stroke();
    ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1.05;
    ctx.beginPath();
    ctx.moveTo(bx - r + 1, by); ctx.lineTo(bx + r - 1, by);
    ctx.moveTo(bx, by - r + 1); ctx.lineTo(bx, by + r - 1);
    ctx.moveTo(bx - r * 0.42, by - r * 0.80); ctx.quadraticCurveTo(bx - r * 0.68, by, bx - r * 0.42, by + r * 0.80);
    ctx.moveTo(bx + r * 0.42, by - r * 0.80); ctx.quadraticCurveTo(bx + r * 0.68, by, bx + r * 0.42, by + r * 0.80);
    ctx.stroke();
  }}

  // Shot-outcome pill right above the hoop on arrival, or non-shot terminal pill (Turnover / Foul) at play end
  if (f.sh === 2 && D.shot_result) {{
    const hx = tx(0), hy = ty(-40.75) - 24;
    const isMake = Boolean(D.shot_made);
    const isFoul = D.shot_result.includes("FOUL");
    const badge = (isMake ? "✓ " : (isFoul ? "● " : "✕ ")) + D.shot_result;
    ctx.save();
    ctx.font = "800 12px 'Avenir Next', -apple-system, sans-serif";
    ctx.textAlign = "center";
    const bw = ctx.measureText(badge).width + 18;
    ctx.fillStyle = isMake ? "#059669" : (isFoul ? "#d97706" : "#dc2626");
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(hx - bw/2, hy - 14, bw, 22, 6) : ctx.rect(hx - bw/2, hy - 14, bw, 22);
    ctx.fill();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(badge, hx, hy + 1);
    ctx.restore();
  }} else if ((D.shot_t === null || D.shot_t === undefined) && D.shot_result && f.t >= tMax - 0.35) {{
    const hx = W / 2, hy = 30;
    const isTov = D.shot_result.includes("TURNOVER");
    const isFoul = D.shot_result.includes("FOUL");
    const badge = (isTov ? "✕ " : "● ") + D.shot_result;
    ctx.save();
    ctx.font = "800 12px 'Avenir Next', -apple-system, sans-serif";
    ctx.textAlign = "center";
    const bw = ctx.measureText(badge).width + 20;
    ctx.fillStyle = isTov ? "#dc2626" : (isFoul ? "#d97706" : "#334155");
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(hx - bw/2, hy - 14, bw, 22, 6) : ctx.rect(hx - bw/2, hy - 14, bw, 22);
    ctx.fill();
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6; ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(badge, hx, hy + 1);
    ctx.restore();
  }}
}}

function drawCharts(f) {{
  const pl = 40, pr = 14, pt = 16, pb = 26;
  const pm = activeCuratedPause(f.t);
  const hasShot = (D.shot_t !== null && D.shot_t !== undefined);
  const tPts = (hasShot && f.inFlight) ? D.shot_t : f.t;

  // Clean Stacked Learned Shot-Target Team EP chart
  const cs = document.getElementById("stack"), ctxs = cs.getContext("2d");
  const Ws = cs.width, Hs = cs.height;
  ctxs.fillStyle = "#ffffff"; ctxs.fillRect(0, 0, Ws, Hs);
  const yMaxS = Math.max(1.60, Math.max(...D.frames.map(fr => fr.court_blep)) * 1.18);
  const sxs = (t) => pl + (t / tMax) * (Ws - pl - pr);
  const sys = (v) => Hs - pb - (Math.min(v, yMaxS) / yMaxS) * (Hs - pt - pb);
  ctxs.save();
  ctxs.setLineDash([4, 4]); ctxs.strokeStyle = "#e2e8f0"; ctxs.lineWidth = 1.2;
  for (const g of [0.4, 0.8, 1.2, 1.6]) {{
    if (g > yMaxS) continue;
    ctxs.beginPath(); ctxs.moveTo(pl, sys(g)); ctxs.lineTo(Ws-pr, sys(g)); ctxs.stroke();
    ctxs.fillStyle = "#64748b"; ctxs.font = "600 11.5px 'Avenir Next', ui-monospace, sans-serif"; ctxs.textAlign = "right";
    ctxs.fillText(g.toFixed(1), pl - 7, sys(g) + 4);
  }}
  ctxs.restore();
  ctxs.strokeStyle = "#cbd5e1"; ctxs.lineWidth = 1.2;
  ctxs.beginPath(); ctxs.moveTo(pl, Hs - pb); ctxs.lineTo(Ws - pr, Hs - pb); ctxs.stroke();
  ctxs.fillStyle = "#64748b"; ctxs.font = "600 10.5px 'Avenir Next', ui-monospace, sans-serif"; ctxs.textAlign = "center";
  const tStep = tMax > 10 ? 3 : (tMax > 7 ? 2 : 1);
  for (let tv = 0; tv <= tMax + 0.01; tv += tStep) {{
    ctxs.fillText(`${{tv.toFixed(0)}}s`, sxs(tv), Hs - 7);
  }}
  const liveFrames = D.frames.filter(fr => (fr.sh || 0) === 0);
  const drawF = liveFrames.length ? liveFrames : D.frames;
  const cumPrev = drawF.map(() => 0);
  for (let k = 0; k < 5; k++) {{
    const cumNext = drawF.map((fr, i) => cumPrev[i] + fr.p_shares[k]);
    ctxs.fillStyle = COLORS[k] + "cc";
    ctxs.beginPath();
    for (let i = 0; i < drawF.length; i++) {{
      const x = sxs(drawF[i].t), y = sys(cumNext[i]);
      if (i === 0) ctxs.moveTo(x, y); else ctxs.lineTo(x, y);
    }}
    for (let i = drawF.length - 1; i >= 0; i--) ctxs.lineTo(sxs(drawF[i].t), sys(cumPrev[i]));
    ctxs.closePath(); ctxs.fill();
    ctxs.strokeStyle = "#ffffff"; ctxs.lineWidth = 1.0; ctxs.stroke();
    for (let i = 0; i < drawF.length; i++) cumPrev[i] = cumNext[i];
  }}
  ctxs.strokeStyle = "#0f172a"; ctxs.lineWidth = 2.9;
  ctxs.beginPath();
  for (let i = 0; i < drawF.length; i++) {{
    const x = sxs(drawF[i].t), y = sys(drawF[i].court_blep);
    if (i === 0) ctxs.moveTo(x, y); else ctxs.lineTo(x, y);
  }}
  ctxs.stroke();

  // Shaded shot-flight region + crisp SHOT release marker (points animation STOPS here!)
  if (hasShot && D.shot_t < tMax - 0.05) {{
    const sxShot = sxs(D.shot_t);
    ctxs.fillStyle = "rgba(148,163,184,0.13)";
    ctxs.fillRect(sxShot, pt, Ws - pr - sxShot, Hs - pb - pt);
    ctxs.save();
    ctxs.setLineDash([4, 3]); ctxs.strokeStyle = "#ea580c"; ctxs.lineWidth = 1.5;
    ctxs.beginPath(); ctxs.moveTo(sxShot, pt); ctxs.lineTo(sxShot, Hs - pb); ctxs.stroke();
    ctxs.restore();
    ctxs.fillStyle = "#ea580c";
    ctxs.font = "800 9px 'Avenir Next', sans-serif"; ctxs.textAlign = "center";
    ctxs.fillRect(sxShot - 16, pt, 32, 13);
    ctxs.fillStyle = "#ffffff";
    ctxs.fillText("SHOT", sxShot, pt + 9.5);
    if (Ws - pr - sxShot > 62) {{
      ctxs.fillStyle = "#64748b";
      ctxs.font = "600 9px 'Avenir Next', sans-serif";
      ctxs.fillText("Shot Flight", (sxShot + Ws - pr) / 2, Hs - pb - 6);
    }}
  }}
  (D.pauses || []).forEach((p) => {{
    const px = sxs(p.t), active = (pm && pm.badge === p.badge);
    ctxs.strokeStyle = active ? "#2563eb" : "#cbd5e1"; ctxs.lineWidth = active ? 1.8 : 1.0;
    ctxs.beginPath(); ctxs.moveTo(px, pt); ctxs.lineTo(px, Hs - pb); ctxs.stroke();
    ctxs.fillStyle = active ? "#2563eb" : "#475569";
    ctxs.beginPath(); ctxs.arc(px, pt + 5, 8.5, 0, Math.PI * 2); ctxs.fill();
    ctxs.fillStyle = "#ffffff"; ctxs.font = "700 10px 'Avenir Next', sans-serif"; ctxs.textAlign = "center";
    ctxs.fillText(p.badge, px, pt + 8.5);
  }});
  // Orange points cursor STOPS cleanly at shot release (tPts = min(t, shot_t))!
  ctxs.strokeStyle = "#ff6a00"; ctxs.lineWidth = 2.1;
  ctxs.beginPath(); ctxs.moveTo(sxs(tPts), pt); ctxs.lineTo(sxs(tPts), Hs - pb); ctxs.stroke();
  ctxs.fillStyle = "#0f172a"; ctxs.strokeStyle = "#ffffff"; ctxs.lineWidth = 2.0;
  ctxs.beginPath(); ctxs.arc(sxs(tPts), sys(f.court_blep), 5.6, 0, Math.PI*2); ctxs.fill(); ctxs.stroke();

  // Live 5-Player EP Scorecard showing explicit BLEP x Shot Share = Contribution (frozen cleanly at shot release)
  const bhSlot = (!f.inFlight && f.bh_idx >= 0 && f.bh_idx < f.off_slots.length) ? f.off_slots[f.bh_idx] : -1;
  const maxBar = Math.max(1.65, ...D.frames.map(fr => fr.team_max));
  const scHtml = D.players.map((p, k) => {{
    const v = f.p_xpts[k], wt = f.p_areas[k], sh = f.p_shares[k];
    const pct = Math.min(100, Math.max(2, (v / maxBar) * 100));
    const isBh = (k === bhSlot);
    const isHi = wt >= 20;
    return `<div class="sc-row${{isBh ? " bh" : ""}}">
      <span class="sc-name"><i class="sw" style="background:${{COLORS[k]}}"></i>${{p}}${{isBh ? '<span class="ball-tag">BALL</span>' : ""}}</span>
      <span class="sc-track"><span class="sc-fill" style="display:block;width:${{pct.toFixed(1)}}%;background:${{COLORS[k]}}"></span></span>
      <span class="sc-val">${{v.toFixed(2)}}</span>
      <span class="sc-wt${{isHi ? " hi" : ""}}">× ${{wt.toFixed(0)}}%</span>
      <span class="sc-contrib${{isHi ? " hi" : ""}}">= ${{sh.toFixed(2)}}</span>
    </div>`;
  }}).join("");
  if (scHtml !== lastScoreHtml) {{
    document.getElementById("scorecard").innerHTML = scHtml;
    lastScoreHtml = scHtml;
  }}
  const totLbl = f.inFlight
    ? `Team EP at release (t = ${{tPts.toFixed(2)}}s · Σ EP × P(Next))`
    : `Team EP at t = ${{tPts.toFixed(2)}}s  (Σ EP × Next-Shot Prob.)`;
  const totHtml = `<span>${{totLbl}}</span><span class="sc-wt" style="font-weight:700">100%</span><span class="sc-val">= ${{f.court_blep.toFixed(2)}}</span>`;
  if (totHtml !== lastTotalHtml) {{
    document.getElementById("scorecard-total").innerHTML = totHtml;
    lastTotalHtml = totHtml;
  }}

  // Readouts & active banner
  const shTag = (f.sh === 2 && D.shot_result) ? `${{D.shot_made ? "✓" : "✕"}} ${{D.shot_result}} · ` : (f.sh === 1 ? "SHOT IN FLIGHT · " : "");
  document.getElementById("surf-lbl").textContent = f.inFlight ? "Live Court (Shot in Flight)" : "Live EP Court";
  document.getElementById("c-meta").textContent = `${{pm ? "KEY MOMENT " + pm.badge + " · " : shTag}}t=${{f.t.toFixed(2)}}s · SC ${{f.sc.toFixed(1)}}s`;
  document.getElementById("s-meta").textContent = f.inFlight
    ? `Frozen at Shot Release · Team EP = ${{f.court_blep.toFixed(2)}}`
    : `Team EP = ${{f.court_blep.toFixed(2)}}`;
  document.getElementById("t-readout").textContent = `t = ${{f.t.toFixed(2)}}s / ${{tMax.toFixed(2)}}s`;

  const occNames = [];
  if (f.off_occ) {{
    for (let k = 0; k < f.off_occ.length; k++) {{
      if (f.off_occ[k]) occNames.push(D.id_to_last[f.off_ids[k]] || "player");
    }}
  }}
  const occNote = occNames.length ? `  [SkillCorner camera-extrapolated: ${{occNames.join(", ")}} dashed (predError ≥ 3 ft)]` : "";

  const pBar = document.getElementById("phase-note");
  if (pm) {{
    pBar.classList.add("paused");
    pBar.textContent = `KEY MOMENT ${{pm.badge}} | ${{pm.heading}}: ${{pm.caption}}`;
  }} else if (activeHold && !activeHold.isCurated && Math.abs(activeHold.t - f.t) <= 0.12) {{
    pBar.classList.add("paused");
    pBar.textContent = `PAUSED ON ACTION | ${{activeHold.label}}  ·  Team EP = ${{f.court_blep.toFixed(2)}}  ·  Best option = ${{f.team_max.toFixed(2)}}`;
  }} else if (f.sh === 2 && D.shot_result) {{
    pBar.classList.add("paused");
    pBar.textContent = `${{D.shot_made ? "✓ MADE" : "✕ MISSED"}} (${{D.shot_result}})  |  Shot-release Team EP = ${{f.court_blep.toFixed(2)}}  ·  Best option = ${{f.team_max.toFixed(2)}}`;
  }} else if (f.sh === 1) {{
    pBar.classList.remove("paused");
    pBar.textContent = `Shot in flight (3D ball height ${{f.ball_z.toFixed(1)}} ft)  ·  Points frozen at release (Team EP = ${{f.court_blep.toFixed(2)}})${{occNote}}`;
  }} else {{
    pBar.classList.remove("paused");
    let note = "";
    for (const [ptT, txt] of D.phase_notes) {{
      if (f.t >= ptT - 1e-6) note = txt;
    }}
    pBar.textContent = (note || `Team EP = ${{f.court_blep.toFixed(2)}} · Best option = ${{f.team_max.toFixed(2)}}`) + occNote;
  }}

  document.querySelectorAll(".ev-chip").forEach((el) => {{
    el.classList.toggle("now", Math.abs(parseFloat(el.dataset.t) - f.t) <= 0.35);
  }});
}}

function render() {{
  if (!D || !D.frames.length) return;
  const st = interpState(playT);
  scrub.value = Math.round((playT / Math.max(tMax, 0.01)) * 1000);
  drawCourt(st);
  drawCharts(st);
}}

function stopRaf() {{
  if (rafId !== null) {{ cancelAnimationFrame(rafId); rafId = null; }}
  lastRafTs = null;
}}

function buildActionStops() {{
  ACTION_STOPS = [];
  const usedT = [];
  (D.pauses || []).forEach((pm) => {{
    ACTION_STOPS.push({{
      key: `cur_${{pm.badge}}`,
      t: pm.t,
      isCurated: true,
      pm,
      label: `★ ${{pm.badge}}. ${{pm.heading}}`,
    }});
    usedT.push(pm.t);
  }});
  const keyCats = new Set(["picks", "drives", "off_ball_screens", "handoffs", "closeouts", "shots", "turnovers", "fouls"]);
  (D.events || []).forEach((ev, j) => {{
    const isKey = keyCats.has(ev.cat) || ev.kind === "Assist Pass";
    if (!isKey) return;
    if (usedT.some((ut) => Math.abs(ut - ev.t) < 0.32)) return;
    ACTION_STOPS.push({{
      key: `ev_${{j}}`,
      t: Math.max(0, Math.min(tMax, ev.t)),
      isCurated: false,
      pm: null,
      label: `${{ev.kind}}${{ev.who ? " (" + ev.who + ")" : ""}} at ${{ev.t.toFixed(1)}}s`,
    }});
    usedT.push(ev.t);
  }});
  ACTION_STOPS.sort((a, b) => a.t - b.t);
}}

function rafTick(now) {{
  if (!playing || !D) {{ rafId = null; lastRafTs = null; return; }}
  if (lastRafTs === null) lastRafTs = now;
  const dtMs = Math.min(50, Math.max(0, now - lastRafTs));
  lastRafTs = now;

  if (holdRemaining > 0) {{
    holdRemaining -= dtMs;
    if (holdRemaining <= 0) {{
      holdRemaining = 0;
      activeHold = null;
      if (endHoldPending) {{
        endHoldPending = false;
        if (autoNext && BUNDLE.plays.length > 1) {{
          const list = (BUNDLE.plays.length > 6 && filteredIndices.length) ? filteredIndices : BUNDLE.plays.map((_, i) => i);
          const pos = list.indexOf(playIdx);
          const nxt = list[(pos + 1) % list.length];
          loadPlay(nxt, true);
          return;
        }}
        playT = 0.0;
        triggeredHolds.clear();
        render();
      }}
    }}
    rafId = requestAnimationFrame(rafTick);
    return;
  }}

  const prevT = playT;
  const nextT = Math.min(tMax, prevT + (dtMs / 1000.0) * speedMult);

  // Auto-pause only when Auto-Pause toggle is explicitly enabled (smooth continuous playback by default)
  let hitStop = null;
  for (const st of ACTION_STOPS) {{
    if (triggeredHolds.has(st.key)) continue;
    const shouldPause = pauseActions;
    if (!shouldPause) continue;
    if (st.t >= prevT - 0.001 && st.t <= nextT + 0.001) {{
      hitStop = st;
      break;
    }}
  }}
  if (hitStop) {{
    playT = hitStop.t;
    triggeredHolds.add(hitStop.key);
    activeHold = hitStop;
    holdRemaining = hitStop.isCurated ? 1700 : 1450;
    render();
    rafId = requestAnimationFrame(rafTick);
    return;
  }}

  playT = nextT;
  render();
  if (playT >= tMax - 1e-4) {{
    endHoldPending = true;
    holdRemaining = 1400;
  }}
  rafId = requestAnimationFrame(rafTick);
}}

function startRaf() {{
  stopRaf();
  if (!playing || !D) return;
  lastRafTs = null;
  rafId = requestAnimationFrame(rafTick);
}}

function loadPlay(pi, keepPlaying = false) {{
  stopRaf();
  playIdx = pi;
  playing = Boolean(keepPlaying);
  holdRemaining = 0;
  activeHold = null;
  endHoldPending = false;
  triggeredHolds.clear();
  lastScoreHtml = "";
  lastTotalHtml = "";
  document.getElementById("play-btn").textContent = playing ? "Pause" : "Play";
  D = BUNDLE.plays[pi];
  G_FULL = b64u8(D.grid_full_b64);
  OWN = D.owner_b64 ? b64u8(D.owner_b64) : null;
  PAUSE_MAP = new Map((D.pauses || []).map((p) => [p.idx, p]));
  tMax = Math.max(0.1, D.frames[D.frames.length - 1].t || 1.0);
  playT = 0.0;
  buildActionStops();
  document.getElementById("h-title").textContent = D.title;
  document.getElementById("h-sub").textContent = D.subtitle;

  const evBox = document.getElementById("ev-list");
  evBox.innerHTML = "";
  const items = [];
  (D.pauses || []).forEach((p) => items.push({{ t: p.t, label: `★ ${{p.badge}}. ${{p.heading}}`, isKey: true }}));
  D.events.forEach((ev) => items.push({{ t: ev.t, label: `${{ev.t.toFixed(1)}}s · ${{ev.kind}}${{ev.who ? " (" + ev.who + ")" : ""}}`, isKey: false }}));
  document.getElementById("ev-count").textContent = `${{D.events.length}} events`;
  items.forEach((it) => {{
    const b = document.createElement("button");
    b.type = "button";
    b.className = "ev-chip";
    b.dataset.t = it.t;
    b.textContent = it.label;
    b.onclick = () => {{
      playing = false; stopRaf(); holdRemaining = 0; activeHold = null; endHoldPending = false;
      document.getElementById("play-btn").textContent = "Play";
      playT = Math.max(0, Math.min(tMax, it.t));
      render();
    }};
    evBox.appendChild(b);
  }});

  document.querySelectorAll(".tab-btn").forEach((b, j) => b.classList.toggle("active", j === pi));
  const sel = document.getElementById("play-select");
  if (sel && sel.options.length > 0) sel.value = String(pi);
  render();
  if (playing) startRaf();
}}

// Adaptive navigation: clean tabs for <= 6 plays, Full-Game Film Room filter bar for > 6 plays
const tabBox = document.getElementById("play-tabs");
const filmNav = document.getElementById("film-nav");

function applyFilmFilters(keepCurrent) {{
  filteredIndices = [];
  BUNDLE.plays.forEach((pl, i) => {{
    if (gFilter !== "ALL" && pl.matchup !== gFilter) return;
    if (qFilter !== "ALL" && String(pl.quarter) !== qFilter) return;
    if (tFilter !== "ALL" && pl.team !== tFilter) return;
    if (actFilter === "PEAK") {{
      if ((pl.peak_blep || 0) < 1.20) return;
    }} else if (actFilter === "STOP") {{
      if (pl.shot_made || (pl.peak_blep || 9.9) >= 1.00) return;
    }} else if (actFilter !== "ALL") {{
      if (!(pl.tags || []).includes(actFilter)) return;
    }}
    filteredIndices.push(i);
  }});
  const sel = document.getElementById("play-select");
  sel.innerHTML = "";
  if (filteredIndices.length === 0) {{
    const opt = document.createElement("option");
    opt.value = ""; opt.textContent = "No plays match current filters";
    sel.appendChild(opt);
    document.getElementById("match-count").textContent = `0 / ${{BUNDLE.plays.length}} plays`;
    return;
  }}
  filteredIndices.forEach((gi) => {{
    const opt = document.createElement("option");
    opt.value = String(gi);
    opt.textContent = BUNDLE.plays[gi].tab;
    sel.appendChild(opt);
  }});
  document.getElementById("match-count").textContent = `${{filteredIndices.length}} / ${{BUNDLE.plays.length}} plays`;
  if (keepCurrent && filteredIndices.includes(playIdx)) {{
    sel.value = String(playIdx);
  }} else {{
    loadPlay(filteredIndices[0]);
  }}
}}

if (BUNDLE.plays.length <= 1) {{
  tabBox.style.display = "none";
  document.getElementById("auto-btn").style.display = "none";
}} else if (BUNDLE.plays.length <= 6) {{
  BUNDLE.plays.forEach((pl, j) => {{
    const b = document.createElement("button");
    b.type = "button"; b.className = "tab-btn";
    b.textContent = pl.tab;
    b.onclick = () => loadPlay(j);
    tabBox.appendChild(b);
  }});
}} else {{
  tabBox.style.display = "none";
  filmNav.style.display = "flex";
  const matchups = Array.from(new Set(BUNDLE.plays.map(p => p.matchup).filter(Boolean)));
  const gSel = document.getElementById("game-filter");
  if (matchups.length > 1) {{
    gSel.style.display = "inline-block";
    const oAll = document.createElement("option");
    oAll.value = "ALL"; oAll.textContent = `All ${{matchups.length}} Games`;
    gSel.appendChild(oAll);
    matchups.forEach((mv) => {{
      const o = document.createElement("option");
      o.value = mv; o.textContent = mv;
      gSel.appendChild(o);
    }});
    gSel.onchange = (e) => {{ gFilter = e.target.value; applyFilmFilters(false); }};
  }}
  const qs = ["ALL", ...Array.from(new Set(BUNDLE.plays.map(p => String(p.quarter)))).sort()];
  const qBox = document.getElementById("q-filters");
  qs.forEach((qv) => {{
    const b = document.createElement("button");
    b.type = "button"; b.className = "fpill" + (qv === "ALL" ? " active" : "");
    b.textContent = qv === "ALL" ? "All Q" : `Q${{qv}}`;
    b.onclick = () => {{
      qFilter = qv;
      qBox.querySelectorAll(".fpill").forEach(el => el.classList.remove("active"));
      b.classList.add("active");
      applyFilmFilters(false);
    }};
    qBox.appendChild(b);
  }});
  const teams = ["ALL", ...Array.from(new Set(BUNDLE.plays.map(p => p.team).filter(Boolean)))];
  const tBox = document.getElementById("t-filters");
  if (matchups.length <= 1) {{
    teams.forEach((tv) => {{
      const b = document.createElement("button");
      b.type = "button"; b.className = "fpill" + (tv === "ALL" ? " active" : "");
      b.textContent = tv === "ALL" ? "Both Teams" : tv;
      b.onclick = () => {{
        tFilter = tv;
        tBox.querySelectorAll(".fpill").forEach(el => el.classList.remove("active"));
        b.classList.add("active");
        applyFilmFilters(false);
      }};
      tBox.appendChild(b);
    }});
  }} else {{
    tBox.style.display = "none";
  }}
  document.getElementById("act-filter").onchange = (e) => {{ actFilter = e.target.value; applyFilmFilters(false); }};
  document.getElementById("play-select").onchange = (e) => {{ if (e.target.value !== "") loadPlay(parseInt(e.target.value, 10)); }};
  document.getElementById("prev-play").onclick = () => {{
    if (!filteredIndices.length) return;
    const pos = filteredIndices.indexOf(playIdx);
    const nxt = pos <= 0 ? filteredIndices[filteredIndices.length - 1] : filteredIndices[pos - 1];
    loadPlay(nxt);
  }};
  document.getElementById("next-play").onclick = () => {{
    if (!filteredIndices.length) return;
    const pos = filteredIndices.indexOf(playIdx);
    const nxt = (pos < 0 || pos >= filteredIndices.length - 1) ? filteredIndices[0] : filteredIndices[pos + 1];
    loadPlay(nxt);
  }};
  document.getElementById("rand-play").onclick = () => {{
    if (filteredIndices.length <= 1) return;
    let cand = playIdx;
    for (let tries = 0; tries < 8 && cand === playIdx; tries++) {{
      cand = filteredIndices[Math.floor(Math.random() * filteredIndices.length)];
    }}
    loadPlay(cand);
  }};
  applyFilmFilters(false);
}}

document.getElementById("pause-ev-btn").onclick = () => {{
  pauseActions = !pauseActions;
  const b = document.getElementById("pause-ev-btn");
  b.classList.toggle("on", pauseActions);
  b.textContent = pauseActions ? "Pause Actions: On" : "Pause Actions";
}};

document.getElementById("auto-btn").onclick = () => {{
  autoNext = !autoNext;
  const b = document.getElementById("auto-btn");
  b.classList.toggle("on", autoNext);
  b.textContent = autoNext ? "Auto-Next: On" : "Auto-Next";
}};

document.getElementById("play-btn").onclick = () => {{
  playing = !playing; holdRemaining = 0; activeHold = null; endHoldPending = false;
  if (playing && playT >= tMax - 0.02) {{ playT = 0.0; triggeredHolds.clear(); }}
  document.getElementById("play-btn").textContent = playing ? "Pause" : "Play";
  if (playing) startRaf(); else stopRaf();
}};
document.getElementById("step-back").onclick = () => {{
  playing = false; stopRaf(); holdRemaining = 0; activeHold = null; document.getElementById("play-btn").textContent = "Play";
  playT = Math.max(0, playT - 0.16);
  render();
}};
document.getElementById("step-fwd").onclick = () => {{
  playing = false; stopRaf(); holdRemaining = 0; activeHold = null; document.getElementById("play-btn").textContent = "Play";
  playT = Math.min(tMax, playT + 0.16);
  render();
}};
const SPEEDS = [0.5, 1.0, 1.5];
let speedIdx = 1;
document.getElementById("speed-btn").onclick = () => {{
  speedIdx = (speedIdx + 1) % SPEEDS.length;
  speedMult = SPEEDS[speedIdx];
  document.getElementById("speed-btn").textContent = `${{speedMult}}×`;
}};
scrub.oninput = (e) => {{
  playing = false; stopRaf(); holdRemaining = 0; activeHold = null; endHoldPending = false;
  triggeredHolds.clear();
  document.getElementById("play-btn").textContent = "Play";
  playT = (parseInt(e.target.value, 10) / 1000.0) * tMax;
  render();
}};
document.getElementById("stack").onclick = (e) => {{
  if (!D || !D.frames.length) return;
  const cs = e.currentTarget;
  const rect = cs.getBoundingClientRect();
  const xCanvas = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * cs.width;
  const pl = 40, pr = 14;
  const frac = Math.max(0, Math.min(1, (xCanvas - pl) / Math.max(cs.width - pl - pr, 1)));
  playing = false; stopRaf(); holdRemaining = 0; activeHold = null; endHoldPending = false;
  triggeredHolds.clear();
  document.getElementById("play-btn").textContent = "Play";
  playT = frac * tMax;
  render();
}};
document.addEventListener("keydown", (e) => {{
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (e.code === "Space") {{ e.preventDefault(); document.getElementById("play-btn").click(); }}
  else if (e.code === "ArrowRight") {{ document.getElementById("step-fwd").click(); }}
  else if (e.code === "ArrowLeft") {{ document.getElementById("step-back").click(); }}
  else if (e.key === "[") {{ const b = document.getElementById("prev-play"); if (b && filmNav.style.display !== "none") b.click(); }}
  else if (e.key === "]") {{ const b = document.getElementById("next-play"); if (b && filmNav.style.display !== "none") b.click(); }}
}});
if (BUNDLE.plays.length <= 6) loadPlay(0);
</script>
</body>
</html>
"""
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out


def export_interactive_play_html(
    model: OpenSpacesModel,
    game: GameBundle,
    start_frame: int,
    end_frame: int,
    off_team_id: int,
    title: str,
    subtitle: str,
    out_html: Path | str,
    step_frames: int = 3,
    grid_step: float = 1.25,
    phase_notes: Optional[List[tuple[float, str]]] = None,
) -> Path:
    """Export a single-possession interactive HTML5 BLEP replay (delegates to multi-play engine)."""
    return export_multi_play_interactive_html(
        model=model,
        play_specs=[{
            "game": game,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "off_team_id": off_team_id,
            "tab": title[:30],
            "title": title,
            "subtitle": subtitle,
            "phase_notes": phase_notes,
        }],
        out_html=out_html,
        step_frames=step_frames,
        grid_step=grid_step,
    )


def plot_scouting_leaderboard_figure(
    outputs_dir: Path | str,
    out_path: Path | str,
) -> Path:
    """Generate README Figure 2: Light-Mode Editorial 4-Panel Scouting & Game-Planning Dashboard."""
    od = Path(outputs_dir)
    pnr_h = pd.read_csv(od / "pnr_handlers_10g.csv")
    drv_h = pd.read_csv(od / "drives_handlers_10g.csv")
    poe_293 = pd.read_csv(od / "shooter_poe_293g.csv")
    pass_df = pd.read_csv(od / "passer_leaderboard_10g.csv")
    win_df = pd.read_csv(od / "closeout_timing_windows_10g.csv")
    pnr_cov = pd.read_csv(od / "pnr_coverage_summary.csv")
    obs_cov = pd.read_csv(od / "offball_screens_coverage_10g.csv")

    ms_data = json.loads((od / "model_summary.json").read_text()) if (od / "model_summary.json").exists() else {}

    # Light-mode NFL Big Data Bowl palette (matching Figure 1)
    BG_FIG = "#FFFFFF"
    BG_CARD = "#FAF8F4"
    BORDER = "#E2DDD5"
    INK = "#0F172A"
    SUB = "#475569"
    MUTED = "#64748B"
    GRID = "#E8E4DC"
    BLUE = "#1D4ED8"
    GREEN = "#10B981"
    AMBER = "#D97706"
    RED = "#DC2626"
    SKY = "#0284C7"
    VIOLET = "#7C3AED"

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6), facecolor=BG_FIG)
    fig.subplots_adjust(left=0.115, right=0.945, top=0.845, bottom=0.112, hspace=0.42, wspace=0.38)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_facecolor(BG_CARD)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#CBD5E1")
            ax.spines[sp].set_linewidth(0.9)
        ax.tick_params(colors=SUB, labelsize=8.6)
        ax.set_axisbelow(True)

    # Editorial masthead accent stripe + title block (no em dashes)
    fig.add_artist(mpatches.Rectangle((0.042, 0.918), 0.006, 0.056, transform=fig.transFigure, facecolor=BLUE, edgecolor="none"))
    fig.text(
        0.056, 0.954,
        "Expected Points (EP) for Basketball: Liga ACB Scouting & Game-Planning",
        color=INK, fontsize=15.0, fontweight="bold", ha="left", va="center",
    )
    fig.text(
        0.056, 0.924,
        "10 Full Tracking Games (829,704 Live 5v5 Frames at 25 fps) paired with 293-Game Season Aggregates",
        color=SUB, fontsize=10.2, ha="left", va="center",
    )
    fig.add_artist(matplotlib.lines.Line2D([0.042, 0.958], [0.900, 0.900], transform=fig.transFigure, color=BORDER, lw=1.0))

    # --- Panel A: On-Ball Creation (Top 5 PnR Handlers + Top 5 Drivers by Pre-Shot Floor Lift) ---
    top_pnr = pnr_h[pnr_h["picks"] >= 12].sort_values("mean_delta_floor", ascending=False).head(5)
    top_drv = drv_h[drv_h["drives"] >= 8].sort_values("mean_delta_floor", ascending=False).head(5)
    labels_a, vals_a, cols_a, notes_a = [], [], [], []
    def _clean_short(full: str) -> str:
        toks = str(full).strip().split()
        if len(toks) <= 1:
            return str(full)
        # Keep first initial + primary surname (drops Spanish second maternal surname when 3+ tokens)
        if len(toks) >= 3 and toks[-1].rstrip(".") not in {"II", "III", "IV", "Jr", "Sr"}:
            return f"{toks[0][0]}. {toks[1]}"
        return f"{toks[0][0]}. {' '.join(toks[1:])}"

    for _, r in top_drv.iloc[::-1].iterrows():
        labels_a.append(f"{_clean_short(r['driver_name'])} (Drv)")
        vals_a.append(float(r["mean_delta_floor"]))
        cols_a.append(GREEN)
        notes_a.append(f"+{r['mean_delta_floor']:.3f}  (n={int(r['drives'])})")
    labels_a.append("")
    vals_a.append(0.0)
    cols_a.append(BG_CARD)
    notes_a.append("")
    for _, r in top_pnr.iloc[::-1].iterrows():
        labels_a.append(f"{_clean_short(r['handler_name'])} (PnR)")
        vals_a.append(float(r["mean_delta_floor"]))
        cols_a.append(BLUE)
        notes_a.append(f"+{r['mean_delta_floor']:.3f}  (n={int(r['picks'])})")

    y_a = np.arange(len(labels_a))
    ax_a.barh(y_a, vals_a, color=cols_a, height=0.66, alpha=0.90, edgecolor="none")
    max_va = max(vals_a) if vals_a else 0.35
    for yi, vi, nt in zip(y_a, vals_a, notes_a):
        if nt:
            ax_a.text(vi + max_va * 0.022, yi, nt, va="center", ha="left", color=INK, fontsize=8.2, fontweight="bold")
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels(labels_a, color=INK, fontsize=8.5, fontweight="medium")
    ax_a.set_xlim(0, max_va * 1.38)
    ax_a.set_xlabel("Mean Pre-Shot Floor Lift (EPA per Action)", color=SUB, fontsize=9.0, fontweight="semibold")

    # Dynamic placebo-adjusted subtitle strictly from refreshed action_placebo_comparison_10g.csv
    pl_path = od / "action_placebo_comparison_10g.csv"
    sub_a = "Pre-shot-censored best-option floor lift (PnR 3.0s window, Drives 2.5s window)"
    if pl_path.exists():
        pl_df = pd.read_csv(pl_path)
        d_row = pl_df[pl_df["action"].str.contains("Direct", na=False)]
        dr_row = pl_df[pl_df["action"].str.contains("Drives", na=False)]
        parts_a = []
        if not d_row.empty:
            nd = float(d_row["net_lift_above_placebo"].iloc[0])
            pd_v = float(d_row["boot_p_value"].iloc[0]) if "boot_p_value" in d_row.columns else np.nan
            p_str = "p<0.002" if pd_v <= 0.002 else f"p={pd_v:.3f}"
            parts_a.append(f"Direct PnR +{nd:.3f} vs placebo ({p_str})")
        if not dr_row.empty:
            ndr = float(dr_row["net_lift_above_placebo"].iloc[0])
            pdr_v = float(dr_row["boot_p_value"].iloc[0]) if "boot_p_value" in dr_row.columns else np.nan
            p_str = "p<0.002" if pdr_v <= 0.002 else f"p={pdr_v:.3f}"
            parts_a.append(f"Drives +{ndr:.3f} ({p_str})")
        if parts_a:
            sub_a = "Matched no-action cluster bootstrap: " + "  |  ".join(parts_a)
    ax_a.set_title("A. On-Ball Creation: Top PnR Handlers & Half-Court Drivers (10g)", color=INK, fontsize=10.6, fontweight="bold", loc="left", pad=18)
    ax_a.text(0.0, 1.025, sub_a, transform=ax_a.transAxes, color=SUB, fontsize=8.2, ha="left", va="bottom")
    ax_a.grid(axis="x", color=GRID, lw=0.8)

    # Legend swatch inside Panel A bottom-right
    leg_a = [
        mpatches.Patch(color=BLUE, label="PnR Handler (min 12)"),
        mpatches.Patch(color=GREEN, label="Driver (min 8)"),
    ]
    ax_a.legend(handles=leg_a, loc="lower right", frameon=True, facecolor=BG_FIG, edgecolor=BORDER, fontsize=7.8, labelcolor=INK)

    # --- Panel B: Shot-Making vs. Shot Quality (293g 8-Zone POE) + Top Passers Card ---
    sh = poe_293[poe_293["attempts"] >= 150].copy()
    cmap_3pt = mcolors.LinearSegmentedColormap.from_list("blep_3pt", ["#1D4ED8", "#7C3AED", "#D97706", "#DC2626"])
    sc = ax_b.scatter(
        sh["open_share"] * 100.0,
        sh["poe_per_shot_293"],
        s=np.clip(sh["attempts"] * 0.42, 36, 185),
        c=sh["three_rate"] * 100.0,
        cmap=cmap_3pt,
        vmin=0.0,
        vmax=75.0,
        alpha=0.84,
        edgecolors="#FFFFFF",
        linewidths=0.8,
        zorder=4,
    )
    ax_b.axhline(0.0, color="#94A3B8", ls="--", lw=1.1, zorder=2)
    y_min_b = min(-0.30, float(sh["poe_per_shot_293"].min()) - 0.04)
    y_max_b = max(0.315, float(sh["poe_per_shot_293"].max()) + 0.075)
    ax_b.set_ylim(y_min_b, y_max_b)
    ax_b.set_xlim(11.0, 35.0)

    spot = [
        ("Kevin Punter", (12, 8), "left"),
        ("Devontae Cacok", (-12, 10), "right"),
        ("Giorgi Shermadini", (-12, -16), "right"),
        ("Danko Brankovic", (12, -12), "left"),
        ("Mihajlo Andric", (12, 12), "left"),
        ("Marcelinho Huertas", (-10, -20), "right"),
    ]
    for nm, (dx, dy), ha in spot:
        m = sh[sh["player_name"] == nm]
        if not m.empty:
            r = m.iloc[0]
            lbl = f"{_badge_surname(nm)} (+{r['poe_293']:.0f})"
            ax_b.annotate(
                lbl,
                xy=(r["open_share"] * 100.0, r["poe_per_shot_293"]),
                xytext=(dx, dy),
                textcoords="offset points",
                color=INK, fontsize=7.9, fontweight="bold",
                ha=ha,
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8, shrinkA=0, shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.20", facecolor=BG_FIG, alpha=0.94, edgecolor="#CBD5E1", lw=0.7),
                zorder=6,
            )
    ax_b.set_xlabel("Open Shot Share (% of FGA)", color=SUB, fontsize=9.0, fontweight="semibold")
    ax_b.set_ylabel("8-Zone Points Over Expected / Shot (293g)", color=SUB, fontsize=9.0, fontweight="semibold")
    ax_b.set_title("B. Shot-Making vs. Shot Quality (293g Season, min 150 FGA)", color=INK, fontsize=10.6, fontweight="bold", loc="left", pad=18)
    ax_b.text(0.0, 1.025, "Dot size = FGA volume  |  Color = 3PT attempt share (blue = rim bigs, red = high-3PT shooters)", transform=ax_b.transAxes, color=SUB, fontsize=8.2, ha="left", va="bottom")
    ax_b.grid(color=GRID, lw=0.8)

    # Compact colorbar on right edge of Panel B
    cax = fig.add_axes([0.953, 0.562, 0.009, 0.268])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("3PT Share (%)", color=SUB, fontsize=8.0)
    cb.ax.tick_params(colors=SUB, labelsize=7.5)
    cb.outline.set_edgecolor("#CBD5E1")

    # Sleek Light-Mode Top Lead Passers inset card (strictly refreshed passer CSV)
    p_elig = pass_df[pass_df["passes"] >= 30].copy()
    if not p_elig.empty:
        top_p = p_elig.nlargest(min(10, len(p_elig)), "xpts_created_per_100p").sort_values("pct_optimal_target", ascending=False).head(3)
        p_lines = ["Top Lead Passers (10g, min 30p · Opt / +EPA/100p)"]
        for _, pr in top_p.iterrows():
            p_lines.append(f"• {_short_name(pr['passer_name'])}: {pr['pct_optimal_target']*100:.1f}% opt · {pr['xpts_created_per_100p']:+.1f}")
        ax_b.text(
            0.98, 0.04, "\n".join(p_lines),
            transform=ax_b.transAxes, ha="right", va="bottom", fontsize=7.6, color=INK,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=BG_FIG, edgecolor=BLUE, lw=1.0, alpha=0.96),
            zorder=7,
        )

    # --- Panel C: Closeout Physics Validation — Clean Shooting Window (t_closeout - t_ball) ---
    short_bands = ["≤0.30 s\n(Smothered)", "0.30–0.65 s\n(Mid-Rise)", "0.65–1.00 s\n(Borderline)", ">1.00 s\n(Clean)"]
    x_c = np.arange(len(win_df))
    sr_pct = win_df["shot_taken_rate"].values * 100.0
    pps_vals = win_df["shot_pps"].values
    ns_c = win_df["closeouts"].values
    bar_cols_c = [RED, AMBER, SKY, GREEN][:len(win_df)]
    ax_c.bar(x_c, sr_pct, width=0.50, color=bar_cols_c, alpha=0.88, edgecolor="none", zorder=3)
    for xi, si, ni in zip(x_c, sr_pct, ns_c):
        y_in = max(8.5, si * 0.48)
        ax_c.text(
            xi, y_in, f"{si:.1f}%\n(n={int(ni)})",
            ha="center", va="center", color="#FFFFFF", fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#0F172A", alpha=0.45, edgecolor="none"),
            zorder=4,
        )
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(short_bands[:len(win_df)], color=INK, fontsize=8.5, fontweight="medium")
    ax_c.set_ylim(0, 108)
    ax_c.set_ylabel("Shooter Fires on Catch (%)", color=BLUE, fontsize=9.0, fontweight="semibold")
    ax_c.set_xlabel("Predicted Clean Shooting Window (t_closeout − t_ball)", color=SUB, fontsize=9.0, fontweight="semibold")

    cd = ms_data.get("closeout_diagnostics", {})
    co_prosp_auc = float(cd.get("clean_window_prospective_logo_auc", np.nan))
    co_obs_auc = float(cd.get("clean_window_shot_taken_auc", np.nan))
    sub_c = (
        f"Prospective release-frame LOGO-CV AUC = {co_prosp_auc:.3f}  |  Observed-flight timing AUC = {co_obs_auc:.3f}"
        if np.isfinite(co_prosp_auc) and np.isfinite(co_obs_auc)
        else "Predicted defender arrival margin cleanly separates deterred vs. clean catch-and-shoot releases"
    )
    ax_c.set_title("C. Closeout Physics Validation: Clean Window Predicts Shot Release", color=INK, fontsize=10.6, fontweight="bold", loc="left", pad=18)
    ax_c.text(0.0, 1.025, sub_c, transform=ax_c.transAxes, color=SUB, fontsize=8.2, ha="left", va="bottom")
    ax_c.grid(axis="y", color=GRID, lw=0.8)

    ax_c2 = ax_c.twinx()
    ax_c2.plot(x_c, pps_vals, color=INK, marker="o", lw=2.4, ms=7.4, markerfacecolor=AMBER, markeredgecolor="#FFFFFF", markeredgewidth=1.4, label="Actual Shot PPS", zorder=6)
    p_lo = max(0.30, float(np.nanmin(pps_vals)) - 0.22)
    p_hi = max(1.14, float(np.nanmax(pps_vals)) + 0.14)
    ax_c2.set_ylim(p_lo, p_hi)
    for xi, pi in zip(x_c, pps_vals):
        if np.isfinite(pi):
            ax_c2.text(
                xi, pi + (p_hi - p_lo) * 0.035, f"{pi:.3f} PPS",
                ha="center", va="bottom", color=INK, fontsize=8.1, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_FIG, alpha=0.92, edgecolor="#CBD5E1", lw=0.7),
                zorder=7,
            )
    ax_c2.set_ylabel("Actual Points / Shot (PPS)", color=AMBER, fontsize=9.0, fontweight="semibold")
    ax_c2.tick_params(axis="y", colors=AMBER, labelsize=8.4)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color("#CBD5E1")

    # --- Panel D: Game-Planning — Defensive Coverage Suppression (PnR & Off-Ball Screens) ---
    pnr_top = pnr_cov[pnr_cov["picks"] >= 100].sort_values("mean_chance_pts", ascending=False)
    obs_top = obs_cov[obs_cov["offball_screens"] >= 50].sort_values("mean_chance_pts", ascending=False)
    labels_d, vals_d, cols_d, notes_d = [], [], [], []
    for _, r in obs_top.iloc[::-1].iterrows():
        cov = str(r["coverage"])
        is_sw = "switch" in cov
        labels_d.append(f"Off-Ball: {cov}")
        vals_d.append(float(r["mean_chance_pts"]))
        cols_d.append(GREEN if is_sw else VIOLET)
        notes_d.append(f"{r['mean_chance_pts']:.2f}  ({int(r['offball_screens'])}, {r['touch_rate']*100:.0f}% tch)")
    labels_d.append("")
    vals_d.append(0.0)
    cols_d.append(BG_CARD)
    notes_d.append("")
    for _, r in pnr_top.iloc[::-1].iterrows():
        cov = str(r["coverage"])
        is_sw = "switch" in cov
        labels_d.append(f"PnR: {cov}")
        vals_d.append(float(r["mean_chance_pts"]))
        cols_d.append(GREEN if is_sw else AMBER)
        notes_d.append(f"{r['mean_chance_pts']:.2f}  (n={int(r['picks'])})")

    y_d = np.arange(len(labels_d))
    ax_d.barh(y_d, vals_d, color=cols_d, height=0.66, alpha=0.90, edgecolor="none")
    max_vd = max(vals_d) if vals_d else 1.0
    for yi, vi, nt in zip(y_d, vals_d, notes_d):
        if nt:
            ax_d.text(vi + max_vd * 0.018, yi, nt, va="center", ha="left", color=INK, fontsize=8.0, fontweight="bold")
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(labels_d, color=INK, fontsize=8.3, fontweight="medium")
    ax_d.set_xlim(0, max_vd * 1.46)
    ax_d.set_xlabel("Actual Chance Scoring (Points / Chance, lower = stronger defense)", color=SUB, fontsize=9.0, fontweight="semibold")
    ax_d.set_title("D. Game-Planning: Switching Suppresses PnR & Off-Ball Scoring", color=INK, fontsize=10.6, fontweight="bold", loc="left", pad=18)
    ax_d.text(0.0, 1.025, "Green bars highlight switching coverages across all major PnR (n≥100) and off-ball screen (n≥50) tags", transform=ax_d.transAxes, color=SUB, fontsize=8.2, ha="left", va="bottom")
    ax_d.grid(axis="x", color=GRID, lw=0.8)

    leg_d = [
        mpatches.Patch(color=GREEN, label="Switch coverage"),
        mpatches.Patch(color=AMBER, label="Non-switch PnR"),
        mpatches.Patch(color=VIOLET, label="Non-switch Off-Ball"),
    ]
    ax_d.legend(handles=leg_d, loc="lower right", frameon=True, facecolor=BG_FIG, edgecolor=BORDER, fontsize=7.6, labelcolor=INK)

    # Editorial footer
    fig.add_artist(matplotlib.lines.Line2D([0.042, 0.958], [0.032, 0.032], transform=fig.transFigure, color=BORDER, lw=0.9))
    fig.text(
        0.042, 0.014,
        "Data: SkillCorner Liga ACB 2025-26 Open Data  |  283-Game Leave-Out 8-Zone Priors  |  Strict 10-Fold Leave-One-Game-Out CV",
        color=MUTED, fontsize=8.2, ha="left", va="center",
    )
    fig.text(
        0.958, 0.014,
        "Expected Points (EP) for Basketball  ·  Analytics Cup 2.0",
        color=MUTED, fontsize=8.2, ha="right", va="center", fontweight="semibold",
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def plot_calibration_reliability_figure(
    model: OpenSpacesModel,
    out_path: Path | str,
) -> Path:
    """Generate 2-panel out-of-fold shot calibration reliability diagram & baseline ablation chart."""
    df = model.shot_table
    cv = model.cv_metrics
    y = df["made"].values.astype(np.float64)
    p = df["oof_prob_full"].values.astype(np.float64)
    has_sq = df["skc_shot_quality"].notna().values
    sq = np.clip(df.loc[has_sq, "skc_shot_quality"].values.astype(np.float64), 0.01, 0.99)

    def _decile_stats(y_arr: np.ndarray, p_arr: np.ndarray, n_bins: int = 10):
        qs = np.quantile(p_arr, np.linspace(0.0, 1.0, n_bins + 1))
        qs[0], qs[-1] = -1e-6, 1.0 + 1e-6
        px, py, se = [], [], []
        for b0, b1 in zip(qs[:-1], qs[1:]):
            m = (p_arr >= b0) & (p_arr < b1)
            if np.any(m):
                pm = float(p_arr[m].mean())
                ym = float(y_arr[m].mean())
                n = int(m.sum())
                px.append(pm)
                py.append(ym)
                se.append(1.96 * np.sqrt(max(ym * (1.0 - ym), 1e-4) / max(n, 1)))
        return np.array(px), np.array(py), np.array(se)

    px, py, se = _decile_stats(y, p, 10)
    sq_x, sq_y, _ = _decile_stats(y[has_sq], sq, 10)

    BG_FIG, BG_CARD, BORDER = "#FFFFFF", "#FAF8F4", "#E2DDD5"
    INK, SUB, MUTED, GRID = "#0F172A", "#475569", "#64748B", "#E8E4DC"
    BLUE, GREEN, AMBER, SLATE = "#1D4ED8", "#059669", "#D97706", "#94A3B8"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor=BG_FIG)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.80, bottom=0.16, wspace=0.28)

    fig.text(0.07, 0.935, "Out-of-Fold Shot-Make Calibration & Baseline Ablation (10-Fold Leave-One-Game-Out CV)",
             color=INK, fontsize=13.2, fontweight="bold", ha="left", va="center")
    fig.text(0.07, 0.885, f"n = {cv['n_shots']:,} non-fouled shots  |  {cv['oof_total_xpts_full']:,.1f} expected vs. {cv['actual_total_pts']:,.1f} actual pts  |  Slope = {cv['calibration_slope_full']:.3f}, Intercept = {cv['calibration_intercept_full']:+.3f}, ECE = {cv['calibration_ece_full']:.3f}",
             color=SUB, fontsize=9.2, ha="left", va="center")

    for ax in (ax1, ax2):
        ax.set_facecolor(BG_CARD)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.spines["left"].set_color("#CBD5E1")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)

    # Panel A: 10-decile reliability curve
    ax1.plot([0.15, 0.88], [0.15, 0.88], ls="--", color=SLATE, lw=1.4, label="Perfect calibration (slope = 1.0)")
    ax1.errorbar(px, py, yerr=se, fmt="o-", color=BLUE, ecolor="#93C5FD", elinewidth=1.6, capsize=3,
                 markersize=6.5, lw=2.2, label=f"Full EP (ECE = {cv['calibration_ece_full']:.3f}, slope = {cv['calibration_slope_full']:.2f})", zorder=4)
    ax1.plot(sq_x, sq_y, "s--", color=AMBER, markersize=5.0, lw=1.4, alpha=0.85,
             label=f"SkillCorner shotQuality (ECE = {cv['skc_sq_ece']:.3f})", zorder=3)
    ax1.set_xlim(0.18, 0.88)
    ax1.set_ylim(0.18, 0.88)
    ax1.set_xlabel("Predicted Make Probability (Decile Mean)", color=SUB, fontsize=9.5, fontweight="semibold")
    ax1.set_ylabel("Observed Make Rate (with 95% Binomial CI)", color=SUB, fontsize=9.5, fontweight="semibold")
    ax1.set_title("A. 10-Decile Reliability Curve (Held-Out Games)", color=INK, fontsize=10.8, fontweight="bold", loc="left", pad=10)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG_FIG, edgecolor=BORDER, fontsize=8.4)

    # Panel B: Baseline Log-Loss & Brier Ablation
    models_lbl = [
        "League Average\n(Constant)",
        "Player Priors Only\n(No Defense)",
        "Defense Geometry Only\n(No Shooter Identity)",
        "Full EP\n(Priors + Defense)",
        "SkillCorner shotQuality\n(Release-Only Ref.)",
    ]
    ll_vals = [
        cv["logo_logloss_league_avg"],
        cv["logo_logloss_priors_only"],
        cv["logo_logloss_agnostic"],
        cv["logo_logloss_full"],
        cv["skc_sq_logloss"],
    ]
    bar_cols = [SLATE, "#60A5FA", "#3B82F6", GREEN, AMBER]
    y_pos = np.arange(len(models_lbl))
    ax2.barh(y_pos, ll_vals, color=bar_cols, height=0.58, alpha=0.92)
    ax2.invert_yaxis()
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(models_lbl, color=INK, fontsize=8.8, fontweight="medium")
    ax2.set_xlim(0.58, 0.715)
    for yi, lv in zip(y_pos, ll_vals):
        ax2.text(lv + 0.0025, yi, f"{lv:.4f}", va="center", ha="left", color=INK, fontsize=8.8, fontweight="bold")
    ax2.set_xlabel("Out-of-Fold Log-Loss (Lower = Better)", color=SUB, fontsize=9.5, fontweight="semibold")
    ax2.set_title("B. Component Ablation (10-Fold LOGO-CV)", color=INK, fontsize=10.8, fontweight="bold", loc="left", pad=10)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=BG_FIG)
    plt.close(fig)
    return out



