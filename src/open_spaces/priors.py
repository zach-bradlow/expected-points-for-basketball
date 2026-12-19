"""Leave-10-Games-Out (283-game) Hierarchical Empirical Bayes Player Shooting Priors.

Constructs leak-free player shooting skill priors across all 8 pre-binned SkillCorner court
zones (rim, paint non-RA, mid-range, left/right corner 3, left/right wing 3, top-of-key 3)
and catch-and-shoot vs. off-the-dribble creation purely from SkillCorner's 293-game ACB
2025-26 aggregates, strictly subtracting all 10 held-out tracking games before fitting.

Key insight: shrinking low-volume shooters toward a single league mean falsely rates
non-shooting bigs as ~35% 3-point threats. Instead, each player's baseline zone ability is
predicted from shooting-profile signals (shrunk FT%, 3-point attempt rate, rim attempt rate,
catch-and-shoot share, 3PA/game), then updated hierarchically with their out-of-sample makes
and attempts so small-sample left/right corners borrow strength from the player's other 3PT
zones without losing genuine spot-specific strengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betaln, expit, logit
from sklearn.decomposition import NMF
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from .data import (
    ZONES_5,
    ZONES_8,
    GameBundle,
    SkillCornerDataset,
    classify_court_zone,
    compute_smooth_zone_weights,
)

ZONES = ZONES_8  # default 8-zone court partition

ZONE_8_COL_MAP = {
    "rim": ("zone_restricted_area_attempts", "zone_restricted_area_mades"),
    "paint_non_ra": ("zone_paint_non_ra_attempts", "zone_paint_non_ra_mades"),
    "mid_range": ("zone_mid_range_attempts", "zone_mid_range_mades"),
    "corner_3_left": ("zone_corner_3_left_attempts", "zone_corner_3_left_mades"),
    "corner_3_right": ("zone_corner_3_right_attempts", "zone_corner_3_right_mades"),
    "wing_3_left": ("zone_wing_3_left_attempts", "zone_wing_3_left_mades"),
    "wing_3_right": ("zone_wing_3_right_attempts", "zone_wing_3_right_mades"),
    "top_3": ("zone_top_3_attempts", "zone_top_3_mades"),
}

ZONE_5_COL_MAP = {
    "rim": ("zone_restricted_area_attempts", "zone_restricted_area_mades"),
    "paint_non_ra": ("zone_paint_non_ra_attempts", "zone_paint_non_ra_mades"),
    "mid_range": ("zone_mid_range_attempts", "zone_mid_range_mades"),
    "corner_3": ("zone_corner_3_attempts", "zone_corner_3_mades"),
    "above_break_3": ("zone_above_break_3_attempts", "zone_above_break_3_mades"),
}

THREE_PT_ZONES = {
    "corner_3",
    "above_break_3",
    "corner_3_left",
    "corner_3_right",
    "wing_3_left",
    "wing_3_right",
    "top_3",
}

KAPPA_BOUNDS = {
    "rim": (15.0, 180.0),
    "paint_non_ra": (20.0, 180.0),
    "mid_range": (25.0, 180.0),
    "corner_3": (25.0, 220.0),
    "above_break_3": (35.0, 250.0),
    "corner_3_left": (30.0, 250.0),
    "corner_3_right": (30.0, 250.0),
    "wing_3_left": (30.0, 250.0),
    "wing_3_right": (30.0, 250.0),
    "top_3": (30.0, 250.0),
}


def _estimate_eb_kappa(
    makes: np.ndarray,
    attempts: np.ndarray,
    prior_mu: np.ndarray,
    bounds: Tuple[float, float],
) -> float:
    """Estimate Beta-Binomial concentration kappa by maximizing marginal log-likelihood."""
    mask = attempts > 0
    k_arr = makes[mask].astype(np.float64)
    n_arr = attempts[mask].astype(np.float64)
    mu = np.clip(prior_mu[mask], 0.03, 0.97)
    if len(k_arr) < 10:
        return float(np.mean(bounds))

    def neg_ll(kappa: float) -> float:
        a = kappa * mu
        b = kappa * (1.0 - mu)
        ll = betaln(k_arr + a, (n_arr - k_arr) + b) - betaln(a, b)
        return -float(np.sum(ll))

    res = minimize_scalar(neg_ll, bounds=bounds, method="bounded")
    return float(res.x) if res.success else float(np.mean(bounds))


def _fit_weighted_binomial_prior_mean(
    X: np.ndarray,
    makes: np.ndarray,
    attempts: np.ndarray,
    C: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression on aggregated binomial counts (makes, attempts)."""
    pos_w = makes.astype(np.float64)
    neg_w = np.maximum(attempts.astype(np.float64) - pos_w, 0.0)
    mask = (pos_w + neg_w) > 0
    if mask.sum() < 5 or pos_w[mask].sum() == 0 or neg_w[mask].sum() == 0:
        base = float(np.clip(pos_w.sum() / max(attempts.sum(), 1.0), 0.05, 0.90))
        return np.full(len(X), base, dtype=np.float64), base

    X_exp = np.vstack([X[mask], X[mask]])
    y_exp = np.concatenate([np.ones(mask.sum()), np.zeros(mask.sum())])
    w_exp = np.concatenate([pos_w[mask], neg_w[mask]])
    w_exp = w_exp / np.mean(w_exp)

    clf = LogisticRegression(C=C, max_iter=500)
    clf.fit(X_exp, y_exp, sample_weight=w_exp)
    mu = np.clip(clf.predict_proba(X)[:, 1], 0.05, 0.90)
    league_rate = float(pos_w.sum() / max(attempts.sum(), 1.0))
    return mu, league_rate


@dataclass
class PlayerShootingPriors:
    """Lookup table of leak-free Empirical Bayes shooting probabilities per canonical player ID."""

    table: pd.DataFrame  # indexed by canonical_player_id
    league_zone_rates: Dict[str, float]
    zone_kappas: Dict[str, float]
    cns_three_logit_delta: float
    cns_two_logit_delta: float
    zones: Tuple[str, ...] = ZONES_8
    sigma_ang_deg: float = 8.0

    def __post_init__(self) -> None:
        self.n_zones = len(self.zones)
        self._cache: Dict[Tuple[int, str, bool], float] = {}
        self._agnostic_cache: Dict[Tuple[str, bool], float] = {}
        for z in self.zones:
            base_l = self.league_zone_rates.get(z, 0.40)
            for cns in (True, False):
                if z in THREE_PT_ZONES:
                    adj = (0.35 if cns else -0.65) * self.cns_three_logit_delta
                elif z == "rim":
                    adj = (0.38 if cns else -0.42) * float(np.clip(self.cns_two_logit_delta, -0.3, 0.9))
                elif z == "paint_non_ra":
                    adj = 0.07 if cns else -0.07
                else:  # mid_range
                    adj = 0.04 if cns else -0.03
                self._agnostic_cache[(z, cns)] = float(expit(logit(np.clip(base_l, 0.03, 0.95)) + adj))

        for pid, row in self.table.iterrows():
            ipid = int(pid)
            d3 = float(row["eb_cns_3_delta"])
            d2 = float(np.clip(row["eb_cns_2_delta"], -0.3, 0.9))
            for z in self.zones:
                bp = float(row[f"eb_{z}"])
                lbp = float(logit(np.clip(bp, 0.03, 0.95)))
                for cns in (True, False):
                    if z in THREE_PT_ZONES:
                        adj = (0.35 if cns else -0.65) * d3
                    elif z == "rim":
                        adj = (0.38 if cns else -0.42) * d2
                    elif z == "paint_non_ra":
                        adj = 0.07 if cns else -0.07
                    else:  # mid_range
                        adj = 0.04 if cns else -0.03
                    self._cache[(ipid, z, cns)] = float(expit(lbp + adj))

        # Precompute (n_zones,) prior FG% vectors per (player_id, cns) for fast smooth blending
        self._vec_cache: Dict[Tuple[int, bool], np.ndarray] = {}
        self._agnostic_vec: Dict[bool, np.ndarray] = {
            cns: np.array([self._agnostic_cache[(z, cns)] for z in self.zones], dtype=np.float64)
            for cns in (True, False)
        }
        for pid in self.table.index:
            ipid = int(pid)
            for cns in (True, False):
                self._vec_cache[(ipid, cns)] = np.array(
                    [self._cache[(ipid, z, cns)] for z in self.zones], dtype=np.float64
                )

    def get_zone_vec(self, player_id: int, catch_and_shoot: bool = True, player_agnostic: bool = False) -> np.ndarray:
        """Return (n_zones,) prior FG% vector across `self.zones` for one player & C&S flag."""
        if player_agnostic:
            return self._agnostic_vec[bool(catch_and_shoot)]
        v = self._vec_cache.get((int(player_id), bool(catch_and_shoot)))
        return v if v is not None else self._agnostic_vec[bool(catch_and_shoot)]

    def get_smooth_probs_at_xy(
        self,
        player_ids: np.ndarray,
        xy: np.ndarray,
        catch_and_shoot: np.ndarray,
        player_agnostic: bool = False,
    ) -> np.ndarray:
        """Compute smooth spatially blended shooting priors at arbitrary (x, y) coordinates."""
        pts = np.atleast_2d(np.asarray(xy, dtype=np.float64))
        w = compute_smooth_zone_weights(
            pts[:, 0], pts[:, 1], n_zones=self.n_zones, sigma_ang_deg=self.sigma_ang_deg
        )
        n = len(pts)
        pids = np.asarray(player_ids)
        cns_arr = np.asarray(catch_and_shoot, dtype=bool)
        if len(pids) == 1 and n > 1:
            vec = self.get_zone_vec(int(pids[0]), bool(cns_arr[0]), player_agnostic=player_agnostic)
            return w @ vec
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            vec = self.get_zone_vec(int(pids[i]), bool(cns_arr[i]), player_agnostic=player_agnostic)
            out[i] = float(np.dot(w[i], vec))
        return out

    def get_zone_prob(
        self,
        player_id: int,
        zone: str,
        catch_and_shoot: bool = True,
        player_agnostic: bool = False,
    ) -> float:
        """Return prior FG% for player in `zone` (adjusted for catch-and-shoot vs off-dribble)."""
        if player_agnostic:
            return self._agnostic_cache.get((zone, catch_and_shoot), 0.40)
        val = self._cache.get((int(player_id), zone, catch_and_shoot))
        if val is not None:
            return val
        return self._agnostic_cache.get((zone, catch_and_shoot), 0.40)

    def get_zone_probs_vectorized(
        self,
        player_ids: np.ndarray,
        zones: np.ndarray,
        catch_and_shoot: np.ndarray,
        player_agnostic: bool = False,
    ) -> np.ndarray:
        """Fast vectorized lookup for arrays of (player_id, zone, catch_and_shoot)."""
        n = len(player_ids)
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            out[i] = self.get_zone_prob(
                int(player_ids[i]),
                str(zones[i]),
                bool(catch_and_shoot[i]),
                player_agnostic=player_agnostic,
            )
        return out

    def get_player_zone_dict(self, player_id: int) -> Dict[str, float]:
        """Return dict of zone -> EB FG% (before C&S adjustment)."""
        if player_id not in self.table.index:
            return dict(self.league_zone_rates)
        row = self.table.loc[player_id]
        return {z: float(row[f"eb_{z}"]) for z in self.zones}


REGION_TO_Z8 = {
    "ra": "rim",
    "key": "paint_non_ra",
    "left corner two": "mid_range",
    "right corner two": "mid_range",
    "left wing two": "mid_range",
    "right wing two": "mid_range",
    "middle two": "mid_range",
    "left corner three": "corner_3_left",
    "right corner three": "corner_3_right",
    "left wing three": "wing_3_left",
    "right wing three": "wing_3_right",
    "middle three": "top_3",
}

SPECIAL_REGIONS = {"far", "backcourt", "other"}

Z8_TO_Z5 = {
    "rim": "rim",
    "paint_non_ra": "paint_non_ra",
    "mid_range": "mid_range",
    "corner_3_left": "corner_3",
    "corner_3_right": "corner_3",
    "wing_3_left": "above_break_3",
    "wing_3_right": "above_break_3",
    "top_3": "above_break_3",
}


def _aggregate_heldout_events(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
) -> pd.DataFrame:
    """Count held-out 10-game FGA/FGM across ALL 8 & 5 zones (FIBA convention) and FT per player.

    Uses SkillCorner's recorded `region` field first (matching the 293-game aggregate CSV zone
    definitions identically), falling back to `(x, y)` coordinates only when `region` is missing.
    """
    glist = list(games)
    rows = []
    for g in glist:
        for s in g.events.get("shots", []):
            # Match FIBA/aggregate convention: fouled misses are NOT counted as FGA
            if s.get("fouled") and not s.get("outcome"):
                continue
            reg = s.get("region")
            if reg in SPECIAL_REGIONS:
                # SkillCorner aggregates track `far`/`backcourt`/`other` in separate catch-all columns,
                # so keep them in global totals without subtracting from ordinary 8/5 shooting zones.
                z8 = None
            elif reg is not None:
                z8 = REGION_TO_Z8.get(reg)
            else:
                loc = s.get("location")
                if loc and loc[0] is not None and loc[1] is not None:
                    z8 = str(classify_court_zone(np.array([loc[0]]), np.array([loc[1]]), n_zones=8)[0])
                    # Enforce recorded 2PT vs 3PT label if coordinate sits on boundary
                    if bool(s.get("three")) and z8 not in THREE_PT_ZONES:
                        z8 = "top_3"
                    elif (not bool(s.get("three"))) and z8 in THREE_PT_ZONES:
                        z8 = "mid_range"
                else:
                    # Missing location maps to SkillCorner's catch-all `other` zone, not ordinary zones
                    z8 = None
            z5 = Z8_TO_Z5.get(z8) if z8 is not None else None
            pid = dataset.canon_id(s["shooterId"])
            rows.append({
                "canonical_player_id": pid,
                "z8": z8,
                "z5": z5,
                "three": bool(s.get("three")),
                "cns": bool(s.get("catchAndShoot")),
                "made": int(bool(s.get("outcome"))),
            })

    ft_rows = []
    gp_counts: Dict[int, int] = {}
    for g in glist:
        seen_in_game: set[int] = set()
        if len(g.home_ids):
            seen_in_game.update(int(x) for x in np.unique(g.home_ids))
        if len(g.away_ids):
            seen_in_game.update(int(x) for x in np.unique(g.away_ids))
        for s in g.events.get("shots", []):
            pid = dataset.canon_id(s.get("shooterId"))
            if pid is not None:
                seen_in_game.add(int(pid))
        for ft in g.events.get("free_throws", []):
            pid = dataset.canon_id(ft.get("shooterId") or ft.get("playerId"))
            if pid is None:
                continue
            seen_in_game.add(int(pid))
            ft_rows.append({
                "canonical_player_id": pid,
                "ft_att": 1,
                "ft_made": int(bool(ft.get("outcome"))),
            })
        for pid in seen_in_game:
            if pid > 0:
                gp_counts[pid] = gp_counts.get(pid, 0) + 1

    if not rows and not ft_rows and not gp_counts:
        return pd.DataFrame(columns=["canonical_player_id"]).set_index("canonical_player_id")

    if rows:
        sdf = pd.DataFrame(rows)
        agg = sdf.groupby("canonical_player_id").agg(
            ho_attempts=("made", "size"),
            ho_mades=("made", "sum"),
            ho_three_att=("three", "sum"),
            ho_three_made=("made", lambda x: int(x[sdf.loc[x.index, "three"]].sum())),
            ho_cns_att=("cns", "sum"),
            ho_cns_made=("made", lambda x: int(x[sdf.loc[x.index, "cns"]].sum())),
            ho_cns_3_att=("cns", lambda x: int((x & sdf.loc[x.index, "three"]).sum())),
            ho_cns_3_made=("made", lambda x: int(x[sdf.loc[x.index, "cns"] & sdf.loc[x.index, "three"]].sum())),
            ho_od_3_att=("cns", lambda x: int(((~x) & sdf.loc[x.index, "three"]).sum())),
            ho_od_3_made=("made", lambda x: int(x[(~sdf.loc[x.index, "cns"]) & sdf.loc[x.index, "three"]].sum())),
            ho_cns_2_att=("cns", lambda x: int((x & (~sdf.loc[x.index, "three"])).sum())),
            ho_cns_2_made=("made", lambda x: int(x[sdf.loc[x.index, "cns"] & (~sdf.loc[x.index, "three"])].sum())),
            ho_od_2_att=("cns", lambda x: int(((~x) & (~sdf.loc[x.index, "three"])).sum())),
            ho_od_2_made=("made", lambda x: int(x[(~sdf.loc[x.index, "cns"]) & (~sdf.loc[x.index, "three"])].sum())),
        )
        for z in ZONES_8:
            sub = sdf[sdf["z8"] == z].groupby("canonical_player_id")["made"].agg(["size", "sum"])
            agg[f"ho_{z}_att"] = sub["size"].reindex(agg.index).fillna(0).astype(int)
            agg[f"ho_{z}_made"] = sub["sum"].reindex(agg.index).fillna(0).astype(int)
        for z in ("corner_3", "above_break_3"):
            sub = sdf[sdf["z5"] == z].groupby("canonical_player_id")["made"].agg(["size", "sum"])
            agg[f"ho_{z}_att"] = sub["size"].reindex(agg.index).fillna(0).astype(int)
            agg[f"ho_{z}_made"] = sub["sum"].reindex(agg.index).fillna(0).astype(int)
    else:
        zero_cols = [
            "ho_attempts", "ho_mades", "ho_three_att", "ho_three_made",
            "ho_cns_att", "ho_cns_made", "ho_cns_3_att", "ho_cns_3_made",
            "ho_od_3_att", "ho_od_3_made", "ho_cns_2_att", "ho_cns_2_made",
            "ho_od_2_att", "ho_od_2_made",
        ]
        for z in (*ZONES_8, "corner_3", "above_break_3"):
            zero_cols.extend([f"ho_{z}_att", f"ho_{z}_made"])
        agg = pd.DataFrame(columns=zero_cols, dtype=int)
        agg.index.name = "canonical_player_id"

    # Outer-join all held-out FT shooters and tracked players so FT-only or 0-FGA players
    # still have their held-out free throws and games_played strictly subtracted.
    ftdf = pd.DataFrame(ft_rows).groupby("canonical_player_id").sum() if ft_rows else pd.DataFrame(columns=["ft_att", "ft_made"])
    all_pids = sorted(set(agg.index.tolist()) | set(ftdf.index.tolist()) | set(gp_counts.keys()))
    agg = agg.reindex(all_pids).fillna(0).astype(int)
    agg.index.name = "canonical_player_id"
    if not ftdf.empty:
        agg["ho_ft_att"] = ftdf["ft_att"].reindex(agg.index).fillna(0).astype(int)
        agg["ho_ft_made"] = ftdf["ft_made"].reindex(agg.index).fillna(0).astype(int)
    else:
        agg["ho_ft_att"] = 0
        agg["ho_ft_made"] = 0
    agg["ho_games_played"] = [int(gp_counts.get(int(pid), 0)) for pid in agg.index]

    return agg


def build_leave_out_priors(
    dataset: SkillCornerDataset,
    held_out_games: Iterable[GameBundle],
    subtract_held_out: bool = True,
    method: str = "direct",
    n_zones: int = 8,
    sigma_ang_deg: float = 8.0,
) -> PlayerShootingPriors:
    """Build Hierarchical Empirical Bayes player shooting priors from 293-game ACB aggregates.

    Defaults to **8 pre-binned SkillCorner court zones with smooth spatial blending** (`n_zones=8`)
    and `method='direct'` (shrunk FT%, 3-point attempt rate, rim rate, catch-and-shoot share,
    log 3PA/game). Also supports `n_zones=5` and alternative baseline methods (`'nmf5'`, `'nmf8'`,
    `'plain'`, `'knn'`) for controlled out-of-sample model comparisons.

    When `subtract_held_out=True` (default), strictly subtracts all shots and free throws from
    `held_out_games` across every zone and split so the 283-game priors have zero target leakage.
    """
    if n_zones not in (5, 8):
        raise ValueError(f"n_zones must be 5 or 8, got {n_zones}")
    active_zones = ZONES_8 if n_zones == 8 else ZONES_5
    active_col_map = ZONE_8_COL_MAP if n_zones == 8 else ZONE_5_COL_MAP

    aggs = dataset.load_aggregates()
    shots_raw = aggs["shots"]
    s_team = shots_raw[shots_raw["team_name"] != "total"].copy()

    sum_cols = [
        "games_played",
        "attempts",
        "mades",
        "three_attempts",
        "three_mades",
        "two_attempts",
        "two_mades",
        "ft_attempts",
        "ft_mades",
        "cns_attempts",
        "cns_mades",
        "cns_three_attempts",
        "cns_three_mades",
        "cns_two_attempts",
        "cns_two_mades",
        "od_attempts",
        "od_mades",
        "od_three_attempts",
        "od_three_mades",
        "od_two_attempts",
        "od_two_mades",
    ]
    for cmap in (ZONE_8_COL_MAP, ZONE_5_COL_MAP):
        for att_c, made_c in cmap.values():
            sum_cols.extend([att_c, made_c])

    agg_spec = {c: "sum" for c in dict.fromkeys(sum_cols) if c in s_team.columns}
    agg_spec["player_name"] = "first"
    agg_spec["team_name"] = lambda x: " / ".join(dict.fromkeys(x))
    df = s_team.groupby("canonical_player_id").agg(agg_spec)

    # Strictly subtract held-out 10 games across games_played, all 8/5 zones, C&S/OD splits, and FTs
    if subtract_held_out:
        ho = _aggregate_heldout_events(held_out_games, dataset).reindex(df.index).fillna(0)
        df["games_played"] = np.maximum(0, df["games_played"] - ho["ho_games_played"])
        df["attempts"] = np.maximum(0, df["attempts"] - ho["ho_attempts"])
        df["mades"] = np.clip(df["mades"] - ho["ho_mades"], 0, df["attempts"])
        df["three_attempts"] = np.maximum(0, df["three_attempts"] - ho["ho_three_att"])
        df["three_mades"] = np.clip(df["three_mades"] - ho["ho_three_made"], 0, df["three_attempts"])
        df["two_attempts"] = np.maximum(0, df["attempts"] - df["three_attempts"])
        df["two_mades"] = np.clip(df["mades"] - df["three_mades"], 0, df["two_attempts"])
        df["ft_attempts"] = np.maximum(0, df["ft_attempts"] - ho["ho_ft_att"])
        df["ft_mades"] = np.clip(df["ft_mades"] - ho["ho_ft_made"], 0, df["ft_attempts"])
        df["cns_attempts"] = np.maximum(0, df["cns_attempts"] - ho["ho_cns_att"])
        df["cns_mades"] = np.clip(df["cns_mades"] - ho["ho_cns_made"], 0, df["cns_attempts"])
        df["cns_three_attempts"] = np.maximum(0, df["cns_three_attempts"] - ho["ho_cns_3_att"])
        df["cns_three_mades"] = np.clip(df["cns_three_mades"] - ho["ho_cns_3_made"], 0, df["cns_three_attempts"])
        df["od_three_attempts"] = np.maximum(0, df["od_three_attempts"] - ho["ho_od_3_att"])
        df["od_three_mades"] = np.clip(df["od_three_mades"] - ho["ho_od_3_made"], 0, df["od_three_attempts"])
        df["cns_two_attempts"] = np.maximum(0, df["cns_two_attempts"] - ho["ho_cns_2_att"])
        df["cns_two_mades"] = np.clip(df["cns_two_mades"] - ho["ho_cns_2_made"], 0, df["cns_two_attempts"])
        df["od_two_attempts"] = np.maximum(0, df["od_two_attempts"] - ho["ho_od_2_att"])
        df["od_two_mades"] = np.clip(df["od_two_mades"] - ho["ho_od_2_made"], 0, df["od_two_attempts"])
        df["od_attempts"] = np.maximum(0, df["attempts"] - df["cns_attempts"])
        df["od_mades"] = np.clip(df["mades"] - df["cns_mades"], 0, df["od_attempts"])
        for z, (att_c, made_c) in {**ZONE_8_COL_MAP, **ZONE_5_COL_MAP}.items():
            df[att_c] = np.maximum(0, df[att_c] - ho[f"ho_{z}_att"])
            df[made_c] = np.clip(df[made_c] - ho[f"ho_{z}_made"], 0, df[att_c])

    # Auxiliary shooting-profile signals (strictly from the 283-game leave-out data)
    league_ft = float(df["ft_mades"].sum() / max(df["ft_attempts"].sum(), 1.0))
    df["eb_ft_pct"] = (df["ft_mades"] + 25.0 * league_ft) / (df["ft_attempts"] + 25.0)

    total_att = df["attempts"].values.astype(np.float64)
    league_3par = float(df["three_attempts"].sum() / max(total_att.sum(), 1.0))
    league_rimar = float(df["zone_restricted_area_attempts"].sum() / max(total_att.sum(), 1.0))
    league_cns_share = float(df["cns_attempts"].sum() / max(total_att.sum(), 1.0))

    df["three_par"] = (df["three_attempts"] + 20.0 * league_3par) / (total_att + 20.0)
    df["rim_ar"] = (df["zone_restricted_area_attempts"] + 20.0 * league_rimar) / (total_att + 20.0)
    df["cns_share"] = (df["cns_attempts"] + 20.0 * league_cns_share) / (total_att + 20.0)
    df["three_att_pg"] = np.log1p(df["three_attempts"] / np.maximum(df["games_played"], 1.0))

    z5_att_cols = [ZONE_5_COL_MAP[z][0] for z in ZONES_5]
    l_diet5 = np.array([df[c].sum() for c in z5_att_cols], dtype=np.float64) / max(total_att.sum(), 1.0)
    diet5 = (
        np.column_stack([df[c].values.astype(np.float64) for c in z5_att_cols]) + 15.0 * l_diet5[None, :]
    ) / (total_att[:, None] + 15.0)

    z8_att_cols = [ZONE_8_COL_MAP[z][0] for z in ZONES_8]
    z8_vals = np.column_stack([df[c].values.astype(np.float64) for c in z8_att_cols])
    l_diet8 = z8_vals.sum(axis=0) / max(z8_vals.sum(), 1.0)
    diet8 = (z8_vals + 15.0 * l_diet8[None, :]) / (z8_vals.sum(axis=1, keepdims=True) + 15.0)

    if method == "direct":
        raw_X = np.column_stack([
            df["eb_ft_pct"].values,
            df["three_par"].values,
            df["rim_ar"].values,
            df["cns_share"].values,
            df["three_att_pg"].values,
        ])
    elif method == "nmf5":
        W_nmf = NMF(n_components=4, init="nndsvda", random_state=42, max_iter=1000).fit_transform(diet5)
        raw_X = np.column_stack([df["eb_ft_pct"].values, df["cns_share"].values, df["three_att_pg"].values, W_nmf])
    elif method == "nmf8":
        W_nmf8 = NMF(n_components=4, init="nndsvda", random_state=42, max_iter=1000).fit_transform(diet8)
        raw_X = np.column_stack([df["eb_ft_pct"].values, df["cns_share"].values, df["three_att_pg"].values, W_nmf8])
    elif method in ("plain", "knn"):
        raw_X = np.column_stack([df["eb_ft_pct"].values, df["cns_share"].values, df["three_att_pg"].values, diet8])
    else:
        raise ValueError(f"Unknown prior method: {method}")

    X_std = (raw_X - raw_X.mean(axis=0)) / np.maximum(raw_X.std(axis=0), 1e-6)

    league_zone_rates: Dict[str, float] = {}
    zone_kappas: Dict[str, float] = {}

    if method == "plain":
        for z in active_zones:
            att_c, made_c = active_col_map[z]
            att = df[att_c].values.astype(np.float64)
            mades = df[made_c].values.astype(np.float64)
            l_rate = float(mades.sum() / max(att.sum(), 1.0))
            mu_z = np.full(len(df), l_rate, dtype=np.float64)
            kappa_z = _estimate_eb_kappa(mades, att, mu_z, KAPPA_BOUNDS[z])
            df[f"prior_mu_{z}"] = mu_z
            df[f"eb_{z}"] = (mades + kappa_z * mu_z) / (att + kappa_z)
            league_zone_rates[z] = l_rate
            zone_kappas[z] = kappa_z
    elif method == "knn":
        nn = NearestNeighbors(n_neighbors=26, metric="euclidean").fit(X_std)
        dists_nn, idxs_nn = nn.kneighbors(X_std)
        w_nn = np.exp(-0.5 * (dists_nn[:, 1:] / np.maximum(np.median(dists_nn[:, 1:]), 1e-3)) ** 2)
        for z in active_zones:
            att_c, made_c = active_col_map[z]
            att = df[att_c].values.astype(np.float64)
            mades = df[made_c].values.astype(np.float64)
            l_rate = float(mades.sum() / max(att.sum(), 1.0))
            peer_mad = np.sum(w_nn * mades[idxs_nn[:, 1:]], axis=1)
            peer_att = np.sum(w_nn * att[idxs_nn[:, 1:]], axis=1)
            mu_z = (peer_mad + 15.0 * l_rate) / (peer_att + 15.0)
            kappa_z = _estimate_eb_kappa(mades, att, mu_z, KAPPA_BOUNDS[z])
            df[f"prior_mu_{z}"] = mu_z
            df[f"eb_{z}"] = (mades + kappa_z * mu_z) / (att + kappa_z)
            league_zone_rates[z] = l_rate
            zone_kappas[z] = kappa_z
    else:
        # Two-level hierarchical parametric prior regression (direct / nmf5 / nmf8):
        # Level 1: overall 3PT skill prior mu_3pt from shooting profile
        mu_3pt, league_3pt = _fit_weighted_binomial_prior_mean(
            X_std, df["three_mades"].values, df["three_attempts"].values, C=0.5
        )
        kappa_3pt = _estimate_eb_kappa(df["three_mades"].values, df["three_attempts"].values, mu_3pt, (25.0, 250.0))
        df["prior_mu_three_all"] = mu_3pt
        df["eb_three_all"] = (df["three_mades"] + kappa_3pt * mu_3pt) / (df["three_attempts"] + kappa_3pt)

        tot3_att = df["three_attempts"].values.astype(np.float64)
        tot3_mad = df["three_mades"].values.astype(np.float64)

        for z in active_zones:
            att_c, made_c = active_col_map[z]
            att = df[att_c].values.astype(np.float64)
            mades = df[made_c].values.astype(np.float64)
            if z in THREE_PT_ZONES:
                # Level 2: borrow strength from player's OTHER 3PT zones + mu_3pt, shifted by league subzone difficulty
                l_rate = float(mades.sum() / max(att.sum(), 1.0))
                shift = float(logit(np.clip(l_rate, 0.05, 0.90)) - logit(np.clip(league_3pt, 0.05, 0.90)))
                o_att = np.maximum(0.0, tot3_att - att)
                o_mades = np.clip(tot3_mad - mades, 0.0, o_att)
                eb_other_3 = (o_mades + kappa_3pt * mu_3pt) / (o_att + kappa_3pt)
                mu_z = expit(logit(np.clip(eb_other_3, 0.05, 0.90)) + shift)
            elif z == "mid_range":
                # Borrow jump-shooting ability from overall 3PT skill shifted by league mid-range vs 3PT offset,
                # avoiding selection bias that otherwise overrates 0-attempt non-shooting bigs from mid-range.
                l_rate = float(mades.sum() / max(att.sum(), 1.0))
                mid_shift = float(logit(np.clip(l_rate, 0.05, 0.90)) - logit(np.clip(league_3pt, 0.05, 0.90)))
                mu_z = expit(logit(np.clip(df["eb_three_all"].values, 0.05, 0.90)) + mid_shift)
            else:
                mu_z, l_rate = _fit_weighted_binomial_prior_mean(X_std, mades, att, C=0.5)
            kappa_z = _estimate_eb_kappa(mades, att, mu_z, KAPPA_BOUNDS[z])
            df[f"prior_mu_{z}"] = mu_z
            df[f"eb_{z}"] = (mades + kappa_z * mu_z) / (att + kappa_z)
            league_zone_rates[z] = l_rate
            zone_kappas[z] = kappa_z

    # Always provide summary columns `eb_corner_3` and `eb_above_break_3` for convenient scouting display
    if n_zones == 8:
        w_cl = float(df["zone_corner_3_left_attempts"].sum())
        w_cr = float(df["zone_corner_3_right_attempts"].sum())
        df["eb_corner_3"] = (w_cl * df["eb_corner_3_left"] + w_cr * df["eb_corner_3_right"]) / max(w_cl + w_cr, 1.0)
        w_wl = float(df["zone_wing_3_left_attempts"].sum())
        w_wr = float(df["zone_wing_3_right_attempts"].sum())
        w_tp = float(df["zone_top_3_attempts"].sum())
        df["eb_above_break_3"] = (
            w_wl * df["eb_wing_3_left"] + w_wr * df["eb_wing_3_right"] + w_tp * df["eb_top_3"]
        ) / max(w_wl + w_wr + w_tp, 1.0)

    # League-level C&S vs off-dribble logit deltas + player-specific shrunk delta
    cns3_rate = df["cns_three_mades"].sum() / max(df["cns_three_attempts"].sum(), 1.0)
    od3_rate = df["od_three_mades"].sum() / max(df["od_three_attempts"].sum(), 1.0)
    cns2_rate = df["cns_two_mades"].sum() / max(df["cns_two_attempts"].sum(), 1.0)
    od2_rate = df["od_two_mades"].sum() / max(df["od_two_attempts"].sum(), 1.0)

    cns_3_delta = float(logit(np.clip(cns3_rate, 0.05, 0.90)) - logit(np.clip(od3_rate, 0.05, 0.90)))
    cns_2_delta = float(logit(np.clip(cns2_rate, 0.05, 0.90)) - logit(np.clip(od2_rate, 0.05, 0.90)))

    p_cns3 = (df["cns_three_mades"] + 60.0 * cns3_rate) / (df["cns_three_attempts"] + 60.0)
    p_od3 = (df["od_three_mades"] + 60.0 * od3_rate) / (df["od_three_attempts"] + 60.0)
    df["eb_cns_3_delta"] = logit(np.clip(p_cns3, 0.05, 0.90)) - logit(np.clip(p_od3, 0.05, 0.90))

    p_cns2 = (df["cns_two_mades"] + 60.0 * cns2_rate) / (df["cns_two_attempts"] + 60.0)
    p_od2 = (df["od_two_mades"] + 60.0 * od2_rate) / (df["od_two_attempts"] + 60.0)
    df["eb_cns_2_delta"] = logit(np.clip(p_cns2, 0.05, 0.90)) - logit(np.clip(p_od2, 0.05, 0.90))

    return PlayerShootingPriors(
        table=df,
        league_zone_rates=league_zone_rates,
        zone_kappas=zone_kappas,
        cns_three_logit_delta=cns_3_delta,
        cns_two_logit_delta=cns_2_delta,
        zones=active_zones,
        sigma_ang_deg=sigma_ang_deg,
    )
