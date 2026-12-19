"""Downstream Scouting & Tactical Applications built on the Wide Open Spaces xPts Engine.

Computes four coach-ready evaluation suites across all 10 tracking+event games (plus full-season
293-game shooting POE cross-check):
  1. Passer Creation & Vision (delta xPts created on passes + choice vs best open teammate)
  2. Shooter Skill & Consistency (Points Over Expected: player-agnostic vs player-prior + 293-game POE)
  3. Defender Closeout Value (in-flight erase t_pass->t_catch + post-catch contest - blowby penalty + dPOE)
  4. Pick-and-Roll Floor Value Creation (Guard + Screener + Weak-Side Gravity across direct & indirect picks)
"""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd

from .data import FPS, GameBundle, SkillCornerDataset, is_low_confidence_frame, is_three_pointer
from .priors import PlayerShootingPriors, build_leave_out_priors
from .xpts import OpenSpacesModel, fit_open_spaces_model


def _global_player_directory(games: Iterable[GameBundle]) -> tuple[Dict[int, str], Dict[int, str], Dict[int, int]]:
    """Build canonical player_id -> (name, team_name, games_in_10g) maps across all loaded games."""
    names: Dict[int, str] = {}
    teams: Dict[int, str] = {}
    game_counts: Dict[int, set] = {}
    for g in games:
        tmap = {g.home_team_id: g.home_team_name, g.away_team_id: g.away_team_name}
        for pid, nm in g.player_names.items():
            names[pid] = nm
            tid = g.player_teams.get(pid)
            if tid in tmap:
                teams[pid] = tmap[tid]
        # Count distinct games where player actually appeared on court
        for cp in g.events.get("chance_players", []):
            pid = int(cp["playerId"])
            game_counts.setdefault(pid, set()).add(g.game_id)
    gcount = {pid: len(s) for pid, s in game_counts.items()}
    return names, teams, gcount


def _first_shot_frame_by_chance(g: GameBundle) -> Dict[str, int]:
    """Return earliest shot release frame (`startFrame`) for each `chanceId` in game `g`."""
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


def evaluate_passers(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify passer xPts creation and passing vision across all half-court passes."""
    p_names, p_teams, p_gcount = _global_player_directory(games)
    rows = []

    for g in games:
        for ps in g.events.get("passes", []):
            if ps.get("inbounds") or ps.get("backcourt"):
                continue
            passer_id = dataset.canon_id(ps.get("passerId"))
            if passer_id is None:
                continue
            complete = bool(ps.get("complete"))
            turnover = bool(ps.get("turnover"))
            if not (complete or turnover):
                continue

            sf, ef = int(ps["startFrame"]), int(ps["endFrame"])
            off_tid = int(ps["offTeamId"])
            fr_s = g.get_oriented_frame(sf, off_tid, skip_low_confidence=True)
            if fr_s is None:
                continue

            ev_s = model.evaluate_frame_players(fr_s, ball_handler_id=passer_id)
            bh_idx = ev_s["bh_idx"]
            passer_xpts = float(ev_s["xpts_now"][bh_idx])
            passer_xpts_cns = model.evaluate_single_shot_context(
                passer_id, fr_s["off_xy"][bh_idx], fr_s["def_xy"], fr_s["def_vxy"],
                catch_and_shoot=True, player_agnostic=False,
            )
            team_blep_rel = model.compute_team_ep(
                ev_s["xpts_pass"], bh_idx, ev_s["pass_prob"], voronoi_share=ev_s["voronoi_share"]
            )[0]
            # Best open teammate available at pass release (excluding passer)
            tm_mask = np.arange(5) != bh_idx
            tm_xpts_pass = ev_s["xpts_pass"][tm_mask]
            best_tm_xpts = float(np.max(tm_xpts_pass)) if len(tm_xpts_pass) else 0.0

            rec_id = dataset.canon_id(ps.get("receiverId")) if complete else None
            if complete and rec_id == passer_id:
                continue  # filter known self-pass marking noise

            chosen_release_xpts = np.nan
            rec_catch_xpts = np.nan
            rec_catch_xpts_ag = np.nan
            team_blep_catch = np.nan
            if complete and rec_id is not None:
                m_r = np.where(ev_s["off_ids"] == rec_id)[0]
                if len(m_r):
                    chosen_release_xpts = float(ev_s["xpts_pass"][m_r[0]])
                fr_e = g.get_oriented_frame(ef, off_tid, skip_low_confidence=True)
                if fr_e is not None:
                    ev_e = model.evaluate_frame_players(fr_e, ball_handler_id=rec_id)
                    m_re = np.where(ev_e["off_ids"] == rec_id)[0]
                    if len(m_re):
                        # Receiver's immediate C&S xPts at moment of catch
                        rec_catch_xpts = model.evaluate_single_shot_context(
                            rec_id, fr_e["off_xy"][m_re[0]], fr_e["def_xy"], fr_e["def_vxy"],
                            catch_and_shoot=True, player_agnostic=False,
                        )
                        rec_catch_xpts_ag = model.evaluate_single_shot_context(
                            rec_id, fr_e["off_xy"][m_re[0]], fr_e["def_xy"], fr_e["def_vxy"],
                            catch_and_shoot=True, player_agnostic=True,
                        )
                        team_blep_catch = model.compute_team_ep(
                            ev_e["xpts_pass"], int(m_re[0]), ev_e["pass_prob"], voronoi_share=ev_e["voronoi_share"]
                        )[0]

            # xPts created by completed pass: how much higher-value look receiver got vs passer had
            # (NaN when catch frame is missing/cutaway rather than artificially defaulting to 0.0)
            has_catch = bool(complete and np.isfinite(rec_catch_xpts))
            xpts_created = (rec_catch_xpts - passer_xpts) if has_catch else np.nan
            geom_xpts_created = (rec_catch_xpts - passer_xpts_cns) if has_catch else np.nan
            team_blep_delta = (team_blep_catch - team_blep_rel) if (has_catch and np.isfinite(team_blep_catch)) else np.nan
            # Net value including turnover cost (~1.05 pts lost possession EV)
            xpts_net = xpts_created if has_catch else (np.nan if complete else -(passer_xpts + 1.05))
            vision_gap = (chosen_release_xpts - best_tm_xpts) if np.isfinite(chosen_release_xpts) else np.nan
            found_best = bool(np.isfinite(vision_gap) and vision_gap >= -0.05)

            rows.append({
                "game_id": g.game_id,
                "pass_id": ps["id"],
                "passer_id": passer_id,
                "passer_name": p_names.get(passer_id, str(passer_id)),
                "team": p_teams.get(passer_id, ""),
                "receiver_id": rec_id,
                "complete": complete,
                "turnover": turnover,
                "assist_opp": bool(ps.get("assistOpp")),
                "led_to_shot": bool(ps.get("ledToShot")),
                "passer_xpts_rel": passer_xpts,
                "passer_xpts_cns_rel": passer_xpts_cns,
                "best_tm_xpts_rel": best_tm_xpts,
                "chosen_tm_xpts_rel": chosen_release_xpts,
                "rec_xpts_catch": rec_catch_xpts,
                "rec_xpts_catch_ag": rec_catch_xpts_ag,
                "xpts_created": xpts_created,
                "geom_xpts_created": geom_xpts_created,
                "team_blep_delta": team_blep_delta,
                "xpts_net": xpts_net,
                "vision_gap": vision_gap,
                "found_best_option": found_best,
                "high_value_look": bool(has_catch and rec_catch_xpts >= 1.10),
            })

    pass_df = pd.DataFrame(rows)
    if pass_df.empty:
        return pass_df, pd.DataFrame()

    lb = pass_df.groupby(["passer_id", "passer_name", "team"], as_index=False).agg(
        passes=("pass_id", "count"),
        completions=("complete", "sum"),
        turnovers=("turnover", "sum"),
        assist_opps=("assist_opp", "sum"),
        high_value_looks=("high_value_look", "sum"),
        total_xpts_created=("xpts_created", "sum"),
        mean_xpts_created=("xpts_created", "mean"),
        total_geom_xpts_created=("geom_xpts_created", "sum"),
        mean_geom_xpts_created=("geom_xpts_created", "mean"),
        mean_team_blep_delta=("team_blep_delta", "mean"),
        total_xpts_net=("xpts_net", "sum"),
        mean_rec_xpts=("rec_xpts_catch", "mean"),
        mean_vision_gap=("vision_gap", "mean"),
        pct_optimal_target=("found_best_option", "mean"),
    )
    lb["games_10g"] = lb["passer_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    lb["xpts_created_per_game"] = lb["total_xpts_created"] / lb["games_10g"]
    lb["xpts_created_per_100p"] = lb["mean_xpts_created"] * 100.0
    lb = lb.sort_values("xpts_created_per_game", ascending=False).reset_index(drop=True)
    return pass_df, lb


def evaluate_shooters(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 10-game tracking POE (agnostic & vs-prior) + 293-game full-season ACB POE."""
    _, p_teams, p_gcount = _global_player_directory(games)
    st = model.shot_table.copy()
    st["team"] = st["shooter_id"].map(lambda x: p_teams.get(x, ""))
    st["poe_agnostic"] = st["pts"] - st["oof_xpts_agnostic"]
    st["poe_vs_prior"] = st["pts"] - st["oof_xpts_full"]
    st["prior_skill_premium"] = st["oof_xpts_full"] - st["oof_xpts_agnostic"]

    # 10-game tracking shooter leaderboard (strict LOGO-CV out-of-fold xPts)
    lb_10 = st.groupby(["shooter_id", "shooter_name", "team"], as_index=False).agg(
        fga=("made", "count"),
        fgm=("made", "sum"),
        pts=("pts", "sum"),
        xpts_agnostic=("oof_xpts_agnostic", "sum"),
        xpts_full=("oof_xpts_full", "sum"),
        poe_agnostic=("poe_agnostic", "sum"),
        poe_vs_prior=("poe_vs_prior", "sum"),
        mean_shot_quality=("oof_xpts_agnostic", "mean"),
        mean_prior_premium=("prior_skill_premium", "mean"),
        poe_std=("poe_vs_prior", "std"),
    )
    lb_10["games_10g"] = lb_10["shooter_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    lb_10["mean_ep_release"] = lb_10["xpts_full"] / lb_10["fga"]
    lb_10["poe_per_shot_ag"] = lb_10["poe_agnostic"] / lb_10["fga"]
    lb_10["poe_per_shot_prior"] = lb_10["poe_vs_prior"] / lb_10["fga"]
    lb_10 = lb_10.sort_values("poe_agnostic", ascending=False).reset_index(drop=True)

    # 293-game full-season ACB Points Over Expected (8-zone expected PPS benchmark)
    aggs = dataset.load_aggregates()["shots"]
    s_team = aggs[aggs["team_name"] != "total"].copy()
    zone_cols = [
        ("rim", "zone_restricted_area_attempts", "zone_restricted_area_total_points"),
        ("paint", "zone_paint_non_ra_attempts", "zone_paint_non_ra_total_points"),
        ("mid", "zone_mid_range_attempts", "zone_mid_range_total_points"),
        ("c3l", "zone_corner_3_left_attempts", "zone_corner_3_left_total_points"),
        ("c3r", "zone_corner_3_right_attempts", "zone_corner_3_right_total_points"),
        ("w3l", "zone_wing_3_left_attempts", "zone_wing_3_left_total_points"),
        ("w3r", "zone_wing_3_right_attempts", "zone_wing_3_right_total_points"),
        ("top3", "zone_top_3_attempts", "zone_top_3_total_points"),
    ]
    z_pps = {}
    for zname, ac, pc in zone_cols:
        z_pps[zname] = float(s_team[pc].sum() / max(s_team[ac].sum(), 1.0))

    sum_cols = ["games_played", "attempts", "mades", "three_attempts", "three_mades", "total_points", "cl_open_attempts"]
    for _, ac, pc in zone_cols:
        sum_cols.extend([ac, pc])
    p293 = s_team.groupby("canonical_player_id", as_index=False).agg(
        {**{c: "sum" for c in sum_cols}, "player_name": "first", "team_name": lambda x: " / ".join(dict.fromkeys(x))}
    )
    p293["covered_zone_attempts"] = sum(p293[ac] for _, ac, _ in zone_cols)
    p293["xpts_zone_293"] = sum(p293[ac] * z_pps[zn] for zn, ac, _ in zone_cols)
    p293["actual_zone_pts_293"] = sum(p293[pc] for _, _, pc in zone_cols)
    p293["poe_293"] = p293["actual_zone_pts_293"] - p293["xpts_zone_293"]
    p293["poe_per_shot_293"] = p293["poe_293"] / p293["covered_zone_attempts"].replace(0, np.nan)
    p293["three_rate"] = p293["three_attempts"] / p293["attempts"].replace(0, np.nan)
    p293["open_share"] = p293["cl_open_attempts"] / p293["attempts"].replace(0, np.nan)
    # Export strictly derived scouting columns (omit raw SkillCorner source zone/box columns)
    derived_293_cols = [
        "canonical_player_id",
        "player_name",
        "team_name",
        "attempts",
        "covered_zone_attempts",
        "three_rate",
        "open_share",
        "xpts_zone_293",
        "actual_zone_pts_293",
        "poe_293",
        "poe_per_shot_293",
    ]
    p293 = p293[derived_293_cols].sort_values("poe_293", ascending=False).reset_index(drop=True)

    return lb_10, p293


def evaluate_closeout_defenders(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Quantify defensive closeout value (in-flight erase + post-catch contest - blowby penalty) & dPOE."""
    p_names, p_teams, p_gcount = _global_player_directory(games)
    co_rows = []

    # Calibrate empirical blowby drive penalty from all drives in the 10 games
    blowby_pts_list, no_blowby_pts_list = [], []
    for g in games:
        chance_pts = {c["id"]: float(c.get("ptsScored") or 0.0) for c in g.events.get("chances", [])}
        for dr in g.events.get("drives", []):
            pts = chance_pts.get(dr["chanceId"], 0.0)
            if dr.get("blowby"):
                blowby_pts_list.append(pts)
            else:
                no_blowby_pts_list.append(pts)
    blowby_penalty = max(
        0.10,
        float(np.mean(blowby_pts_list) - np.mean(no_blowby_pts_list)) if (blowby_pts_list and no_blowby_pts_list) else 0.25,
    )

    for g in games:
        # Map touchId -> drive blowby status & shot event (for authoritative 2PT/3PT shot label)
        drive_by_touch = {}
        for dr in g.events.get("drives", []):
            tid = dr.get("touchId")
            if tid:
                drive_by_touch[tid] = bool(dr.get("blowby"))

        shot_by_touch = {}
        shots_by_chance: Dict[str, list] = {}
        for sh in g.events.get("shots", []):
            if sh.get("touchId"):
                shot_by_touch[sh["touchId"]] = sh
            if sh.get("chanceId"):
                shots_by_chance.setdefault(str(sh["chanceId"]), []).append(sh)

        # Map chanceId -> completed passes for linking exact pass release frame
        passes_by_chance: Dict[str, list] = {}
        for ps in g.events.get("passes", []):
            if ps.get("complete"):
                passes_by_chance.setdefault(ps["chanceId"], []).append(ps)

        for co in g.events.get("closeouts", []):
            if co.get("startFrame") is None or co.get("endFrame") is None:
                continue
            sf, ef = int(co["startFrame"]), int(co["endFrame"])
            tf = int(co["touchFrame"]) if co.get("touchFrame") is not None else sf
            off_tid = int(co["offTeamId"])
            bhr_id = dataset.canon_id(co["ballhandlerId"])
            def_id = dataset.canon_id(co["ballhandlerDefId"])
            if bhr_id is None or def_id is None:
                continue

            fr_s = g.get_oriented_frame(sf, off_tid, skip_low_confidence=True)
            fr_t = g.get_oriented_frame(tf, off_tid, skip_low_confidence=True)
            fr_e = g.get_oriented_frame(ef, off_tid, skip_low_confidence=True)
            if fr_s is None or fr_t is None or fr_e is None:
                continue

            loc_t = co.get("location")
            m_bt = np.where(fr_t["off_ids"] == bhr_id)[0]
            m_be = np.where(fr_e["off_ids"] == bhr_id)[0]
            if not len(m_bt) or not len(m_be):
                continue
            bhr_xy_touch = np.array(loc_t, dtype=np.float64) if (loc_t and loc_t[0] is not None) else fr_t["off_xy"][m_bt[0]]
            bhr_xy_end = fr_e["off_xy"][m_be[0]]

            # Resolve authoritative 2PT/3PT label for shot-ending closeouts so zero boundary flips inflate erase
            is_shot_end = co.get("bhrAction") == "shot"
            sh_is3_override = None
            if is_shot_end:
                sh_match = shot_by_touch.get(co.get("touchId"))
                if sh_match is None:
                    for cand_sh in shots_by_chance.get(str(co.get("chanceId")), []):
                        if dataset.canon_id(cand_sh.get("shooterId")) == bhr_id and cand_sh.get("startFrame") is not None:
                            if abs(int(cand_sh["startFrame"]) - ef) <= 10:
                                sh_match = cand_sh
                                break
                if sh_match is not None and sh_match.get("three") is not None:
                    sh_is3_override = bool(sh_match["three"])

            # Evaluate shooter's player-specific C&S xPts at 3 checkpoints:
            # 1) At closeout start (pass release / defender starting position) assuming shooter catches at touch spot
            xpts_start = model.evaluate_single_shot_context(
                bhr_id, bhr_xy_touch, fr_s["def_xy"], fr_s["def_vxy"],
                catch_and_shoot=True, is_three_override=sh_is3_override,
            )
            # 2) At ball catch (touchFrame)
            xpts_touch = model.evaluate_single_shot_context(
                bhr_id, bhr_xy_touch, fr_t["def_xy"], fr_t["def_vxy"],
                catch_and_shoot=True, is_three_override=sh_is3_override,
            )
            # 3) At closeout end (shot release / endFrame) — plus fixed-spot variant isolating pure defender travel
            xpts_end = model.evaluate_single_shot_context(
                bhr_id, bhr_xy_end if is_shot_end else bhr_xy_touch, fr_e["def_xy"], fr_e["def_vxy"],
                catch_and_shoot=True, is_three_override=sh_is3_override,
            )
            xpts_end_fixed = model.evaluate_single_shot_context(
                bhr_id, bhr_xy_touch, fr_e["def_xy"], fr_e["def_vxy"],
                catch_and_shoot=True, is_three_override=sh_is3_override,
            )

            # Predict closeout arrival time & projected end distance using THIS defender's own (tau_i, v_i)
            m_ds = np.where(fr_s["def_ids"] == def_id)[0]
            dt_tot = max((ef - sf) / FPS, 0.04)
            dt_ball = max((tf - sf) / FPS, 0.0)
            actual_start_d = float(co["startDistance"]) if co.get("startDistance") is not None else np.nan
            actual_end_d = float(co["endDistance"]) if co.get("endDistance") is not None else np.nan
            pred_end_d = np.nan
            pred_t_close = np.nan
            if len(m_ds):
                d_sl = slice(m_ds[0], m_ds[0] + 1)
                d_id_arr = np.array([def_id])
                p_d, _, _ = model.closeout.project_defender_distances(
                    np.atleast_2d(bhr_xy_touch),
                    fr_s["def_xy"][d_sl],
                    fr_s["def_vxy"][d_sl],
                    np.array([dt_tot]),
                    def_ids=d_id_arr,
                )
                t_c, _ = model.closeout.predict_closeout_time(
                    np.atleast_2d(bhr_xy_touch),
                    fr_s["def_xy"][d_sl],
                    fr_s["def_vxy"][d_sl],
                    def_ids=d_id_arr,
                )
                pred_end_d = float(p_d[0])
                pred_t_close = float(t_c[0])

            # Check if defender got blown by on a drive following this closeout
            tid = co.get("touchId")
            is_blowby = bool(drive_by_touch.get(tid, False)) if tid else False
            bhr_action = str(co.get("bhrAction") or "other")

            erase_flight = xpts_start - xpts_touch
            erase_recovery = xpts_touch - xpts_end
            erase_total = xpts_start - xpts_end
            erase_fixed_spot = xpts_start - xpts_end_fixed
            net_value = erase_total - (blowby_penalty if is_blowby else 0.0)
            # Positive dist_closed_oe = defender arrived CLOSER than their own kinematic prediction
            dist_closed_oe = (pred_end_d - actual_end_d) if (np.isfinite(pred_end_d) and np.isfinite(actual_end_d)) else np.nan
            t_margin = (pred_t_close - dt_ball) if np.isfinite(pred_t_close) else np.nan

            co_rows.append({
                "game_id": g.game_id,
                "closeout_id": co["id"],
                "def_id": def_id,
                "def_name": p_names.get(def_id, str(def_id)),
                "def_team": p_teams.get(def_id, ""),
                "shooter_id": bhr_id,
                "shooter_name": p_names.get(bhr_id, str(bhr_id)),
                "bhr_action": bhr_action,
                "is_blowby": is_blowby,
                "start_dist": actual_start_d,
                "touch_dist": float(co["touchDistance"]) if co.get("touchDistance") is not None else np.nan,
                "end_dist": actual_end_d,
                "pred_end_dist": pred_end_d,
                "pred_closeout_time": pred_t_close,
                "ball_flight_time": dt_ball,
                "clean_window_s": t_margin,
                "dist_closed_oe": dist_closed_oe,
                "xpts_start": xpts_start,
                "xpts_touch": xpts_touch,
                "xpts_end": xpts_end,
                "erase_flight": erase_flight,
                "erase_recovery": erase_recovery,
                "erase_total": erase_total,
                "erase_fixed_spot": erase_fixed_spot,
                "net_closeout_val": net_value,
                "blowby_penalty_used": blowby_penalty,
            })

    co_df = pd.DataFrame(co_rows)
    co_lb = co_df.groupby(["def_id", "def_name", "def_team"], as_index=False).agg(
        closeouts=("closeout_id", "count"),
        mean_start_dist=("start_dist", "mean"),
        mean_end_dist=("end_dist", "mean"),
        mean_pred_closeout_time=("pred_closeout_time", "mean"),
        mean_clean_window_s=("clean_window_s", "mean"),
        mean_dist_closed_oe=("dist_closed_oe", "mean"),
        mean_erase_flight=("erase_flight", "mean"),
        mean_erase_recovery=("erase_recovery", "mean"),
        mean_erase_total=("erase_total", "mean"),
        mean_erase_fixed_spot=("erase_fixed_spot", "mean"),
        total_erase=("erase_total", "sum"),
        blowby_rate=("is_blowby", "mean"),
        total_net_closeout_val=("net_closeout_val", "sum"),
        mean_net_closeout_val=("net_closeout_val", "mean"),
        shot_deterred_rate=("bhr_action", lambda s: float((s != "shot").mean())),
    ).sort_values("total_net_closeout_val", ascending=False).reset_index(drop=True)

    co_lb["games_10g"] = co_lb["def_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    co_lb["net_closeout_val_per_game"] = co_lb["total_net_closeout_val"] / co_lb["games_10g"]
    co_lb = co_lb.sort_values("mean_net_closeout_val", ascending=False).reset_index(drop=True)

    # Shot-contest Defensive Points Under Expected (dPOE = xPts_full - actual_pts; positive = great defense!)
    st = model.shot_table.copy()
    st["def_team"] = st["closest_def_id"].map(lambda x: p_teams.get(x, ""))
    st["dpoe"] = st["oof_xpts_full"] - st["pts"]
    dpoe_lb = st.groupby(["closest_def_id", "closest_def_name", "def_team"], as_index=False).agg(
        shots_contested=("made", "count"),
        opp_fg_pct=("made", "mean"),
        opp_xpts_per_shot=("oof_xpts_full", "mean"),
        opp_pts_per_shot=("pts", "mean"),
        total_dpoe=("dpoe", "sum"),
        mean_dpoe=("dpoe", "mean"),
        mean_front_dist=("min_front_d", "mean"),
    )
    dpoe_lb["games_10g"] = dpoe_lb["closest_def_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    dpoe_lb = dpoe_lb.sort_values("mean_dpoe", ascending=False).reset_index(drop=True)

    return co_df, co_lb, dpoe_lb


def evaluate_pnr(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    horizon_s: float = 3.0,
    step_frames: int = 5,
) -> Dict[str, pd.DataFrame]:
    """Quantify Pick-and-Roll floor value lift for Ball Handler, Screener, and Weak-Side Gravity.

    Evaluates ALL picks (direct and indirect!) by tracking peak player-specific floor xPts over
    [pick.frame, pick.frame + horizon_s] at 5 Hz.
    """
    p_names, p_teams, p_gcount = _global_player_directory(games)
    rows = []

    for g in games:
        chance_end = {str(c["id"]): int(c["endFrame"]) for c in g.events.get("chances", []) if c.get("endFrame") is not None}
        chance_first_shot = _first_shot_frame_by_chance(g)
        chance_pts = {str(c["id"]): float(c.get("ptsScored") or 0.0) for c in g.events.get("chances", [])}

        for pk in g.events.get("picks", []):
            if pk.get("frame") is None:
                continue
            cid_s = str(pk["chanceId"])
            f0 = int(pk["frame"])
            # Strictly censor at first shot release frame to exclude post-release ball flight
            c_cap = chance_end.get(cid_s, f0 + int(horizon_s * FPS))
            if cid_s in chance_first_shot:
                c_cap = min(c_cap, chance_first_shot[cid_s])
            if f0 > c_cap:
                continue
            f_end = min(f0 + int(horizon_s * FPS), c_cap)
            off_tid = int(pk["offTeamId"])
            bh_id = dataset.canon_id(pk.get("ballhandlerId"))
            scr_id = dataset.canon_id(pk.get("screenerId"))
            if bh_id is None or scr_id is None:
                continue

            fr0 = g.get_oriented_frame(f0, off_tid, skip_low_confidence=True)
            if fr0 is None:
                continue
            ev0 = model.evaluate_frame_players(fr0, ball_handler_id=bh_id)
            m_bh0 = np.where(ev0["off_ids"] == bh_id)[0]
            m_sc0 = np.where(ev0["off_ids"] == scr_id)[0]
            if not len(m_bh0) or not len(m_sc0):
                continue

            bh_x0 = float(ev0["xpts_pass"][m_bh0[0]])
            sc_x0 = float(ev0["xpts_pass"][m_sc0[0]])
            ws_mask0 = (ev0["off_ids"] != bh_id) & (ev0["off_ids"] != scr_id)
            ws_x0 = float(np.max(ev0["xpts_pass"][ws_mask0])) if np.any(ws_mask0) else 0.0
            floor0 = float(np.max(ev0["xpts_pass"]))
            floor0_ag = float(np.max(ev0["xpts_pass_agnostic"]))
            team_ep0 = float(
                model.compute_team_ep(ev0["xpts_pass"], ev0["bh_idx"], ev0["pass_prob"], voronoi_share=ev0["voronoi_share"])[0]
            )

            # Track peak floor value, peak probability-weighted Team EP, and peak per-bucket threat over [f0, f_end] at 5 Hz
            peak_floor = floor0
            peak_floor_ag = floor0_ag
            peak_team_ep = team_ep0
            peak_bh = bh_x0
            peak_sc = sc_x0
            peak_ws = ws_x0
            peak_source = "none"

            for fi in range(f0 + step_frames, f_end + 1, step_frames):
                fr = g.get_oriented_frame(fi, off_tid, max_frame_snap=1, skip_low_confidence=True)
                if fr is None:
                    continue
                ev = model.evaluate_frame_players(fr)  # ball handler inferred dynamically from ball!
                mb = np.where(ev["off_ids"] == bh_id)[0]
                ms = np.where(ev["off_ids"] == scr_id)[0]
                wsm = (ev["off_ids"] != bh_id) & (ev["off_ids"] != scr_id)

                bh_xt = float(ev["xpts_pass"][mb[0]]) if len(mb) else 0.0
                sc_xt = float(ev["xpts_pass"][ms[0]]) if len(ms) else 0.0
                ws_xt = float(np.max(ev["xpts_pass"][wsm])) if np.any(wsm) else 0.0
                fl_t = float(np.max(ev["xpts_pass"]))
                fl_ag_t = float(np.max(ev["xpts_pass_agnostic"]))
                tep_t = float(
                    model.compute_team_ep(ev["xpts_pass"], ev["bh_idx"], ev["pass_prob"], voronoi_share=ev["voronoi_share"])[0]
                )

                if bh_xt > peak_bh:
                    peak_bh = bh_xt
                if sc_xt > peak_sc:
                    peak_sc = sc_xt
                if ws_xt > peak_ws:
                    peak_ws = ws_xt
                if fl_ag_t > peak_floor_ag:
                    peak_floor_ag = fl_ag_t
                if tep_t > peak_team_ep:
                    peak_team_ep = tep_t
                if fl_t > peak_floor:
                    peak_floor = fl_t
                    # Attribute the new peak floor option to handler, screener, or weak-side teammate
                    best_pid = int(ev["off_ids"][int(np.argmax(ev["xpts_pass"]))])
                    if best_pid == bh_id:
                        peak_source = "handler"
                    elif best_pid == scr_id:
                        peak_source = "screener"
                    else:
                        peak_source = "weak_side"

            bhr_def = str(pk.get("bhrDefType") or "none")
            scr_def = str(pk.get("scrDefType") or "none")
            rows.append({
                "game_id": g.game_id,
                "chance_id": cid_s,
                "pick_id": pk["id"],
                "direct": bool(pk.get("direct")),
                "location_type": str(pk.get("locationType") or "unknown"),
                "bhr_def_type": bhr_def,
                "scr_def_type": scr_def,
                "coverage": f"{bhr_def}+{scr_def}",
                "handler_id": bh_id,
                "handler_name": p_names.get(bh_id, str(bh_id)),
                "screener_id": scr_id,
                "screener_name": p_names.get(scr_id, str(scr_id)),
                "team": p_teams.get(bh_id, ""),
                "floor_xpts_0": floor0,
                "floor_xpts_peak": peak_floor,
                "delta_floor_xpts": peak_floor - floor0,
                "team_ep_0": team_ep0,
                "team_ep_peak": peak_team_ep,
                "delta_team_ep": peak_team_ep - team_ep0,
                "delta_floor_xpts_ag": peak_floor_ag - floor0_ag,
                "delta_handler_xpts": peak_bh - bh_x0,
                "delta_screener_xpts": peak_sc - sc_x0,
                "delta_weakside_gravity": peak_ws - ws_x0,
                "peak_source": peak_source,
                "chance_pts": chance_pts.get(cid_s, 0.0),
            })

    pk_df = pd.DataFrame(rows)
    if pk_df.empty:
        return {"picks": pk_df}

    handler_lb = pk_df.groupby(["handler_id", "handler_name", "team"], as_index=False).agg(
        picks=("pick_id", "count"),
        direct_pct=("direct", "mean"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        total_delta_floor=("delta_floor_xpts", "sum"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        total_delta_team_ep=("delta_team_ep", "sum"),
        mean_delta_handler=("delta_handler_xpts", "mean"),
        mean_delta_screener=("delta_screener_xpts", "mean"),
        mean_delta_gravity=("delta_weakside_gravity", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    ).sort_values("total_delta_floor", ascending=False).reset_index(drop=True)

    handler_lb["games_10g"] = handler_lb["handler_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    handler_lb["delta_floor_per_game"] = handler_lb["total_delta_floor"] / handler_lb["games_10g"]
    handler_lb = handler_lb.sort_values("mean_delta_floor", ascending=False).reset_index(drop=True)

    screener_lb = pk_df.groupby(["screener_id", "screener_name", "team"], as_index=False).agg(
        picks=("pick_id", "count"),
        direct_pct=("direct", "mean"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        total_delta_floor=("delta_floor_xpts", "sum"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        total_delta_team_ep=("delta_team_ep", "sum"),
        mean_delta_handler=("delta_handler_xpts", "mean"),
        mean_delta_screener=("delta_screener_xpts", "mean"),
        mean_delta_gravity=("delta_weakside_gravity", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    )
    screener_lb["games_10g"] = screener_lb["screener_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    screener_lb["delta_floor_per_game"] = screener_lb["total_delta_floor"] / screener_lb["games_10g"]
    screener_lb = screener_lb.sort_values("mean_delta_floor", ascending=False).reset_index(drop=True)

    cov_summary = pk_df.groupby("coverage", as_index=False).agg(
        picks=("pick_id", "count"),
        direct_pct=("direct", "mean"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        mean_delta_handler=("delta_handler_xpts", "mean"),
        mean_delta_screener=("delta_screener_xpts", "mean"),
        mean_delta_gravity=("delta_weakside_gravity", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    ).sort_values("picks", ascending=False).reset_index(drop=True)

    direct_vs_indirect = pk_df.groupby("direct", as_index=False).agg(
        picks=("pick_id", "count"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        mean_delta_handler=("delta_handler_xpts", "mean"),
        mean_delta_screener=("delta_screener_xpts", "mean"),
        mean_delta_gravity=("delta_weakside_gravity", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    )

    return {
        "picks": pk_df,
        "handlers": handler_lb,
        "screeners": screener_lb,
        "coverage": cov_summary,
        "direct_vs_indirect": direct_vs_indirect,
    }


def evaluate_shot_arc_closeout(
    games: Iterable[GameBundle],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Daly-Grafstein & Bornn (2019/2020) 3D ball trajectory check on SkillCorner broadcast 3PA.

    Measures whether tighter closeouts physically deform 3-point shot arcs (peak ball z height)
    with Pearson r, p-value, and paired bootstrap 95% confidence interval.
    """
    from scipy.stats import pearsonr

    rows = []
    for g in games:
        for s in g.events.get("shots", []):
            if not s.get("three") or s.get("fouled"):
                continue
            if s.get("closestDefDist") is None:
                continue
            f0, f1 = int(s["startFrame"]), int(s["endFrame"])
            zs = []
            for fi in range(f0, min(f1 + 1, f0 + 50)):
                pos = g.frame_to_pos.get(fi)
                if pos is not None and np.isfinite(g.ball_xyz[pos, 2]):
                    zs.append(float(g.ball_xyz[pos, 2]))
            if len(zs) >= 5:
                rows.append({
                    "game_id": g.game_id,
                    "shot_id": s["id"],
                    "max_z_ft": max(zs),
                    "closest_def_dist": float(s["closestDefDist"]),
                    "contest_level": str(s.get("contestLevel") or "unknown"),
                    "made": int(bool(s["outcome"])),
                })

    adf = pd.DataFrame(rows)
    if len(adf) < 10:
        return {"table": adf, "summary": {}}

    x = adf["closest_def_dist"].values
    z = adf["max_z_ft"].values
    r_val, p_val = pearsonr(z, x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(adf), size=(n_boot, len(adf)))
    r_boot = np.array([np.corrcoef(z[b], x[b])[0, 1] for b in idx])

    tight = adf[adf["closest_def_dist"] <= 4.0]["max_z_ft"]
    open_3 = adf[adf["closest_def_dist"] >= 8.0]["max_z_ft"]
    return {
        "table": adf,
        "summary": {
            "n_3pa": int(len(adf)),
            "median_peak_z_ft": float(np.median(z)),
            "tight_closeout_mean_z_ft": float(tight.mean()) if len(tight) else float("nan"),
            "open_3_mean_z_ft": float(open_3.mean()) if len(open_3) else float("nan"),
            "arc_lift_tight_vs_open_ft": float(tight.mean() - open_3.mean()) if (len(tight) and len(open_3)) else float("nan"),
            "corr_peak_z_vs_def_dist": float(r_val),
            "p_value": float(p_val),
            "ci95_lo": float(np.percentile(r_boot, 2.5)),
            "ci95_hi": float(np.percentile(r_boot, 97.5)),
        },
    }


def evaluate_offball_gravity(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    priors: PlayerShootingPriors,
    min_frames: int = 15,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Barron, Sitaraman & Arias (DFFT)-inspired Off-Ball Perimeter Gravity vs. 283g 3PT Prior.

    Measures mean off-ball defender proximity to each perimeter teammate behind the 3-point arc
    at opponent shot frames, compares against their 283-game EB 3PT prior, and computes a
    Gravity Residual identifying tightest-guarded high-gravity stars vs. under-guarded spacers.
    """
    from scipy.stats import pearsonr

    _, p_teams, _ = _global_player_directory(games)
    pt = priors.table
    rows = []
    for g in games:
        for s in g.events.get("shots", []):
            fr = g.get_oriented_frame(int(s["startFrame"]), int(s["offTeamId"]), skip_low_confidence=True)
            if fr is None:
                continue
            sid = dataset.canon_id(s["shooterId"])
            for k, pid in enumerate(fr["off_ids"]):
                ipid = int(pid)
                if ipid == sid or ipid not in pt.index:
                    continue
                ox, oy = fr["off_xy"][k]
                if ox > -5.0 or not bool(is_three_pointer(np.array([ox]), np.array([oy]))[0]):
                    continue
                d_near = float(np.min(np.hypot(fr["def_xy"][:, 0] - ox, fr["def_xy"][:, 1] - oy)))
                rows.append({
                    "player_id": ipid,
                    "player_name": str(pt.loc[ipid, "player_name"]),
                    "team": p_teams.get(ipid, str(pt.loc[ipid, "team_name"])),
                    "eb_3pt_prior": float(pt.loc[ipid, "eb_above_break_3"]),
                    "offball_def_dist": d_near,
                })

    gdf = pd.DataFrame(rows)
    if gdf.empty:
        return {"table": gdf, "summary": {}}

    agg = gdf.groupby(["player_id", "player_name", "team"], as_index=False).agg(
        offball_3pt_frames=("offball_def_dist", "count"),
        eb_3pt_prior=("eb_3pt_prior", "first"),
        mean_offball_def_dist=("offball_def_dist", "mean"),
    )
    valid = agg[agg["offball_3pt_frames"] >= min_frames].copy().reset_index(drop=True)
    if len(valid) < 10:
        return {"table": valid, "summary": {}}

    p3 = valid["eb_3pt_prior"].values
    dd = valid["mean_offball_def_dist"].values
    r_val, p_val = pearsonr(p3, dd)
    slope, intercept = np.polyfit(p3, dd, 1)
    valid["expected_def_dist"] = intercept + slope * p3
    # Positive under_guarded_ft = defended LOOSER than their 283g shooting skill warrants!
    valid["under_guarded_ft"] = valid["mean_offball_def_dist"] - valid["expected_def_dist"]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(valid), size=(n_boot, len(valid)))
    r_boot = np.array([np.corrcoef(p3[b], dd[b])[0, 1] for b in idx])

    return {
        "table": valid.sort_values("mean_offball_def_dist").reset_index(drop=True),
        "summary": {
            "n_players": int(len(valid)),
            "corr_3pt_prior_vs_def_dist": float(r_val),
            "p_value": float(p_val),
            "ci95_lo": float(np.percentile(r_boot, 2.5)),
            "ci95_hi": float(np.percentile(r_boot, 97.5)),
            "slope_ft_per_10pct_3pt": float(slope * 0.10),
        },
    }


def evaluate_counterpoints_axes(
    closeout_lb: pd.DataFrame,
    dpoe_lb: pd.DataFrame,
    min_closeouts: int = 4,
    min_shots: int = 8,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Franks, Miller, Bornn & Goldsberry (2015) Counterpoints 2-Axis Defense Check."""
    from scipy.stats import pearsonr

    m = closeout_lb[closeout_lb["closeouts"] >= min_closeouts].merge(
        dpoe_lb[dpoe_lb["shots_contested"] >= min_shots],
        left_on="def_id",
        right_on="closest_def_id",
    )
    if len(m) < 8:
        return {"table": m, "summary": {}}
    a = m["mean_net_closeout_val"].values
    b = m["mean_dpoe"].values
    r_val, p_val = pearsonr(a, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(m), size=(n_boot, len(m)))
    r_boot = np.array([np.corrcoef(a[k], b[k])[0, 1] for k in idx])
    return {
        "table": m,
        "summary": {
            "n_defenders": int(len(m)),
            "corr_closeout_vs_dpoe": float(r_val),
            "p_value": float(p_val),
            "ci95_lo": float(np.percentile(r_boot, 2.5)),
            "ci95_hi": float(np.percentile(r_boot, 97.5)),
        },
    }


def compare_prior_models(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare alternative player-prior architectures via paired bootstrap on 10-fold LOGO-CV."""
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    glist = list(games)
    specs = [
        ("1. 8-Zone Smooth Direct EB (Selected)", "direct", 8),
        ("2. 5-Zone Smooth Direct EB", "direct", 5),
        ("3. 5-Zone NMF Archetype EB", "nmf5", 5),
        ("4. 8-Zone NMF Archetype EB", "nmf8", 8),
        ("5. Plain League-Mean EB (8-Zone)", "plain", 8),
        ("6. kNN Peer-Averaging EB (k=25, 8-Zone)", "knn", 8),
    ]

    y = model.shot_table["made"].values.astype(int)
    oof_map: Dict[str, np.ndarray] = {}
    hlin_3pt: Dict[str, float] = {}
    matt_3pt: Dict[str, float] = {}

    for label, meth, nz in specs:
        pr = build_leave_out_priors(dataset, glist, subtract_held_out=True, method=meth, n_zones=nz)
        md = fit_open_spaces_model(glist, dataset, pr, model.closeout, compute_target_cv=False)
        oof_map[label] = md.shot_table["oof_prob_full"].values
        pt = pr.table
        h_rows = pt[pt["player_name"].str.contains("Hlinason", na=False)]
        m_rows = pt[pt["player_name"].str.contains("Matt Thomas", na=False)]
        hlin_3pt[label] = float(h_rows["eb_above_break_3"].iloc[0]) if len(h_rows) else np.nan
        matt_3pt[label] = float(m_rows["eb_above_break_3"].iloc[0]) if len(m_rows) else np.nan

    ag_label = "0. Player-Agnostic Spatial Baseline"
    oof_map[ag_label] = model.shot_table["oof_prob_agnostic"].values
    l_ab3 = float(
        np.mean([
            model.priors.league_zone_rates[z]
            for z in ("wing_3_left", "wing_3_right", "top_3")
            if z in model.priors.league_zone_rates
        ])
    )
    hlin_3pt[ag_label] = l_ab3
    matt_3pt[ag_label] = l_ab3

    ref_label = specs[0][0]
    p_ref = np.clip(oof_map[ref_label], 1e-7, 1.0 - 1e-7)
    ll_ref_i = -(y * np.log(p_ref) + (1 - y) * np.log(1.0 - p_ref))

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, len(y), size=(n_boot, len(y)))

    rows = []
    for label, p in oof_map.items():
        pc = np.clip(p, 1e-7, 1.0 - 1e-7)
        ll_i = -(y * np.log(pc) + (1 - y) * np.log(1.0 - pc))
        diff_b = (ll_i - ll_ref_i)[boot_idx].mean(axis=1)
        rows.append({
            "model": label,
            "logo_logloss": float(log_loss(y, pc)),
            "logo_brier": float(brier_score_loss(y, pc)),
            "logo_auc": float(roc_auc_score(y, pc)),
            "delta_ll_vs_selected": float(diff_b.mean()),
            "delta_ll_se": float(diff_b.std()),
            "prob_selected_better_pct": float(np.mean(diff_b > 0) * 100.0) if label != ref_label else np.nan,
            "hlinason_3pt_prior": hlin_3pt[label],
            "matt_thomas_3pt_prior": matt_3pt[label],
        })
    return pd.DataFrame(rows)


# Backwards-compatible alias
run_prior_ablation = compare_prior_models


def evaluate_closeout_timing_windows(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
) -> pd.DataFrame:
    """Validate how the predicted clean time window `(t_closeout - t_ball)` governs
    whether a shooter gets a shot off, contest tightness at release, and actual points per shot.
    """
    rows = []
    for g in games:
        ch_pts = {c["id"]: float(c.get("ptsScored") or 0.0) for c in g.events.get("chances", [])}
        sh_by_touch = {s.get("touchId"): s for s in g.events.get("shots", []) if s.get("touchId")}
        for co in g.events.get("closeouts", []):
            if co.get("startFrame") is None or co.get("touchFrame") is None:
                continue
            sf, tf = int(co["startFrame"]), int(co["touchFrame"])
            t_ball = (tf - sf) / FPS
            if t_ball < 0.04 or t_ball > 2.5:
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
            t_xy = np.array(loc, dtype=np.float64) if (loc and loc[0] is not None) else fr_s["off_xy"][m_b[0]]
            d_sl = slice(m_d[0], m_d[0] + 1)
            t_close, _ = model.closeout.predict_closeout_time(
                t_xy[None, :], fr_s["def_xy"][d_sl], fr_s["def_vxy"][d_sl], def_ids=np.array([def_id])
            )
            sh = sh_by_touch.get(co.get("touchId"))
            shot_pts = ((3.0 if sh.get("three") else 2.0) if sh.get("outcome") else 0.0) if sh else np.nan
            rows.append({
                "t_ball": t_ball,
                "t_closeout": float(t_close[0]),
                "t_margin": float(t_close[0]) - t_ball,
                "is_shot": int(co.get("bhrAction") == "shot"),
                "end_dist": float(co["endDistance"]) if co.get("endDistance") is not None else np.nan,
                "shot_made": int(bool(sh["outcome"])) if sh else np.nan,
                "shot_pts": shot_pts,
                "chance_pts": ch_pts.get(co["chanceId"], 0.0),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    bins = [-5.0, 0.30, 0.65, 1.00, 10.0]
    labels = ["<=0.30s (smothered at catch)", "0.30-0.65s (arrives mid-rise)", "0.65-1.00s (borderline clean)", ">1.00s (clean catch & release)"]
    df["window_band"] = pd.cut(df["t_margin"], bins=bins, labels=labels)
    return df.groupby("window_band", observed=False, as_index=False).agg(
        closeouts=("is_shot", "size"),
        shot_taken_rate=("is_shot", "mean"),
        mean_end_dist_ft=("end_dist", "mean"),
        shot_fg_pct=("shot_made", "mean"),
        shot_pps=("shot_pts", "mean"),
        chance_pts=("chance_pts", "mean"),
    )


def evaluate_drives(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    horizon_s: float = 2.5,
    step_frames: int = 5,
) -> Dict[str, pd.DataFrame]:
    """Quantify Driving & Paint-Collapse Creation across all half-court drives.

    Uses the exact same pre-shot-censored horizon (`horizon_s=2.5`, `step_frames=5`) as the
    no-action placebo baseline so peak-minus-start comparisons have zero sampling-grid bias.
    """
    p_names, p_teams, p_gcount = _global_player_directory(games)
    rows = []

    for g in games:
        chance_end = {str(c["id"]): int(c["endFrame"]) for c in g.events.get("chances", []) if c.get("endFrame") is not None}
        chance_first_shot = _first_shot_frame_by_chance(g)
        chance_pts = {str(c["id"]): float(c.get("ptsScored") or 0.0) for c in g.events.get("chances", [])}

        for dr in g.events.get("drives", []):
            if dr.get("startFrame") is None or dr.get("endFrame") is None:
                continue
            cid_s = str(dr["chanceId"])
            sf = int(dr["startFrame"])
            # Strictly censor at first shot release and match the 2.5s / 5-frame placebo grid
            c_cap = chance_end.get(cid_s, sf + int(horizon_s * FPS))
            if cid_s in chance_first_shot:
                c_cap = min(c_cap, chance_first_shot[cid_s])
            if sf > c_cap:
                continue
            ef = min(sf + int(horizon_s * FPS), c_cap)
            off_tid = int(dr["offTeamId"])
            bhr_id = dataset.canon_id(dr.get("ballhandlerId"))
            def_id = dataset.canon_id(dr.get("ballhandlerDefId"))
            if bhr_id is None:
                continue

            fr0 = g.get_oriented_frame(sf, off_tid, skip_low_confidence=True)
            if fr0 is None:
                continue
            ev0 = model.evaluate_frame_players(fr0, ball_handler_id=bhr_id, compute_agnostic=False)
            m_b0 = np.where(ev0["off_ids"] == bhr_id)[0]
            if not len(m_b0):
                continue

            tm_mask0 = ev0["off_ids"] != bhr_id
            is3_0 = is_three_pointer(fr0["off_xy"][:, 0], fr0["off_xy"][:, 1])
            perim_mask0 = tm_mask0 & is3_0

            floor0 = float(np.max(ev0["xpts_pass"]))
            team_ep0 = float(
                model.compute_team_ep(ev0["xpts_pass"], ev0["bh_idx"], ev0["pass_prob"], voronoi_share=ev0["voronoi_share"])[0]
            )
            drv0 = float(ev0["xpts_pass"][m_b0[0]])
            tm0 = float(np.max(ev0["xpts_pass"][tm_mask0])) if np.any(tm_mask0) else 0.0
            perim0 = float(np.max(ev0["xpts_pass"][perim_mask0])) if np.any(perim_mask0) else 0.0
            tot0 = float(np.sum(ev0["xpts_pass"]))

            peak_floor, peak_team_ep, peak_drv, peak_tm, peak_perim, peak_tot = floor0, team_ep0, drv0, tm0, perim0, tot0

            for fi in range(sf + step_frames, ef + 1, step_frames):
                fr = g.get_oriented_frame(fi, off_tid, max_frame_snap=1, skip_low_confidence=True)
                if fr is None:
                    continue
                ev = model.evaluate_frame_players(fr, compute_agnostic=False)
                mb = np.where(ev["off_ids"] == bhr_id)[0]
                tmm = ev["off_ids"] != bhr_id
                pm = tmm & is_three_pointer(fr["off_xy"][:, 0], fr["off_xy"][:, 1])

                fl_t = float(np.max(ev["xpts_pass"]))
                tep_t = float(
                    model.compute_team_ep(ev["xpts_pass"], ev["bh_idx"], ev["pass_prob"], voronoi_share=ev["voronoi_share"])[0]
                )
                dr_t = float(ev["xpts_pass"][mb[0]]) if len(mb) else 0.0
                tm_t = float(np.max(ev["xpts_pass"][tmm])) if np.any(tmm) else 0.0
                pm_t = float(np.max(ev["xpts_pass"][pm])) if np.any(pm) else 0.0
                tt_t = float(np.sum(ev["xpts_pass"]))

                if fl_t > peak_floor:
                    peak_floor = fl_t
                if tep_t > peak_team_ep:
                    peak_team_ep = tep_t
                if dr_t > peak_drv:
                    peak_drv = dr_t
                if tm_t > peak_tm:
                    peak_tm = tm_t
                if pm_t > peak_perim:
                    peak_perim = pm_t
                if tt_t > peak_tot:
                    peak_tot = tt_t

            rows.append({
                "game_id": g.game_id,
                "chance_id": cid_s,
                "drive_id": dr["id"],
                "driver_id": bhr_id,
                "driver_name": p_names.get(bhr_id, str(bhr_id)),
                "team": p_teams.get(bhr_id, ""),
                "def_id": def_id,
                "category": str(dr.get("category") or "other"),
                "end_type": str(dr.get("endType") or "other"),
                "blowby": bool(dr.get("blowby")),
                "dribble_through": bool(dr.get("dribbleThrough")),
                "direct": bool(dr.get("direct")),
                "floor_xpts_0": floor0,
                "floor_xpts_peak": peak_floor,
                "delta_floor_xpts": peak_floor - floor0,
                "team_ep_0": team_ep0,
                "team_ep_peak": peak_team_ep,
                "delta_team_ep": peak_team_ep - team_ep0,
                "delta_driver_xpts": peak_drv - drv0,
                "delta_collapse_xpts": peak_tm - tm0,
                "delta_perim_collapse": peak_perim - perim0,
                "delta_total_5p": peak_tot - tot0,
                "chance_pts": chance_pts.get(cid_s, 0.0),
            })

    dr_df = pd.DataFrame(rows)
    if dr_df.empty:
        return {"drives": dr_df, "drivers": pd.DataFrame(), "by_blowby": pd.DataFrame(), "by_category": pd.DataFrame()}

    drv_lb = dr_df.groupby(["driver_id", "driver_name", "team"], as_index=False).agg(
        drives=("drive_id", "count"),
        blowby_rate=("blowby", "mean"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        total_delta_floor=("delta_floor_xpts", "sum"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        total_delta_team_ep=("delta_team_ep", "sum"),
        mean_delta_driver=("delta_driver_xpts", "mean"),
        mean_delta_collapse=("delta_collapse_xpts", "mean"),
        mean_delta_perim_collapse=("delta_perim_collapse", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    )
    drv_lb["games_10g"] = drv_lb["driver_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    drv_lb["delta_floor_per_game"] = drv_lb["total_delta_floor"] / drv_lb["games_10g"]
    drv_lb = drv_lb.sort_values("mean_delta_floor", ascending=False).reset_index(drop=True)

    by_blowby = dr_df.groupby("blowby", as_index=False).agg(
        drives=("drive_id", "count"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        mean_delta_driver=("delta_driver_xpts", "mean"),
        mean_delta_collapse=("delta_collapse_xpts", "mean"),
        mean_delta_perim_collapse=("delta_perim_collapse", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    )

    by_cat = dr_df.groupby("category", as_index=False).agg(
        drives=("drive_id", "count"),
        blowby_rate=("blowby", "mean"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        mean_delta_collapse=("delta_collapse_xpts", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    ).sort_values("drives", ascending=False).reset_index(drop=True)

    return {
        "drives": dr_df,
        "drivers": drv_lb,
        "by_blowby": by_blowby,
        "by_category": by_cat,
    }


def evaluate_offball_screens(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    horizon_s: float = 2.5,
    step_frames: int = 5,
) -> Dict[str, pd.DataFrame]:
    """Quantify true Off-Ball Screen creation for cutters, screeners, and defensive coverages."""
    p_names, p_teams, p_gcount = _global_player_directory(games)
    rows = []

    for g in games:
        chance_end = {str(c["id"]): int(c["endFrame"]) for c in g.events.get("chances", []) if c.get("endFrame") is not None}
        chance_first_shot = _first_shot_frame_by_chance(g)
        chance_pts = {str(c["id"]): float(c.get("ptsScored") or 0.0) for c in g.events.get("chances", [])}

        for sc in g.events.get("off_ball_screens", []):
            if sc.get("frame") is None:
                continue
            cid_s = str(sc["chanceId"])
            f0 = int(sc["frame"])
            c_cap = chance_end.get(cid_s, f0 + int(horizon_s * FPS))
            if cid_s in chance_first_shot:
                c_cap = min(c_cap, chance_first_shot[cid_s])
            if f0 > c_cap:
                continue
            f_end = min(f0 + int(horizon_s * FPS), c_cap)
            off_tid = int(sc["offTeamId"])
            cut_id = dataset.canon_id(sc.get("cutterId"))
            scr_id = dataset.canon_id(sc.get("screenerId"))
            if cut_id is None or scr_id is None:
                continue

            fr0 = g.get_oriented_frame(f0, off_tid, skip_low_confidence=True)
            if fr0 is None:
                continue
            ev0 = model.evaluate_frame_players(fr0, compute_agnostic=False)
            mc0 = np.where(ev0["off_ids"] == cut_id)[0]
            ms0 = np.where(ev0["off_ids"] == scr_id)[0]
            if not len(mc0) or not len(ms0):
                continue

            cut0 = float(ev0["xpts_pass"][mc0[0]])
            scr0 = float(ev0["xpts_pass"][ms0[0]])
            fl0 = float(np.max(ev0["xpts_pass"]))
            team_ep0 = float(
                model.compute_team_ep(ev0["xpts_pass"], ev0["bh_idx"], ev0["pass_prob"], voronoi_share=ev0["voronoi_share"])[0]
            )
            peak_cut, peak_scr, peak_fl, peak_team_ep = cut0, scr0, fl0, team_ep0

            for fi in range(f0 + step_frames, f_end + 1, step_frames):
                fr = g.get_oriented_frame(fi, off_tid, max_frame_snap=1, skip_low_confidence=True)
                if fr is None:
                    continue
                ev = model.evaluate_frame_players(fr, compute_agnostic=False)
                mc = np.where(ev["off_ids"] == cut_id)[0]
                ms = np.where(ev["off_ids"] == scr_id)[0]
                ct = float(ev["xpts_pass"][mc[0]]) if len(mc) else 0.0
                st_v = float(ev["xpts_pass"][ms[0]]) if len(ms) else 0.0
                fl = float(np.max(ev["xpts_pass"]))
                tep = float(
                    model.compute_team_ep(ev["xpts_pass"], ev["bh_idx"], ev["pass_prob"], voronoi_share=ev["voronoi_share"])[0]
                )
                if ct > peak_cut:
                    peak_cut = ct
                if st_v > peak_scr:
                    peak_scr = st_v
                if fl > peak_fl:
                    peak_fl = fl
                if tep > peak_team_ep:
                    peak_team_ep = tep

            c_def = str(sc.get("cutterDefType") or "none")
            s_def = str(sc.get("screenerDefType") or "none")
            rows.append({
                "game_id": g.game_id,
                "chance_id": cid_s,
                "screen_id": sc["id"],
                "cutter_id": cut_id,
                "cutter_name": p_names.get(cut_id, str(cut_id)),
                "screener_id": scr_id,
                "screener_name": p_names.get(scr_id, str(scr_id)),
                "team": p_teams.get(cut_id, ""),
                "coverage": f"{c_def}+{s_def}",
                "led_to_touch": bool(sc.get("ledToTouch")),
                "led_to_shot": bool(sc.get("ledToShot")),
                "floor_xpts_0": fl0,
                "team_ep_0": team_ep0,
                "team_ep_peak": peak_team_ep,
                "delta_cutter_xpts": peak_cut - cut0,
                "delta_screener_xpts": peak_scr - scr0,
                "delta_floor_xpts": peak_fl - fl0,
                "delta_team_ep": peak_team_ep - team_ep0,
                "chance_pts": chance_pts.get(cid_s, 0.0),
            })

    obs_df = pd.DataFrame(rows)
    if obs_df.empty:
        return {"screens": obs_df, "cutters": pd.DataFrame(), "screeners": pd.DataFrame(), "coverage": pd.DataFrame()}

    cut_lb = obs_df.groupby(["cutter_id", "cutter_name", "team"], as_index=False).agg(
        offball_screens=("screen_id", "count"),
        touch_rate=("led_to_touch", "mean"),
        shot_rate=("led_to_shot", "mean"),
        mean_delta_cutter=("delta_cutter_xpts", "mean"),
        total_delta_cutter=("delta_cutter_xpts", "sum"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    )
    cut_lb["games_10g"] = cut_lb["cutter_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    cut_lb = cut_lb.sort_values("mean_delta_cutter", ascending=False).reset_index(drop=True)

    scr_lb = obs_df.groupby(["screener_id", "screener_name", "team"], as_index=False).agg(
        offball_screens=("screen_id", "count"),
        mean_delta_cutter=("delta_cutter_xpts", "mean"),
        mean_delta_screener=("delta_screener_xpts", "mean"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        total_delta_team_ep=("delta_team_ep", "sum"),
        total_delta_cutter=("delta_cutter_xpts", "sum"),
        mean_chance_pts=("chance_pts", "mean"),
    )
    scr_lb["games_10g"] = scr_lb["screener_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    scr_lb = scr_lb.sort_values("mean_delta_team_ep", ascending=False).reset_index(drop=True)

    cov_lb = obs_df.groupby("coverage", as_index=False).agg(
        offball_screens=("screen_id", "count"),
        touch_rate=("led_to_touch", "mean"),
        mean_delta_cutter=("delta_cutter_xpts", "mean"),
        mean_delta_floor=("delta_floor_xpts", "mean"),
        mean_delta_team_ep=("delta_team_ep", "mean"),
        mean_chance_pts=("chance_pts", "mean"),
    ).sort_values("offball_screens", ascending=False).reset_index(drop=True)

    return {"screens": obs_df, "cutters": cut_lb, "screeners": scr_lb, "coverage": cov_lb}


def evaluate_shot_selection_and_lineups(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    step_frames: int = 8,
) -> Dict[str, object]:
    """Quantify (1) Shot Selection Discipline (Sandholtz & Bornn 2020) and (2) 5-Man Lineup Spacing.

    Evaluates every half-court chance in a single 3.1 Hz pass (`step_frames=8`, every 0.32s):
    1. Shot Selection Discipline: Compares the BLEP of the shot actually taken (`shot_xpts`)
       against the peak BLEP available on the floor during that frontcourt possession
       (`peak_poss_xpts`) to measure `shot_capture_ratio`, `shot_capture_gap`, and how often
       teams pass up open 1.20+ BLEP looks for substantially worse shots.
    2. 5-Man Lineup Spacing: Measures each 5-man unit's sustained Combined 5-Player Space
       (`mean_total_5p_space`), Best Floor Option (`mean_best_option`), and actual points per
       half-court chance.
    """
    from scipy.stats import pearsonr

    p_names, _, _ = _global_player_directory(games)
    st = model.shot_table
    shot_by_chance: Dict[str, dict] = {}
    for _, r in st.iterrows():
        cid = str(r["chance_id"])
        if cid not in shot_by_chance:
            shot_by_chance[cid] = {
                "shot_id": r["shot_id"],
                "shooter_id": int(r["shooter_id"]),
                "shooter_name": str(r["shooter_name"]),
                "start_frame": int(r["start_frame"]),
                "shot_xpts": float(r["oof_xpts_full"]),
                "pts": float(r["pts"]),
                "made": int(r["made"]),
                "is_three": bool(r["is_three"]),
            }

    shot_sel_rows = []
    lineup_chance_rows = []

    for g in games:
        tmap = {g.home_team_id: g.home_team_name, g.away_team_id: g.away_team_name}
        first_raw_shot = _first_shot_frame_by_chance(g)
        for ch in g.events.get("chances", []):
            if ch.get("transition") or ch.get("usable") is False:
                continue
            sf = ch.get("frontcourtFrame") or ch.get("startFrame")
            ef = ch.get("endFrame")
            if sf is None or ef is None:
                continue
            sf, ef = int(sf), int(ef)
            if ef - sf < 10:
                continue
            # Cap single chance span at 26s (650 frames) and strictly censor at earliest raw shot release
            ef = min(ef, sf + 650)
            off_tid = int(ch["offTeamId"])
            team_name = tmap.get(off_tid, str(off_tid))
            pts_scored = float(ch.get("ptsScored") or 0.0)
            cid = str(ch["id"])
            if cid in first_raw_shot:
                ef = min(ef, first_raw_shot[cid])
            if ef < sf:
                continue
            sh = shot_by_chance.get(cid)
            sh_frame = sh["start_frame"] if (sh is not None and sh["start_frame"] > sf) else -1
            if sh_frame > 0:
                ef = min(ef, sh_frame)

            # Single pass across half-court frames computes BOTH shot-selection peak AND lineup spacing
            best_vals, tot_vals = [], []
            lineup_key = None
            peak_floor = sh["shot_xpts"] if sh is not None else 0.0
            peak_frame = sh_frame
            n_pre_shot = 0

            for fi in range(sf, ef + 1, step_frames):
                fr = g.get_oriented_frame(fi, off_tid, max_frame_snap=0, skip_low_confidence=True)
                if fr is None:
                    continue
                if lineup_key is None:
                    lineup_key = tuple(sorted(int(x) for x in fr["off_ids"]))
                ev = model.evaluate_frame_players(fr, compute_agnostic=False)
                fl = float(np.max(ev["xpts_pass"]))
                best_vals.append(fl)
                tot_vals.append(float(np.sum(ev["xpts_pass"])))
                if sh_frame > 0 and fi <= sh_frame:
                    n_pre_shot += 1
                    if fl > peak_floor:
                        peak_floor = fl
                        peak_frame = fi

            if sh_frame > 0 and n_pre_shot >= 2:
                gap = max(0.0, peak_floor - sh["shot_xpts"])
                ratio = sh["shot_xpts"] / max(peak_floor, 0.10)
                passed_up = bool(peak_floor >= 1.20 and gap >= 0.25)
                shot_sel_rows.append({
                    "game_id": g.game_id,
                    "chance_id": cid,
                    "team": team_name,
                    "shooter_id": sh["shooter_id"],
                    "shooter_name": sh["shooter_name"],
                    "shot_xpts": sh["shot_xpts"],
                    "peak_poss_xpts": peak_floor,
                    "shot_capture_gap": gap,
                    "shot_capture_ratio": ratio,
                    "passed_up_open_look": passed_up,
                    "secs_after_peak": max(0.0, (sh_frame - peak_frame) / FPS),
                    "pts": sh["pts"],
                    "made": sh["made"],
                })

            if lineup_key is not None and len(best_vals) >= 2:
                def _surname(nm: str) -> str:
                    toks = nm.strip().split()
                    if len(toks) >= 2 and toks[-1].rstrip(".") in {"II", "III", "IV", "Jr", "Sr"}:
                        return f"{toks[-2]} {toks[-1]}"
                    return toks[-1] if toks else nm

                lineup_label = " · ".join(
                    _surname(p_names.get(pid, str(pid))) for pid in lineup_key
                )
                lineup_chance_rows.append({
                    "team": team_name,
                    "lineup_ids": ",".join(str(x) for x in lineup_key),
                    "lineup": lineup_label,
                    "frames_sampled": len(best_vals),
                    "mean_best_xpts": float(np.mean(best_vals)),
                    "mean_total_5p_space": float(np.mean(tot_vals)),
                    "pct_high_threat": float(np.mean(np.array(best_vals) >= 1.10)),
                    "pts_scored": pts_scored,
                })

    ss_df = pd.DataFrame(shot_sel_rows)
    team_ss = pd.DataFrame()
    shooter_ss = pd.DataFrame()
    ss_summary: Dict[str, float] = {}
    if not ss_df.empty:
        team_ss = ss_df.groupby("team", as_index=False).agg(
            hc_shots=("chance_id", "count"),
            mean_shot_xpts=("shot_xpts", "mean"),
            mean_peak_xpts=("peak_poss_xpts", "mean"),
            mean_capture_gap=("shot_capture_gap", "mean"),
            mean_capture_ratio=("shot_capture_ratio", "mean"),
            passed_up_rate=("passed_up_open_look", "mean"),
            mean_pts=("pts", "mean"),
        ).sort_values("mean_capture_ratio", ascending=False).reset_index(drop=True)

        shooter_ss = ss_df.groupby(["shooter_id", "shooter_name", "team"], as_index=False).agg(
            hc_shots=("chance_id", "count"),
            mean_shot_xpts=("shot_xpts", "mean"),
            mean_peak_xpts=("peak_poss_xpts", "mean"),
            mean_capture_gap=("shot_capture_gap", "mean"),
            mean_capture_ratio=("shot_capture_ratio", "mean"),
            passed_up_rate=("passed_up_open_look", "mean"),
            mean_pts=("pts", "mean"),
        ).sort_values("mean_capture_ratio", ascending=False).reset_index(drop=True)

        r_cap, p_cap = pearsonr(ss_df["shot_capture_ratio"], ss_df["pts"])
        ss_summary = {
            "n_hc_shooting_chances": int(len(ss_df)),
            "mean_shot_xpts": float(ss_df["shot_xpts"].mean()),
            "mean_peak_poss_xpts": float(ss_df["peak_poss_xpts"].mean()),
            "mean_capture_gap": float(ss_df["shot_capture_gap"].mean()),
            "mean_capture_ratio": float(ss_df["shot_capture_ratio"].mean()),
            "passed_up_open_rate": float(ss_df["passed_up_open_look"].mean()),
            "pts_when_clean_capture": float(ss_df[~ss_df["passed_up_open_look"]]["pts"].mean()),
            "pts_when_passed_up_open": float(ss_df[ss_df["passed_up_open_look"]]["pts"].mean()),
            "corr_capture_ratio_vs_pts": float(r_cap),
            "p_value_capture_vs_pts": float(p_cap),
        }

    lu_raw = pd.DataFrame(lineup_chance_rows)
    lineup_lb = pd.DataFrame()
    lineup_summary: Dict[str, float] = {}
    if not lu_raw.empty:
        lineup_lb = lu_raw.groupby(["team", "lineup_ids", "lineup"], as_index=False).agg(
            hc_chances=("pts_scored", "count"),
            frames_sampled=("frames_sampled", "sum"),
            mean_best_option_xpts=("mean_best_xpts", "mean"),
            mean_total_5p_space=("mean_total_5p_space", "mean"),
            pct_high_threat=("pct_high_threat", "mean"),
            mean_pts_per_chance=("pts_scored", "mean"),
        ).sort_values("mean_total_5p_space", ascending=False).reset_index(drop=True)

        r_lu, p_lu = pearsonr(lu_raw["mean_total_5p_space"], lu_raw["pts_scored"])
        r_best, p_best = pearsonr(lu_raw["mean_best_xpts"], lu_raw["pts_scored"])
        q75 = lu_raw["mean_total_5p_space"].quantile(0.75)
        q25 = lu_raw["mean_total_5p_space"].quantile(0.25)
        lineup_summary = {
            "n_hc_chances": int(len(lu_raw)),
            "n_unique_lineups": int(len(lineup_lb)),
            "mean_total_5p_space": float(lu_raw["mean_total_5p_space"].mean()),
            "mean_best_option_xpts": float(lu_raw["mean_best_xpts"].mean()),
            "corr_5p_space_vs_pts": float(r_lu),
            "p_value_5p_space_vs_pts": float(p_lu),
            "corr_best_opt_vs_pts": float(r_best),
            "p_value_best_opt_vs_pts": float(p_best),
            "pts_top_quartile_spacing": float(lu_raw[lu_raw["mean_total_5p_space"] >= q75]["pts_scored"].mean()),
            "pts_bottom_quartile_spacing": float(lu_raw[lu_raw["mean_total_5p_space"] <= q25]["pts_scored"].mean()),
        }

    return {
        "shot_selection_events": ss_df,
        "team_shot_selection": team_ss,
        "shooter_shot_selection": shooter_ss,
        "shot_selection_summary": ss_summary,
        "lineup_spacing": lineup_lb,
        "lineup_summary": lineup_summary,
    }


def evaluate_action_placebo_baselines(
    games: Iterable[GameBundle],
    model: OpenSpacesModel,
    pnr_df: pd.DataFrame,
    drives_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    step_frames: int = 5,
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute matched no-action half-court placebo baselines for peak-minus-start action lifts.

    Both action windows and no-action placebo windows are strictly censored at each chance's
    first shot release frame and evaluated on identical horizons/strides (3.0s for PnR, 2.5s for
    drives & off-ball screens, step_frames=5). Uncertainty and p-values come from a possession-
    clustered block bootstrap (`n_boot=1,000`, clustered by `(game_id, chance_id)`) of the exact
    quintile-matched difference (`net_lift_above_placebo`).
    """
    rng = np.random.default_rng(seed)

    def _sample_placebo(horizon_s: float) -> pd.DataFrame:
        p_rows = []
        h_frames = int(horizon_s * FPS)
        excl = int(3.0 * FPS)
        for g in games:
            first_shot = _first_shot_frame_by_chance(g)
            action_by_ch: Dict[str, list] = {}
            for key in ("picks", "drives", "off_ball_screens"):
                for ev in g.events.get(key, []):
                    f_ev = ev.get("frame") or ev.get("startFrame")
                    cid = ev.get("chanceId")
                    if f_ev is not None and cid is not None:
                        action_by_ch.setdefault(str(cid), []).append(int(f_ev))
            for ch in g.events.get("chances", []):
                cid = ch.get("id")
                sf = ch.get("startFrame")
                ef = ch.get("endFrame")
                otid = ch.get("offTeamId")
                if cid is None or sf is None or ef is None or otid is None:
                    continue
                cid_s = str(cid)
                sf_i = int(sf)
                ef_i = min(int(ef), sf_i + 650)
                if cid_s in first_shot:
                    ef_i = min(ef_i, first_shot[cid_s])
                if ef_i - sf_i < 50:
                    continue
                act_fs = action_by_ch.get(cid_s, [])
                for f0 in range(sf_i + 25, ef_i - 10, 25):
                    if any(abs(f0 - af) <= excl for af in act_fs):
                        continue
                    fr0 = g.get_oriented_frame(f0, int(otid), max_frame_snap=1, skip_low_confidence=True)
                    if fr0 is None:
                        continue
                    # Half-court check: at least 4 offensive players in frontcourt
                    if np.sum(fr0["off_xy"][:, 0] <= 0.0) < 4:
                        continue
                    ev0 = model.evaluate_frame_players(fr0, compute_agnostic=False)
                    fl0 = float(np.max(ev0["xpts_pass"]))
                    peak_fl = fl0
                    f_end = min(f0 + h_frames, ef_i)
                    for fi in range(f0 + step_frames, f_end + 1, step_frames):
                        fr = g.get_oriented_frame(fi, int(otid), max_frame_snap=1, skip_low_confidence=True)
                        if fr is None:
                            continue
                        fl_t = float(np.max(model.evaluate_frame_players(fr, compute_agnostic=False)["xpts_pass"]))
                        if fl_t > peak_fl:
                            peak_fl = fl_t
                    p_rows.append({
                        "game_id": g.game_id,
                        "chance_id": cid_s,
                        "floor_xpts_0": fl0,
                        "delta_floor_xpts": peak_fl - fl0,
                    })
        return pd.DataFrame(p_rows)

    pl_30 = _sample_placebo(3.0)
    pl_25 = _sample_placebo(2.5)

    def _cluster_tables(df_in: pd.DataFrame, qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_idx = np.clip(np.searchsorted(qs[1:-1], df_in["floor_xpts_0"].values, side="right"), 0, 4)
        cl_keys = df_in["game_id"].astype(str) + "|" + df_in["chance_id"].astype(str)
        codes, uniq = pd.factorize(cl_keys)
        n_cl = len(uniq)
        cnt = np.zeros((n_cl, 5), dtype=np.float64)
        sm = np.zeros((n_cl, 5), dtype=np.float64)
        np.add.at(cnt, (codes, q_idx), 1.0)
        np.add.at(sm, (codes, q_idx), df_in["delta_floor_xpts"].values.astype(np.float64))
        return cnt, sm

    def _compare(name: str, act_df: pd.DataFrame, pl_df: pd.DataFrame) -> dict:
        if act_df.empty or pl_df.empty:
            return {
                "action": name, "n_action": len(act_df), "n_placebo": len(pl_df),
                "raw_mean_lift": float("nan"), "placebo_matched_lift": float("nan"),
                "net_lift_above_placebo": float("nan"),
                "boot_ci95_lo": float("nan"), "boot_ci95_hi": float("nan"),
                "boot_se": float("nan"), "boot_p_value": float("nan"),
            }
        # Start-level stratified placebo mean (5 quintiles of action floor_xpts_0)
        qs = np.quantile(act_df["floor_xpts_0"].values, np.linspace(0.0, 1.0, 6))
        qs[0], qs[-1] = -1e9, 1e9
        A_cnt, A_sum = _cluster_tables(act_df, qs)
        P_cnt, P_sum = _cluster_tables(pl_df, qs)

        ac_tot = A_cnt.sum(axis=0)
        as_tot = A_sum.sum(axis=0)
        pc_tot = P_cnt.sum(axis=0)
        ps_tot = P_sum.sum(axis=0)
        n_a = int(ac_tot.sum())
        raw_m = float(as_tot.sum() / max(n_a, 1))
        p_raw = float(ps_tot.sum() / max(pc_tot.sum(), 1.0))
        p_q_means = np.where(pc_tot > 0, ps_tot / np.maximum(pc_tot, 1.0), p_raw)
        matched_pl = float(np.dot(ac_tot / max(n_a, 1), p_q_means))
        net_lift = raw_m - matched_pl

        # Possession-clustered block bootstrap (resample chance clusters with replacement)
        n_ca, n_cp = len(A_cnt), len(P_cnt)
        boot_diffs = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            ia = rng.integers(0, n_ca, size=n_ca)
            ip = rng.integers(0, n_cp, size=n_cp)
            ac_b = A_cnt[ia].sum(axis=0)
            as_b = A_sum[ia].sum(axis=0)
            pc_b = P_cnt[ip].sum(axis=0)
            ps_b = P_sum[ip].sum(axis=0)
            na_b = max(float(ac_b.sum()), 1.0)
            raw_b = float(as_b.sum() / na_b)
            p_all_b = float(ps_b.sum() / max(float(pc_b.sum()), 1.0))
            pm_b = np.where(pc_b > 0, ps_b / np.maximum(pc_b, 1.0), p_all_b)
            boot_diffs[b] = raw_b - float(np.dot(ac_b / na_b, pm_b))

        ci_lo, ci_hi = [float(x) for x in np.percentile(boot_diffs, [2.5, 97.5])]
        boot_se = float(np.std(boot_diffs, ddof=1))
        p_pos = (int(np.sum(boot_diffs <= 0.0)) + 1) / (n_boot + 1)
        p_neg = (int(np.sum(boot_diffs >= 0.0)) + 1) / (n_boot + 1)
        boot_p = float(min(1.0, 2.0 * min(p_pos, p_neg)))

        return {
            "action": name,
            "n_action": n_a,
            "n_action_chances": int(n_ca),
            "n_placebo": int(len(pl_df)),
            "n_placebo_chances": int(n_cp),
            "mean_start_blep": float(act_df["floor_xpts_0"].mean()),
            "raw_mean_lift": raw_m,
            "placebo_raw_lift": p_raw,
            "placebo_matched_lift": matched_pl,
            "net_lift_above_placebo": float(net_lift),
            "boot_ci95_lo": ci_lo,
            "boot_ci95_hi": ci_hi,
            "boot_se": boot_se,
            "boot_p_value": boot_p,
        }

    out_rows = []
    if not pnr_df.empty:
        out_rows.append(_compare("PnR (Direct, direct=true)", pnr_df[pnr_df["direct"]], pl_30))
        out_rows.append(_compare("PnR (Secondary, direct=false)", pnr_df[~pnr_df["direct"]], pl_30))
    if not drives_df.empty:
        out_rows.append(_compare("Half-Court Drives", drives_df, pl_25))
    if not obs_df.empty:
        out_rows.append(_compare("Off-Ball Screens", obs_df, pl_25))
    return pd.DataFrame(out_rows)


def build_play_level_ep_table(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    step_frames: int = 10,
) -> pd.DataFrame:
    """Export an `nflverse`-style play-level Expected Points (`ep`) and `epa` table across all loaded games.

    Mirrors `nflfastR` / `nflreadr` play-by-play nomenclature (`game_id`, `play_id`, `posteam`, `defteam`,
    `qtr`, `quarter_seconds_remaining`, `ep`, `epa`, `cp`, `poe`, `fgoe`, `success`, `total_home_epa`,
    `total_away_epa`) with basketball spatial attribution (`Team EP = sum(Individual EP * shot_share)`).
    Every play is strictly censored at its first shot release (`startFrame`) with cutaway frames excluded.
    """
    rows = []
    for g in games:
        tmap = {g.home_team_id: g.home_team_name, g.away_team_id: g.away_team_name}
        shots_by_ch: Dict[str, list] = {}
        for sh in g.events.get("shots", []):
            cid = sh.get("chanceId")
            if cid:
                shots_by_ch.setdefault(cid, []).append(sh)
        passes_by_ch: Dict[str, list] = {}
        for ps in g.events.get("passes", []):
            cid = ps.get("chanceId")
            if cid and ps.get("ledToShot"):
                passes_by_ch.setdefault(cid, []).append(ps)

        chances = sorted(
            [c for c in g.events.get("chances", []) if c.get("usable", True) and c.get("startFrame") is not None and c.get("endFrame") is not None],
            key=lambda c: (int(c.get("period") or 1), int(c["startFrame"])),
        )
        cum_home_epa = 0.0
        cum_away_epa = 0.0
        cum_home_sq_epa = 0.0
        cum_away_sq_epa = 0.0
        play_num = 0

        for ch in chances:
            cid = ch["id"]
            off_tid = int(ch["offTeamId"])
            def_tid = int(ch["defTeamId"])
            ch_shots = sorted(shots_by_ch.get(cid, []), key=lambda s: int(s["startFrame"]))
            first_sh = ch_shots[0] if ch_shots else None

            fc_f = ch.get("frontcourtFrame")
            f_start = int(fc_f) if (fc_f is not None and int(fc_f) >= int(ch["startFrame"])) else int(ch["startFrame"])
            f_end = int(ch["endFrame"])
            if first_sh is not None:
                f_end = min(f_end, int(first_sh["startFrame"]))
            if f_end < f_start:
                f_start = int(ch["startFrame"])
                if f_end < f_start:
                    continue

            sample_fs = list(range(f_start, f_end + 1, max(1, int(step_frames))))
            if not sample_fs or sample_fs[-1] != f_end:
                sample_fs.append(f_end)

            ep_vals = []
            last_ev = None
            last_weights = None
            for f in sample_fs:
                fr = g.get_oriented_frame(int(f), off_tid)
                if fr is None or is_low_confidence_frame(fr):
                    continue
                ev = model.evaluate_frame_players(fr)
                team_ep, weights, _ = model.compute_team_ep(
                    ev["xpts_pass"], ev["bh_idx"], ev["pass_prob"], voronoi_share=ev["voronoi_share"]
                )
                ep_vals.append(float(team_ep))
                last_ev = ev
                last_weights = weights

            if not ep_vals or last_ev is None or last_weights is None:
                continue

            play_num += 1
            ep_start = float(ep_vals[0])
            ep_peak = float(np.max(ep_vals))
            ep_end = float(ep_vals[-1])
            actual_pts = float(ch.get("ptsScored") or 0.0)
            epa = actual_pts - ep_start
            sq_epa = ep_end - ep_start
            success = int(epa > 0.0)

            if off_tid == g.home_team_id:
                cum_home_epa += epa
                cum_home_sq_epa += sq_epa
            else:
                cum_away_epa += epa
                cum_away_sq_epa += sq_epa

            outcome = str(ch.get("outcome") or "")
            if first_sh is not None:
                play_type = "shot_3pt" if first_sh.get("three") else "shot_2pt"
            elif "TO" in outcome.upper():
                play_type = "turnover"
            elif "FOU" in outcome.upper() or "FT" in outcome.upper():
                play_type = "foul"
            else:
                play_type = "other"

            shooter_id = np.nan
            shooter_name = ""
            shooter_ep = np.nan
            shooter_shot_share = np.nan
            make_prob = np.nan
            poe = np.nan
            fgoe = np.nan
            top_opt_idx = int(np.argmax(last_ev["xpts_pass"]))
            top_option_ep = float(last_ev["xpts_pass"][top_opt_idx])
            top_option_player = g.player_names.get(int(last_ev["off_ids"][top_opt_idx]), "")
            shot_capture_pct = np.nan

            if first_sh is not None:
                sid = dataset.canon_id(first_sh["shooterId"])
                shooter_id = int(sid)
                shooter_name = g.player_names.get(sid, str(sid))
                m_idx = [k for k, pid in enumerate(last_ev["off_ids"]) if int(pid) == sid]
                if m_idx:
                    k_s = m_idx[0]
                    shooter_ep = float(last_ev["xpts_pass"][k_s])
                    shooter_shot_share = float(last_weights[k_s])
                    pt_val = 3.0 if first_sh.get("three") else 2.0
                    make_prob = float(np.clip(shooter_ep / pt_val, 0.0, 1.0))
                    if not (first_sh.get("fouled") and not first_sh.get("outcome")):
                        made = 1.0 if first_sh.get("outcome") else 0.0
                        poe = (pt_val * made) - shooter_ep
                        fgoe = 100.0 * (made - make_prob)
                    if top_option_ep > 1e-6:
                        shot_capture_pct = float(shooter_ep / top_option_ep)

            passer_id = np.nan
            passer_name = ""
            pass_cp = np.nan
            pass_epa = np.nan
            ch_passes = passes_by_ch.get(cid, [])
            if ch_passes:
                ps = ch_passes[-1]
                pid_p = dataset.canon_id(ps["passerId"])
                rid_p = dataset.canon_id(ps["receiverId"])
                passer_id = int(pid_p)
                passer_name = g.player_names.get(pid_p, str(pid_p))
                fr_ps = g.get_oriented_frame(int(ps["startFrame"]), off_tid)
                fr_pe = g.get_oriented_frame(int(ps["endFrame"]), off_tid)
                if fr_ps is not None and not is_low_confidence_frame(fr_ps):
                    ev_ps = model.evaluate_frame_players(fr_ps)
                    ep_ps, _, _ = model.compute_team_ep(
                        ev_ps["xpts_pass"], ev_ps["bh_idx"], ev_ps["pass_prob"], voronoi_share=ev_ps["voronoi_share"]
                    )
                    mr = [k for k, pid in enumerate(ev_ps["off_ids"]) if int(pid) == rid_p]
                    if mr:
                        pass_cp = float(ev_ps["pass_prob"][mr[0]])
                    if fr_pe is not None and not is_low_confidence_frame(fr_pe):
                        ev_pe = model.evaluate_frame_players(fr_pe)
                        ep_pe, _, _ = model.compute_team_ep(
                            ev_pe["xpts_pass"], ev_pe["bh_idx"], ev_pe["pass_prob"], voronoi_share=ev_pe["voronoi_share"]
                        )
                        pass_epa = float(ep_pe - ep_ps)

            rows.append({
                "game_id": int(g.game_id),
                "play_id": int(play_num),
                "chance_id": cid,
                "possession_id": str(ch.get("possessionId") or ""),
                "home_team": g.home_team_name,
                "away_team": g.away_team_name,
                "posteam": tmap.get(off_tid, str(off_tid)),
                "defteam": tmap.get(def_tid, str(def_tid)),
                "qtr": int(ch.get("period") or 1),
                "quarter_seconds_remaining": float(ch.get("startGameClock") or np.nan),
                "shot_clock_start": float(ch.get("startShotClock") if ch.get("startShotClock") is not None else np.nan),
                "shot_clock_end": float(ch.get("endShotClock") if ch.get("endShotClock") is not None else np.nan),
                "play_type": play_type,
                "start_type": str(ch.get("startType") or ""),
                "outcome": outcome,
                "actual_pts": actual_pts,
                "ep": round(ep_start, 4),
                "ep_peak": round(ep_peak, 4),
                "ep_end": round(ep_end, 4),
                "epa": round(epa, 4),
                "shot_quality_epa": round(sq_epa, 4),
                "success": success,
                "shooter_id": shooter_id,
                "shooter_name": shooter_name,
                "shooter_ep": round(shooter_ep, 4) if np.isfinite(shooter_ep) else np.nan,
                "shooter_shot_share": round(shooter_shot_share, 4) if np.isfinite(shooter_shot_share) else np.nan,
                "make_prob": round(make_prob, 4) if np.isfinite(make_prob) else np.nan,
                "poe": round(poe, 4) if np.isfinite(poe) else np.nan,
                "fgoe": round(fgoe, 2) if np.isfinite(fgoe) else np.nan,
                "passer_id": passer_id,
                "passer_name": passer_name,
                "cp": round(pass_cp, 4) if np.isfinite(pass_cp) else np.nan,
                "pass_epa": round(pass_epa, 4) if np.isfinite(pass_epa) else np.nan,
                "top_option_player": top_option_player,
                "top_option_ep": round(top_option_ep, 4),
                "shot_capture_pct": round(shot_capture_pct, 4) if np.isfinite(shot_capture_pct) else np.nan,
                "total_home_epa": round(cum_home_epa, 4),
                "total_away_epa": round(cum_away_epa, 4),
                "total_home_shot_quality_epa": round(cum_home_sq_epa, 4),
                "total_away_shot_quality_epa": round(cum_away_sq_epa, 4),
            })

    return pd.DataFrame(rows)


def evaluate_self_shot_creation(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    min_duration_s: float = 0.4,
    step_frames: int = 5,
) -> pd.DataFrame:
    """Measure per-player Self Shot Creation (EP_peak - EP_catch) over frontcourt touches >= min_duration_s."""
    p_names, p_teams, p_gcount = _global_player_directory(games)
    min_frames = max(1, int(round(min_duration_s * 25.0)))
    rows = []
    for g in games:
        fc_by_ch = {}
        end_by_ch = {}
        for ch in g.events.get("chances", []):
            cid = str(ch["id"])
            fc_f = ch.get("frontcourtFrame")
            if fc_f is not None:
                fc_by_ch[cid] = int(fc_f)
            end_by_ch[cid] = int(ch["endFrame"])
        first_sh_by_ch: Dict[str, int] = {}
        for sh in g.events.get("shots", []):
            cid = str(sh.get("chanceId") or "")
            if cid and sh.get("startFrame") is not None:
                first_sh_by_ch[cid] = min(first_sh_by_ch.get(cid, 10**9), int(sh["startFrame"]))

        for tc in g.events.get("touches", []):
            cid = str(tc.get("chanceId") or "")
            if cid not in fc_by_ch:
                continue
            pid = dataset.canon_id(tc.get("playerId"))
            if pid is None or tc.get("startFrame") is None or tc.get("endFrame") is None:
                continue
            off_tid = int(tc["offTeamId"])
            f0 = max(int(tc["startFrame"]), fc_by_ch[cid])
            f1 = min(int(tc["endFrame"]), end_by_ch.get(cid, int(tc["endFrame"])))
            if cid in first_sh_by_ch:
                f1 = min(f1, first_sh_by_ch[cid])
            if (f1 - f0) < min_frames:
                continue
            fr0 = g.get_oriented_frame(f0, off_tid, skip_low_confidence=True)
            if fr0 is None:
                continue
            ev0 = model.evaluate_frame_players(fr0, ball_handler_id=pid, compute_agnostic=False)
            m0 = np.where(ev0["off_ids"] == pid)[0]
            if not len(m0):
                continue
            ep0 = float(ev0["xpts_pass"][m0[0]])
            ep_peak = ep0
            sample_fs = list(range(f0 + step_frames, f1 + 1, step_frames))
            if not sample_fs or sample_fs[-1] != f1:
                sample_fs.append(f1)
            for fi in sample_fs:
                fr = g.get_oriented_frame(fi, off_tid, max_frame_snap=1, skip_low_confidence=True)
                if fr is None:
                    continue
                ev = model.evaluate_frame_players(fr, ball_handler_id=pid, compute_agnostic=False)
                mk = np.where(ev["off_ids"] == pid)[0]
                if len(mk):
                    v = float(ev["xpts_pass"][mk[0]])
                    if v > ep_peak:
                        ep_peak = v
            rows.append({
                "player_id": pid,
                "player_name": p_names.get(pid, str(pid)),
                "team": p_teams.get(pid, ""),
                "ep_catch": ep0,
                "ep_peak": ep_peak,
                "delta_ep": ep_peak - ep0,
            })

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    lb = df.groupby(["player_id", "player_name", "team"], as_index=False).agg(
        touches=("delta_ep", "count"),
        mean_ep_catch=("ep_catch", "mean"),
        mean_ep_peak=("ep_peak", "mean"),
        mean_delta_ep=("delta_ep", "mean"),
        total_delta_ep=("delta_ep", "sum"),
    )
    lb["games_10g"] = lb["player_id"].map(lambda x: max(1, p_gcount.get(int(x), 1)))
    return lb.sort_values("mean_delta_ep", ascending=False).reset_index(drop=True)


def evaluate_offball_positioning(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
    step_frames: int = 5,
) -> pd.DataFrame:
    """Measure per-player mean off-ball pass-adjusted Individual EP across frontcourt pre-shot frames."""
    p_names, p_teams, p_gcount = _global_player_directory(games)
    ep_sum: Dict[int, float] = {}
    fr_cnt: Dict[int, int] = {}
    for g in games:
        first_sh: Dict[str, int] = {}
        for sh in g.events.get("shots", []):
            cid = str(sh.get("chanceId") or "")
            if cid and sh.get("startFrame") is not None:
                first_sh[cid] = min(first_sh.get(cid, 10**9), int(sh["startFrame"]))
        for ch in g.events.get("chances", []):
            fc_f = ch.get("frontcourtFrame")
            if fc_f is None:
                continue
            cid = str(ch["id"])
            f0 = max(int(fc_f), int(ch["startFrame"]))
            f1 = min(int(ch["endFrame"]), first_sh.get(cid, int(ch["endFrame"])))
            if f1 <= f0:
                continue
            off_tid = int(ch["offTeamId"])
            for fi in range(f0, f1 + 1, step_frames):
                fr = g.get_oriented_frame(fi, off_tid, skip_low_confidence=True)
                if fr is None:
                    continue
                ev = model.evaluate_frame_players(fr, compute_agnostic=False)
                bh = int(ev["bh_idx"])
                for k in range(5):
                    if k == bh:
                        continue
                    pid = int(ev["off_ids"][k])
                    ep_sum[pid] = ep_sum.get(pid, 0.0) + float(ev["xpts_pass"][k])
                    fr_cnt[pid] = fr_cnt.get(pid, 0) + 1
    rows = []
    sec_per_sample = step_frames / 25.0
    for pid, cnt in fr_cnt.items():
        rows.append({
            "player_id": pid,
            "player_name": p_names.get(pid, str(pid)),
            "team": p_teams.get(pid, ""),
            "games_10g": max(1, p_gcount.get(pid, 1)),
            "offball_samples": cnt,
            "offball_minutes": round((cnt * sec_per_sample) / 60.0, 3),
            "mean_offball_ep": ep_sum[pid] / cnt,
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("mean_offball_ep", ascending=False).reset_index(drop=True)


def summarize_team_ep_ratings(play_level_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate play-level Team EP into reproducible team Offense, Defense, and Net ratings."""
    if play_level_df.empty:
        return pd.DataFrame()
    off = play_level_df.groupby("posteam", as_index=False).agg(
        off_plays=("play_id", "count"),
        team_ep_off=("ep_end", "mean"),
        peak_ep_off=("ep_peak", "mean"),
        off_ppp=("actual_pts", "mean"),
    ).rename(columns={"posteam": "team"})
    defn = play_level_df.groupby("defteam", as_index=False).agg(
        def_plays=("play_id", "count"),
        team_ep_def=("ep_end", "mean"),
        peak_ep_def=("ep_peak", "mean"),
        def_ppp=("actual_pts", "mean"),
    ).rename(columns={"defteam": "team"})
    tb = off.merge(defn, on="team", how="inner")
    tb["net_ep"] = tb["team_ep_off"] - tb["team_ep_def"]
    tb["peak_net_ep"] = tb["peak_ep_off"] - tb["peak_ep_def"]
    tb["net_ppp"] = tb["off_ppp"] - tb["def_ppp"]
    return tb.sort_values("net_ep", ascending=False).reset_index(drop=True)


def summarize_play_design_ep(
    games: Iterable[GameBundle],
    play_level_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate play-level End & Peak Team EP by SkillCorner action type (chances may carry overlapping tags)."""
    if play_level_df.empty:
        return pd.DataFrame()
    tag_sets: Dict[str, set[str]] = {
        "Direct PnR": set(),
        "Drives": set(),
        "Post-Ups": set(),
        "Off-Ball Screens": set(),
        "Handoffs": set(),
        "Isolations": set(),
    }
    for g in games:
        for pk in g.events.get("picks", []):
            if pk.get("direct") and pk.get("chanceId"):
                tag_sets["Direct PnR"].add(str(pk["chanceId"]))
        for ev_key, lbl in (
            ("drives", "Drives"),
            ("posts", "Post-Ups"),
            ("off_ball_screens", "Off-Ball Screens"),
            ("handoffs", "Handoffs"),
            ("isolations", "Isolations"),
        ):
            for ev in g.events.get(ev_key, []):
                if ev.get("chanceId"):
                    tag_sets[lbl].add(str(ev["chanceId"]))

    rows = []
    cids = play_level_df["chance_id"].astype(str)
    for lbl, id_set in tag_sets.items():
        sub = play_level_df[cids.isin(id_set)]
        if sub.empty:
            continue
        rows.append({
            "play_design": lbl,
            "chances": int(len(sub)),
            "mean_team_ep_end": float(sub["ep_end"].mean()),
            "mean_team_ep_peak": float(sub["ep_peak"].mean()),
            "mean_actual_pts": float(sub["actual_pts"].mean()),
        })
    return pd.DataFrame(rows).sort_values("mean_team_ep_end", ascending=False).reset_index(drop=True)


def evaluate_all_games(
    games: Iterable[GameBundle],
    dataset: SkillCornerDataset,
    model: OpenSpacesModel,
) -> Dict[str, object]:
    """Run all downstream scouting & empirical-validation modules across all loaded games."""
    glist = list(games)
    passes_df, passer_lb = evaluate_passers(glist, dataset, model)
    shooter_lb_10, shooter_lb_293 = evaluate_shooters(glist, dataset, model)
    co_df, co_lb, dpoe_lb = evaluate_closeout_defenders(glist, dataset, model)
    co_windows = evaluate_closeout_timing_windows(glist, dataset, model)
    pnr = evaluate_pnr(glist, dataset, model)
    drives = evaluate_drives(glist, dataset, model)
    offball_screens = evaluate_offball_screens(glist, dataset, model)
    self_creation = evaluate_self_shot_creation(glist, dataset, model)
    offball_pos = evaluate_offball_positioning(glist, dataset, model)
    placebo_cmp = evaluate_action_placebo_baselines(
        glist, model, pnr.get("picks", pd.DataFrame()), drives.get("drives", pd.DataFrame()), offball_screens.get("screens", pd.DataFrame())
    )
    shot_sel_lineups = evaluate_shot_selection_and_lineups(glist, dataset, model)
    shot_arc = evaluate_shot_arc_closeout(glist)
    gravity = evaluate_offball_gravity(glist, dataset, model.priors)
    counterpoints = evaluate_counterpoints_axes(co_lb, dpoe_lb)
    play_level_ep = build_play_level_ep_table(glist, dataset, model)
    team_ratings = summarize_team_ep_ratings(play_level_ep)
    play_design_ep = summarize_play_design_ep(glist, play_level_ep)
    return {
        "passes": passes_df,
        "passers": passer_lb,
        "shooters_10g": shooter_lb_10,
        "shooters_293g": shooter_lb_293,
        "closeouts": co_df,
        "closeout_defenders": co_lb,
        "closeout_timing_windows": co_windows,
        "contest_defenders_dpoe": dpoe_lb,
        "pnr": pnr,
        "drives": drives,
        "offball_screens": offball_screens,
        "self_shot_creation": self_creation,
        "offball_positioning": offball_pos,
        "action_placebo_comparison": placebo_cmp,
        "shot_selection_lineups": shot_sel_lineups,
        "shot_arc_3d": shot_arc,
        "offball_gravity": gravity,
        "counterpoints": counterpoints,
        "play_level_ep": play_level_ep,
        "team_ep_ratings": team_ratings,
        "play_design_ep": play_design_ep,
    }
