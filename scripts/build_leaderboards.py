"""Build derived per-game aggregates and compact play-by-play logs for the interactive Leaderboards.

Contains strictly derived EP scouting metrics and event labels (zero raw tracking coordinates or raw tables).
"""

from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from open_spaces import (
    GAME_IDS,
    SkillCornerDataset,
    build_leave_out_priors,
    evaluate_all_games,
    fit_closeout_physics,
    fit_open_spaces_model,
)
from open_spaces.metrics import _global_player_directory


def _clean(v):
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    if df is None or df.empty:
        return []
    return [{str(k): _clean(v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _fmt_clock(sec) -> str:
    if sec is None or (isinstance(sec, float) and math.isnan(sec)):
        return "--:--"
    s = max(0, int(round(float(sec))))
    return f"{s // 60}:{s % 60:02d}"


def _short_nm(full: str) -> str:
    parts = str(full or "").strip().split()
    if len(parts) <= 1:
        return str(full or "")
    return f"{parts[0][0]}. {' '.join(parts[1:])}"


def _fmt_zone(z: str) -> str:
    return {
        "rim": "Rim",
        "paint_non_ra": "Paint",
        "mid_range": "Mid-Range",
        "corner_3_left": "L Corner 3",
        "corner_3_right": "R Corner 3",
        "wing_3_left": "L Wing 3",
        "wing_3_right": "R Wing 3",
        "top_3": "Top 3",
    }.get(str(z), str(z))


def _compute_per_game_self_creation(games, dataset, model, min_duration_s: float = 0.4, step_frames: int = 5):
    p_names, p_teams, _ = _global_player_directory(games)
    min_frames = max(1, int(round(min_duration_s * 25.0)))
    rows = []
    events = []
    for g in games:
        fc_by_ch, end_by_ch = {}, {}
        for ch in g.events.get("chances", []):
            cid = str(ch["id"])
            if ch.get("frontcourtFrame") is not None:
                fc_by_ch[cid] = int(ch["frontcourtFrame"])
            end_by_ch[cid] = int(ch["endFrame"])
        first_sh = {}
        for sh in g.events.get("shots", []):
            cid = str(sh.get("chanceId") or "")
            if cid and sh.get("startFrame") is not None:
                first_sh[cid] = min(first_sh.get(cid, 10**9), int(sh["startFrame"]))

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
            if cid in first_sh:
                f1 = min(f1, first_sh[cid])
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
            d_ep = ep_peak - ep0
            led_sh = int(bool(tc.get("ledToShot")))
            outs = tc.get("outcomes") or []
            out_lbl = "/".join(str(x).title() for x in outs[:2]) if outs else ("Shot" if led_sh else "Hold")
            dur_s = round((f1 - f0) / 25.0, 1)
            rows.append({
                "game_id": int(g.game_id),
                "player_id": int(pid),
                "player_name": p_names.get(pid, str(pid)),
                "team": p_teams.get(pid, ""),
                "led_shot": led_sh,
                "ep_catch": ep0,
                "ep_peak": ep_peak,
                "delta_ep": d_ep,
            })
            events.append([
                int(g.game_id),
                int(tc.get("period") or 1),
                _fmt_clock(tc.get("startGameClock")),
                int(pid),
                f"{dur_s:.1f}s touch ({out_lbl}) · {ep0:.2f} -> {ep_peak:.2f}",
                out_lbl,
                round(d_ep, 3),
                cid,
            ])
    df = pd.DataFrame(rows)
    agg = df.groupby(["game_id", "player_id", "player_name", "team"], as_index=False).agg(
        n=("delta_ep", "count"),
        led_shots=("led_shot", "sum"),
        sum_ep_catch=("ep_catch", "sum"),
        sum_ep_peak=("ep_peak", "sum"),
        sum_delta_ep=("delta_ep", "sum"),
    )
    return agg, events


def _compute_per_game_offball_pos(games, model, step_frames: int = 5):
    p_names, p_teams, _ = _global_player_directory(games)
    ep_sum: dict[tuple[int, int], float] = {}
    cnt_map: dict[tuple[int, int], int] = {}
    ch_cnt_map: dict[tuple[int, int], int] = {}
    play_events = []

    for g in games:
        first_sh = {}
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
            ch_sum: dict[int, float] = {}
            ch_n: dict[int, int] = {}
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
                    v = float(ev["xpts_pass"][k])
                    key = (int(g.game_id), pid)
                    ep_sum[key] = ep_sum.get(key, 0.0) + v
                    cnt_map[key] = cnt_map.get(key, 0) + 1
                    ch_sum[pid] = ch_sum.get(pid, 0.0) + v
                    ch_n[pid] = ch_n.get(pid, 0) + 1
            pts_c = int(round(float(ch.get("ptsScored") or 0.0)))
            out_c = str(ch.get("outcome") or "").replace("_", " ").title() or f"{pts_c} pts"
            q_c = int(ch.get("period") or 1)
            clk_c = _fmt_clock(ch.get("startGameClock"))
            for pid, nc in ch_n.items():
                key = (int(g.game_id), pid)
                ch_cnt_map[key] = ch_cnt_map.get(key, 0) + 1
                if nc >= 5:  # >= 1.0s off-ball in this possession for meaningful play log rows
                    dur_s = round(nc * (step_frames / 25.0), 1)
                    play_events.append([
                        int(g.game_id),
                        q_c,
                        clk_c,
                        int(pid),
                        f"{dur_s:.1f}s off-ball ({out_c})",
                        f"{pts_c} pts",
                        round(ch_sum[pid] / nc, 3),
                        cid,
                        int(nc),
                    ])

    sec_per = step_frames / 25.0
    rows = []
    for (gid, pid), c in cnt_map.items():
        rows.append({
            "game_id": gid,
            "player_id": pid,
            "player_name": p_names.get(pid, str(pid)),
            "team": p_teams.get(pid, ""),
            "samples": c,
            "chances": ch_cnt_map.get((gid, pid), 0),
            "minutes": (c * sec_per) / 60.0,
            "sum_offball_ep": ep_sum[(gid, pid)],
        })
    return pd.DataFrame(rows), play_events


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = SkillCornerDataset()
    games = ds.load_all_games(GAME_IDS)
    glist = list(games.values())
    priors = build_leave_out_priors(ds, glist, subtract_held_out=True)
    co = fit_closeout_physics(glist, ds)
    model = fit_open_spaces_model(glist, ds, priors, co)
    res = evaluate_all_games(glist, ds, model)

    p_names, p_teams, _ = _global_player_directory(glist)

    # Index raw event metadata (period, clock, assisted shots) for crisp play descriptions
    shot_meta = {}
    pass_meta = {}
    drive_meta = {}
    pick_meta = {}
    obs_meta = {}
    assisted_pass_ids = set()

    for g in glist:
        # Match actual assists: made assisted shot -> latest completed pass from passerId to shooterId in same chance
        passes_by_ch: dict[str, list[dict]] = {}
        for ps in g.events.get("passes", []):
            pass_meta[ps["id"]] = (int(ps.get("period") or 1), _fmt_clock(ps.get("startGameClock")))
            passes_by_ch.setdefault(str(ps.get("chanceId") or ""), []).append(ps)
        for sh in g.events.get("shots", []):
            shot_meta[sh["id"]] = (
                int(sh.get("period") or 1),
                _fmt_clock(sh.get("startGameClock")),
                str(sh.get("complexShotType") or sh.get("shotType") or ""),
            )
            if sh.get("outcome") and sh.get("assisted") and sh.get("passerId") is not None:
                p_id = ds.canon_id(sh["passerId"])
                s_id = ds.canon_id(sh["shooterId"])
                sf = int(sh["startFrame"])
                cands = [
                    p for p in passes_by_ch.get(str(sh.get("chanceId") or ""), [])
                    if p.get("complete")
                    and ds.canon_id(p.get("passerId")) == p_id
                    and ds.canon_id(p.get("receiverId")) == s_id
                    and int(p.get("startFrame") or 0) <= sf
                ]
                if cands:
                    cands.sort(key=lambda p: int(p.get("startFrame") or 0))
                    assisted_pass_ids.add(cands[-1]["id"])
        for dr in g.events.get("drives", []):
            drive_meta[dr["id"]] = (int(dr.get("period") or 1), _fmt_clock(dr.get("startGameClock")))
        for pk in g.events.get("picks", []):
            pick_meta[pk["id"]] = (int(pk.get("period") or 1), _fmt_clock(pk.get("gameClock")))
        for ob in g.events.get("off_ball_screens", []):
            obs_meta[ob["id"]] = (int(ob.get("period") or 1), _fmt_clock(ob.get("gameClock")))

    games_meta = [
        {
            "game_id": int(g.game_id),
            "label": f"{g.home_team_name} vs. {g.away_team_name}",
            "short": f"{g.home_team_name[:12]} vs {g.away_team_name[:12]}",
            "home_team": g.home_team_name,
            "away_team": g.away_team_name,
        }
        for g in glist
    ]

    # 1 & 2. Shooters (Shot Selection & Shot-Making / POE)
    st = model.shot_table.copy()
    st["team"] = st["shooter_id"].map(lambda x: p_teams.get(int(x), ""))
    st["poe_prior"] = st["pts"] - st["oof_xpts_full"]
    shooters_pg = st.groupby(["game_id", "shooter_id", "shooter_name", "team"], as_index=False).agg(
        fga=("made", "count"),
        fgm=("made", "sum"),
        pts=("pts", "sum"),
        sum_ep=("oof_xpts_full", "sum"),
        sum_poe=("poe_prior", "sum"),
    ).rename(columns={"shooter_id": "player_id", "shooter_name": "player_name"})

    # [game_id, qtr, clk, shooter_id, desc, result, ep_release, poe]
    shot_events = []
    for _, r in st.iterrows():
        q, clk, stype = shot_meta.get(r["shot_id"], (1, "--:--", ""))
        z_lbl = _fmt_zone(r["zone"])
        cns_tag = "C&S " if r["cns"] else ""
        mk_lbl = f"{int(r['pt_val'])}PT Make" if r["made"] else f"{int(r['pt_val'])}PT Miss"
        shot_events.append([
            int(r["game_id"]), q, clk, int(r["shooter_id"]),
            f"{cns_tag}{z_lbl} ({r['hoop_dist']:.1f} ft, def {r['min_front_d']:.1f} ft)",
            mk_lbl,
            round(float(r["oof_xpts_full"]), 3),
            round(float(r["poe_prior"]), 3),
            str(r["chance_id"]),
        ])

    # 3. Self Shot Creation
    self_pg, self_events = _compute_per_game_self_creation(glist, ds, model)

    # 4. Drive Creation
    dr_df = res["drives"]["drives"]
    drives_pg = dr_df.groupby(["game_id", "driver_id", "driver_name", "team"], as_index=False).agg(
        n=("drive_id", "count"),
        blowbys=("blowby", "sum"),
        sum_delta_team_ep=("delta_team_ep", "sum"),
        sum_chance_pts=("chance_pts", "sum"),
    ).rename(columns={"driver_id": "player_id", "driver_name": "player_name"})

    # [game_id, qtr, clk, driver_id, desc, pts_str, delta_team_ep]
    drive_events = []
    for _, r in dr_df.iterrows():
        q, clk = drive_meta.get(r["drive_id"], (1, "--:--"))
        bb = "Blowby" if r["blowby"] else "Contained"
        et = str(r["end_type"]).replace("_", " ").title()
        drive_events.append([
            int(r["game_id"]), q, clk, int(r["driver_id"]),
            f"{bb} drive ({et}) · Team EP {r['team_ep_0']:.2f} -> {r['team_ep_peak']:.2f}",
            f"{int(round(r['chance_pts']))} pts",
            round(float(r["delta_team_ep"]), 3),
            str(r["chance_id"]),
        ])

    # 5, 6, 7 & 15. PnR Handlers, On-Ball Screens, On-Ball Rolls & PnR Coverage
    pk_df = res["pnr"]["picks"]
    pnr_h_pg = pk_df.groupby(["game_id", "handler_id", "handler_name", "team"], as_index=False).agg(
        n=("pick_id", "count"),
        direct_n=("direct", "sum"),
        sum_delta_team_ep=("delta_team_ep", "sum"),
        sum_chance_pts=("chance_pts", "sum"),
    ).rename(columns={"handler_id": "player_id", "handler_name": "player_name"})

    pnr_s_pg = pk_df.groupby(["game_id", "screener_id", "screener_name", "team"], as_index=False).agg(
        n=("pick_id", "count"),
        direct_n=("direct", "sum"),
        sum_delta_team_ep=("delta_team_ep", "sum"),
        sum_delta_roll=("delta_screener_xpts", "sum"),
        sum_chance_pts=("chance_pts", "sum"),
    ).rename(columns={"screener_id": "player_id", "screener_name": "player_name"})

    # [game_id, qtr, clk, handler_id, screener_id, coverage, desc, pts_str, delta_team_ep, delta_roll]
    pnr_events = []
    for _, r in pk_df.iterrows():
        q, clk = pick_meta.get(r["pick_id"], (1, "--:--"))
        dtag = "Direct" if r["direct"] else "Secondary"
        h_s = _short_nm(r["handler_name"])
        s_s = _short_nm(r["screener_name"])
        pnr_events.append([
            int(r["game_id"]), q, clk, int(r["handler_id"]), int(r["screener_id"]), str(r["coverage"]),
            f"{dtag} PnR ({h_s} / {s_s}) vs. {r['coverage']}",
            f"{int(round(r['chance_pts']))} pts",
            round(float(r["delta_team_ep"]), 3),
            round(float(r["delta_screener_xpts"]), 3),
            str(r["chance_id"]),
        ])

    # 8 & 9. Passers (Passing Value & Passing Vision)
    ps_df = res["passes"].copy()
    ps_df["is_assist"] = ps_df["pass_id"].isin(assisted_pass_ids).astype(int)
    ps_df["has_val"] = ps_df["xpts_created"].notna().astype(int)
    ps_df["has_vis"] = ps_df["vision_gap"].notna().astype(int)
    passers_pg = ps_df.groupby(["game_id", "passer_id", "passer_name", "team"], as_index=False).agg(
        passes=("pass_id", "count"),
        completions=("complete", "sum"),
        assists=("is_assist", "sum"),
        assist_opps=("assist_opp", "sum"),
        n_val=("has_val", "sum"),
        sum_val=("xpts_created", "sum"),
        n_vis=("has_vis", "sum"),
        sum_vis=("vision_gap", "sum"),
        opt_n=("found_best_option", "sum"),
    ).rename(columns={"passer_id": "player_id", "passer_name": "player_name"})

    # Index pass_id -> chance_id
    pass_cid = {}
    for g in glist:
        for ps in g.events.get("passes", []):
            pass_cid[ps["id"]] = str(ps.get("chanceId") or "")

    # [game_id, qtr, clk, passer_id, desc, result, val_ep, vis_gap, chance_id]
    pass_events = []
    for _, r in ps_df.iterrows():
        q, clk = pass_meta.get(r["pass_id"], (1, "--:--"))
        rec_nm = _short_nm(p_names.get(int(r["receiver_id"]), "")) if pd.notna(r["receiver_id"]) else "Teammate"
        if r["is_assist"]:
            res_lbl = "Assist"
        elif r["assist_opp"]:
            res_lbl = "Ast Opp"
        elif r["turnover"]:
            res_lbl = "Turnover"
        elif r["complete"]:
            res_lbl = "Complete"
        else:
            res_lbl = "Incomplete"
        v_ep = _clean(r["xpts_created"])
        v_vis = _clean(r["vision_gap"])
        px_s = f"{r['passer_xpts_rel']:.2f}" if pd.notna(r["passer_xpts_rel"]) else "-"
        rx_s = f"{r['rec_xpts_catch']:.2f}" if pd.notna(r["rec_xpts_catch"]) else "-"
        pass_events.append([
            int(r["game_id"]), q, clk, int(r["passer_id"]),
            f"Pass to {rec_nm} ({px_s} -> {rx_s} EP)",
            res_lbl,
            round(v_ep, 3) if v_ep is not None else None,
            round(v_vis, 3) if v_vis is not None else None,
            pass_cid.get(r["pass_id"], ""),
        ])

    # 10. Off-Ball Positioning
    obp_pg, obp_events = _compute_per_game_offball_pos(glist, model)

    # 11, 12 & 16. Off-Ball Cutters, Off-Ball Screeners & Off-Ball Coverage
    obs_df = res["offball_screens"]["screens"]
    cutters_pg = obs_df.groupby(["game_id", "cutter_id", "cutter_name", "team"], as_index=False).agg(
        n=("screen_id", "count"),
        touches=("led_to_touch", "sum"),
        sum_delta_cut=("delta_cutter_xpts", "sum"),
        sum_chance_pts=("chance_pts", "sum"),
    ).rename(columns={"cutter_id": "player_id", "cutter_name": "player_name"})

    ob_scr_pg = obs_df.groupby(["game_id", "screener_id", "screener_name", "team"], as_index=False).agg(
        n=("screen_id", "count"),
        sum_delta_team_ep=("delta_team_ep", "sum"),
        sum_chance_pts=("chance_pts", "sum"),
    ).rename(columns={"screener_id": "player_id", "screener_name": "player_name"})

    # [game_id, qtr, clk, cutter_id, screener_id, coverage, desc, pts_str, delta_cut, delta_team_ep, pts_num]
    obs_events = []
    for _, r in obs_df.iterrows():
        q, clk = obs_meta.get(r["screen_id"], (1, "--:--"))
        c_s = _short_nm(r["cutter_name"])
        s_s = _short_nm(r["screener_name"])
        t_lbl = " · Touch" if r["led_to_touch"] else ""
        obs_events.append([
            int(r["game_id"]), q, clk, int(r["cutter_id"]), int(r["screener_id"]), str(r["coverage"]),
            f"Off-ball ({c_s} off {s_s}) vs. {r['coverage']}{t_lbl}",
            f"{int(round(r['chance_pts']))} pts",
            round(float(r["delta_cutter_xpts"]), 3),
            round(float(r["delta_team_ep"]), 3),
            round(float(r["chance_pts"]), 2),
            str(r["chance_id"]),
        ])

    # 13 & 14. Team Ratings & Play Types
    ple = res["play_level_ep"]
    off_pg = ple.groupby(["game_id", "posteam"], as_index=False).agg(
        off_plays=("play_id", "count"),
        sum_ep_off=("ep_end", "sum"),
        sum_pts_off=("actual_pts", "sum"),
    ).rename(columns={"posteam": "team"})
    def_pg = ple.groupby(["game_id", "defteam"], as_index=False).agg(
        def_plays=("play_id", "count"),
        sum_ep_def=("ep_end", "sum"),
        sum_pts_def=("actual_pts", "sum"),
    ).rename(columns={"defteam": "team"})
    team_pg = off_pg.merge(def_pg, on=["game_id", "team"], how="outer").fillna(0)

    tag_sets = {
        "Direct PnR": set(),
        "Drives": set(),
        "Post-Ups": set(),
        "Off-Ball Screens": set(),
        "Handoffs": set(),
        "Isolations": set(),
    }
    for g in glist:
        for pk in g.events.get("picks", []):
            if pk.get("direct") and pk.get("chanceId"):
                tag_sets["Direct PnR"].add(str(pk["chanceId"]))
        for k, lbl in (("drives", "Drives"), ("posts", "Post-Ups"), ("off_ball_screens", "Off-Ball Screens"), ("handoffs", "Handoffs"), ("isolations", "Isolations")):
            for ev in g.events.get(k, []):
                if ev.get("chanceId"):
                    tag_sets[lbl].add(str(ev["chanceId"]))

    cid_to_tags: dict[str, list[str]] = {}
    for lbl, id_set in tag_sets.items():
        for cid in id_set:
            cid_to_tags.setdefault(cid, []).append(lbl)

    pt_rows = []
    cids = ple["chance_id"].astype(str)
    for lbl, id_set in tag_sets.items():
        sub = ple[cids.isin(id_set)]
        for (gid, tm), grp in sub.groupby(["game_id", "posteam"]):
            pt_rows.append({
                "game_id": int(gid),
                "team": str(tm),
                "play_design": lbl,
                "n": int(len(grp)),
                "sum_ep_end": float(grp["ep_end"].sum()),
                "sum_pts": float(grp["actual_pts"].sum()),
            })
    play_types_pg = pd.DataFrame(pt_rows)

    # [game_id, qtr, clk, posteam, defteam, tags, desc, pts_str, ep_end]
    team_events = []
    for _, r in ple.iterrows():
        cid = str(r["chance_id"])
        tags = cid_to_tags.get(cid, [])
        sh_nm = _short_nm(r["shooter_name"]) if str(r.get("shooter_name") or "").strip() else ""
        pt_lbl = str(r["play_type"]).replace("_", " ").upper()
        tag_str = ", ".join(tags[:2]) if tags else "Half-court"
        desc = f"{tag_str} · {sh_nm} ({pt_lbl})" if sh_nm else f"{tag_str} ({pt_lbl})"
        team_events.append([
            int(r["game_id"]), int(r["qtr"]), _fmt_clock(r["quarter_seconds_remaining"]),
            str(r["posteam"]), str(r["defteam"]), tags, desc,
            f"{int(round(r['actual_pts']))} pts",
            round(float(r["ep_end"]), 3),
            cid,
        ])

    # Lightweight play index metadata per chance_id (full 60-fps Figure 1 + Figure 2 live in outputs/plays/game_<gid>.js)
    featured_cid = ""
    for g in glist:
        for pk in g.events.get("picks", []):
            if pk.get("id") == "pick-184439-1-20":
                featured_cid = str(pk["chanceId"])
                break

    # Map every chance_id directly from raw chances (covers 100% of picks/screens, zero blank def_team!)
    cid_to_defteam: dict[str, str] = {}
    cid_shot_flags: dict[str, tuple[bool, bool]] = {}
    for g in glist:
        tmap_g = {g.home_team_id: g.home_team_name, g.away_team_id: g.away_team_name}
        for ch in g.events.get("chances", []):
            cid_to_defteam[str(ch["id"])] = tmap_g.get(int(ch["defTeamId"]), "")
        sh_by_ch: dict[str, list] = {}
        for sh in g.events.get("shots", []):
            cid_s = str(sh.get("chanceId") or "")
            if cid_s:
                sh_by_ch.setdefault(cid_s, []).append(sh)
        for cid_s, sh_list in sh_by_ch.items():
            sh_list.sort(key=lambda s: int(s.get("startFrame") or 0))
            sh0 = sh_list[0]
            cid_shot_flags[cid_s] = (bool(sh0.get("outcome")), bool(sh0.get("three")))

    # Reconcile playable replays & exact replay peaks against outputs/plays/game_*.js if built
    bundle_peaks: dict[str, float] = {}
    plays_dir = out_dir / "plays"
    if plays_dir.exists():
        for bp in sorted(plays_dir.glob("game_*.js")):
            btxt = bp.read_text(encoding="utf-8")
            eq_idx = btxt.find("]=")
            if eq_idx >= 0:
                bdict = json.loads(btxt[eq_idx + 2:].rstrip(";\n"))
                for b_cid, b_pl in bdict.items():
                    if b_pl and b_pl.get("frames"):
                        bundle_peaks[str(b_cid)] = round(float(b_pl.get("peak_blep", 0.0)), 3)

    chance_index = {}
    for _, r in ple.iterrows():
        cid = str(r["chance_id"])
        is_playable = (cid in bundle_peaks) if bundle_peaks else True
        if not is_playable:
            continue
        made_f, is3_f = cid_shot_flags.get(cid, (None, None))
        chance_index[cid] = {
            "g": int(r["game_id"]),
            "q": int(r["qtr"]),
            "clk": _fmt_clock(r["quarter_seconds_remaining"]),
            "off": str(r["posteam"]),
            "def": str(r["defteam"]),
            "pts": int(round(float(r["actual_pts"]))),
            "out": str(r["play_type"]).replace("_", " ").upper(),
            "made": made_f,
            "is3": is3_f,
            "sh": _short_nm(r["shooter_name"]) if str(r.get("shooter_name") or "").strip() else "",
            "tags": cid_to_tags.get(cid, []),
            "ep0": round(float(r["ep"]), 3),
            "peak": bundle_peaks.get(cid, round(float(r["ep_peak"]), 3)),
            "end": round(float(r["ep_end"]), 3),
        }

    # 15 & 16. PnR & Off-Ball Coverages per game & defending team
    pk_df = pk_df.copy()
    pk_df["def_team"] = pk_df["chance_id"].astype(str).map(cid_to_defteam).fillna("")
    pnr_cov_pg = pk_df.groupby(["game_id", "def_team", "coverage"], as_index=False).agg(
        n=("pick_id", "count"),
        sum_delta_team_ep=("delta_team_ep", "sum"),
        sum_chance_pts=("chance_pts", "sum"),
    )
    obs_df = obs_df.copy()
    obs_df["def_team"] = obs_df["chance_id"].astype(str).map(cid_to_defteam).fillna("")
    obs_cov_pg = obs_df.groupby(["game_id", "def_team", "coverage"], as_index=False).agg(
        n=("screen_id", "count"),
        touches=("led_to_touch", "sum"),
        sum_delta_cutter=("delta_cutter_xpts", "sum"),
        sum_delta_team_ep=("delta_team_ep", "sum"),
        sum_chance_pts=("chance_pts", "sum"),
    )

    payload = {
        "featured_cid": featured_cid,
        "games": games_meta,
        "teams": sorted(set(ple["posteam"].unique()) | set(ple["defteam"].unique())),
        "shooters": _records(shooters_pg),
        "self_creation": _records(self_pg),
        "drives": _records(drives_pg),
        "pnr_handlers": _records(pnr_h_pg),
        "pnr_screeners": _records(pnr_s_pg),
        "passers": _records(passers_pg),
        "offball_positioning": _records(obp_pg),
        "offball_cutters": _records(cutters_pg),
        "offball_screeners": _records(ob_scr_pg),
        "team_ratings": _records(team_pg),
        "play_types": _records(play_types_pg),
        "pnr_coverage": _records(pnr_cov_pg),
        "offball_coverage": _records(obs_cov_pg),
        "events": {
            "shots": shot_events,
            "self_creation": self_events,
            "drives": drive_events,
            "pnr": pnr_events,
            "passes": pass_events,
            "offball_pos": obp_events,
            "offball_screens": obs_events,
            "team_plays": team_events,
        },
        "timelines": chance_index,
    }

    js_path = out_dir / "leaderboards_data.js"
    js_path.write_text("window.EP_LEADERBOARDS = " + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";\n")
    print(f"Wrote {js_path} ({js_path.stat().st_size / 1024:.1f} KB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
