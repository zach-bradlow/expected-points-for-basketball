"""Generate publication PNG figures, synchronized MP4 play animations, and interactive HTML viewer."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from open_spaces import (
    GAME_IDS,
    SkillCornerDataset,
    build_leave_out_priors,
    fit_closeout_physics,
    fit_open_spaces_model,
)
from open_spaces.viz import (
    animate_play_mp4,
    animate_split_play_gifs,
    export_interactive_play_html,
    export_multi_play_interactive_html,
    plot_calibration_reliability_figure,
    plot_play_timeline_figure,
    plot_prior_and_team_surface_figure,
    plot_scouting_leaderboard_figure,
)


def _find_event(events_list: list, eid: str) -> dict:
    for e in events_list:
        if e.get("id") == eid:
            return e
    raise KeyError(f"Event {eid} not found")


def _find_chance(game, chance_id: str) -> dict:
    for c in game.events["chances"]:
        if c["id"] == chance_id:
            return c
    raise KeyError(f"Chance {chance_id} not found")


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = SkillCornerDataset()
    games = ds.load_all_games(GAME_IDS)
    priors = build_leave_out_priors(ds, games.values(), subtract_held_out=True)
    co = fit_closeout_physics(games.values(), ds)
    model = fit_open_spaces_model(games.values(), ds, priors, co)

    active_ids = set().union(*[g.player_names.keys() for g in games.values()])
    pt = priors.table.loc[priors.table.index.isin(active_ids)]
    sniper_id = int(pt.sort_values("eb_above_break_3", ascending=False).index[0])
    big_id = int(pt.sort_values("eb_above_break_3", ascending=True).index[0])

    # Bonus Figure (Notebook & Video): Sniper vs Non-Shooter vs Live Reachable Team Surface
    g_rm = games[184439]
    cand_shots = [s for s in g_rm.events["shots"] if s["three"] and s["catchAndShoot"] and s.get("createdFromPaint")]
    s0 = cand_shots[0]
    f_bonus = plot_prior_and_team_surface_figure(
        model, g_rm, int(s0["startFrame"]) - 12, int(s0["offTeamId"]),
        sniper_id=sniper_id, big_id=big_id,
        out_path=out_dir / "fig_bonus_priors_contrast.png",
    )
    print(f"[1/6] Saved {f_bonus} ({time.time()-t0:.1f}s)", flush=True)

    # README Figure 1: Full 5-Player Real Madrid Sequence (Physics-Reachable BLEP Floor + Exact Integral)
    pk_rm = _find_event(g_rm.events["picks"], "pick-184439-1-20")
    ch_rm = _find_chance(g_rm, pk_rm["chanceId"])
    f_start_rm = max(int(ch_rm["startFrame"]), 12400)
    shots_rm = [s for s in g_rm.events["shots"] if s["chanceId"] == pk_rm["chanceId"]]
    f_end_rm = min(int(ch_rm["endFrame"]), int(shots_rm[0]["startFrame"]) + 2 if shots_rm else 12582)

    markers_rm = [
        ((12405 - f_start_rm) / 25.0, "1. Okeke Screen"),
        ((12470 - f_start_rm) / 25.0, "2. Secondary PnR"),
        ((12507 - f_start_rm) / 25.0, "3. Kick-Out + Closeout"),
        ((12545 - f_start_rm) / 25.0, "4. Dump-Off: Rim FGM"),
    ]
    snaps_rm = [
        (12405, "1. Okeke Off-Ball Screen"),
        (12495, "2. Campazzo PnR Collapse"),
        (12530, "3. Abalde Closeout Erase"),
        (12560, "4. Tavares Catch Peak"),
    ]
    phase_notes_rm = [
        (0.00, "1. Setup & Off-Ball Screen: Okeke screens for Llull; Abalde spaces right corner, Campazzo & Tavares top."),
        (1.60, "2. Swing & Ball Screen: Llull swings to Campazzo; Tavares sets middle PnR (over+show, direct=false)."),
        (3.40, "3. PnR Paint Collapse: Campazzo turns corner drawing 2; Tavares dives down lane; Okeke & Abalde pin corners."),
        (4.25, "4. Kick-Out & Closeout: Campazzo whips to Abalde; defender closes out erasing corner 3 as Tavares seals rim."),
        (5.75, "5. Dump-Off & Dunk: Abalde dumps inside; Tavares peaks at 1.84 on the catch (6.4s), takes 1 dribble, and dunks at 7.2s."),
    ]

    f1, tl_rm = plot_play_timeline_figure(
        model, g_rm, f_start_rm, f_end_rm, int(pk_rm["offTeamId"]),
        title="Visualizing Expected Points (EP): Real Madrid 5-Player Live Play Walkthrough (Live Court, Option-Weighted Team EP & Player Curves)",
        out_path=out_dir / "fig1_play_walkthrough_ep.png",
        event_markers=markers_rm,
        snap_specs=snaps_rm,
    )
    max_err = float(np.max(np.abs(sum(tl_rm[f"p{k}_opt_share"] for k in range(5)) - tl_rm["team_floor_soft"])))
    print(f"[2/6] Saved {f1} (team_blep={tl_rm['team_floor_soft'].min():.2f}->{tl_rm['team_floor_soft'].max():.2f}, peak_opt={tl_rm['team_floor_max'].max():.2f}, exact_sum_err={max_err:.2e}, {time.time()-t0:.1f}s)", flush=True)

    # README Figure 2: 4-Panel Scouting & Game-Planning Leaderboard Dashboard + Notebook Calibration Reliability Diagram
    f2 = plot_scouting_leaderboard_figure(out_dir, out_dir / "fig2_scouting_leaderboard_ep.png")
    f_cal = plot_calibration_reliability_figure(model, out_dir / "fig_calibration_reliability.png")
    print(f"[3/6] Saved {f2} + {f_cal.name} ({time.time()-t0:.1f}s)", flush=True)

    # Signature Play 2 & 3 metadata (used in both multi-play interactive HTML and MP4 animations)
    co_pm = _find_event(g_rm.events["closeouts"], "closeout-184439-4-3")
    f_s_co = int(co_pm["startFrame"]) - 20
    f_e_co = int(co_pm["endFrame"]) + 20
    fr_cs = g_rm.get_oriented_frame(int(co_pm["startFrame"]), int(co_pm["offTeamId"]))
    fr_ce = g_rm.get_oriented_frame(int(co_pm["endFrame"]), int(co_pm["offTeamId"]))
    pm_id = ds.canon_id(co_pm["ballhandlerId"])
    loc_pm = co_pm.get("location")
    m_be = [i for i, pid in enumerate(fr_ce["off_ids"]) if int(pid) == pm_id]
    end_xy_pm = fr_ce["off_xy"][m_be[0]] if (co_pm.get("bhrAction") == "shot" and m_be) else loc_pm
    x_s_pm = model.evaluate_single_shot_context(pm_id, loc_pm, fr_cs["def_xy"], fr_cs["def_vxy"], catch_and_shoot=True, is_three_override=True)
    x_e_pm = model.evaluate_single_shot_context(pm_id, end_xy_pm, fr_ce["def_xy"], fr_ce["def_vxy"], catch_and_shoot=True, is_three_override=True)
    erase_pm = x_s_pm - x_e_pm

    g_bk = games[114086]
    pk_ind = _find_event(g_bk.events["picks"], "pick-114086-1-31")
    ch_ind = _find_chance(g_bk, pk_ind["chanceId"])
    f_s_in = max(int(ch_ind["startFrame"]), int(pk_ind["frame"]) - 20)
    f_e_in = min(int(ch_ind["endFrame"]), int(pk_ind["frame"]) + 100)

    def _pid_by_surname(game_obj, surname: str):
        for pid, nm in game_obj.player_names.items():
            if surname.lower() in nm.lower():
                return int(pid)
        return None

    pause_moments_rm = [
        {
            "frame": 12404,
            "badge": "1",
            "heading": "Off-Ball Screen (0.2s)",
            "caption": "Okeke screens for Llull (0.91) while Tavares holds up top (Team EP 0.91).",
            "highlight_pid": _pid_by_surname(g_rm, "Okeke"),
        },
        {
            "frame": 12494,
            "badge": "2",
            "heading": "Secondary PnR Collapse (3.8s)",
            "caption": "Campazzo turns Tavares's secondary screen (59% next-shot prob.), shifting help as Okeke lifts to 1.15 (Team EP 0.91).",
            "highlight_pid": _pid_by_surname(g_rm, "Campazzo"),
        },
        {
            "frame": 12530,
            "badge": "3",
            "heading": "Kick-Out and Closeout (5.2s)",
            "caption": "Skip pass puts Abalde at 1.17 (74% next-shot prob., Team EP 1.12); closeout drops him to 0.95 as Tavares seals rim (1.16).",
            "highlight_pid": _pid_by_surname(g_rm, "Abalde"),
        },
        {
            "frame": 12560,
            "badge": "4",
            "heading": "Dump-Off Catch Peak (6.4s)",
            "caption": "Abalde dumps inside; Tavares catches at peak rim threat (~1.83 EP, ~91% next-shot prob., ~1.74 Team EP) before 1 power dribble and the 7.2s dunk.",
            "highlight_pid": _pid_by_surname(g_rm, "Tavares"),
        },
    ]

    # Multi-play interactive HTML5 coaching replay (clean Big Data Bowl design, full shot flight + key-moment pauses)
    sh_rm_0 = shots_rm[0] if shots_rm else None
    sh_rm_f = int(sh_rm_0["startFrame"]) if sh_rm_0 else f_end_rm
    sh_rm_ef = int(sh_rm_0.get("endFrame") or (sh_rm_f + 16)) if sh_rm_0 else (f_end_rm + 12)
    shots_co = [s for s in g_rm.events["shots"] if s["chanceId"] == co_pm["chanceId"]]
    sh_co_0 = shots_co[-1] if shots_co else None
    sh_co_f = int(sh_co_0["startFrame"]) if sh_co_0 else f_e_co
    sh_co_ef = int(sh_co_0.get("endFrame") or (sh_co_f + 28)) if sh_co_0 else f_e_co
    shots_in = [s for s in g_bk.events["shots"] if s["chanceId"] == pk_ind["chanceId"]]
    sh_in_0 = shots_in[-1] if shots_in else None
    sh_in_f = int(sh_in_0["startFrame"]) if sh_in_0 else f_e_in
    sh_in_ef = int(sh_in_0.get("endFrame") or (sh_in_f + 28)) if sh_in_0 else f_e_in

    html_p = export_multi_play_interactive_html(
        model,
        play_specs=[
            {
                "game": g_rm,
                "start_frame": f_start_rm,
                "end_frame": max(f_end_rm, sh_rm_ef + 10),
                "shot_frame": sh_rm_f,
                "shot_end_frame": sh_rm_ef,
                "shot_result": "2PT MAKE",
                "shot_made": True,
                "off_team_id": int(pk_rm["offTeamId"]),
                "tab": "1. Real Madrid PnR to Rim FGM",
                "title": "Expected Points (EP) Live Play Replay: Real Madrid 5-Player Possession",
                "subtitle": "Okeke Off-Ball Screen, Tavares Secondary PnR, Abalde Closeout, Dump-Off Dunk (click moments below to jump or toggle Auto-Pause)",
                "phase_notes": phase_notes_rm,
                "pause_moments": pause_moments_rm,
            },
            {
                "game": g_rm,
                "start_frame": f_s_co,
                "end_frame": max(f_e_co, sh_co_ef + 10),
                "shot_frame": sh_co_f if sh_co_0 else None,
                "shot_end_frame": sh_co_ef if sh_co_0 else None,
                "shot_result": ("3PT " if (sh_co_0 and sh_co_0.get("three")) else "2PT ") + ("MAKE" if (sh_co_0 and sh_co_0.get("outcome")) else "MISS") if sh_co_0 else "",
                "shot_made": bool(sh_co_0.get("outcome")) if sh_co_0 else None,
                "off_team_id": int(co_pm["offTeamId"]),
                "tab": f"2. Campazzo Closeout (-{erase_pm:.2f} EP)",
                "title": f"Closeout Erase (-{erase_pm:.2f} EP): Facundo Campazzo Closing 17.0 to 1.3 ft on Patty Mills",
                "subtitle": "In-Flight and Post-Catch Expected Points Erased Without Allowing a Blowby",
                "phase_notes": [
                    (0.00, "1. Pass Release: Patty Mills spots up wide open behind the arc as Campazzo begins his closeout."),
                    (0.80, "2. In-Flight Recovery: Campazzo closes rapidly during ball flight without surrendering a drive lane."),
                    (1.50, f"3. Contested Release: Campazzo closes 17.0 to 1.3 ft, erasing {erase_pm:.2f} expected points cleanly."),
                ],
            },
            {
                "game": g_bk,
                "start_frame": f_s_in,
                "end_frame": max(f_e_in, sh_in_ef + 10),
                "shot_frame": sh_in_f if sh_in_0 else None,
                "shot_end_frame": sh_in_ef if sh_in_0 else None,
                "shot_result": ("3PT " if (sh_in_0 and sh_in_0.get("three")) else "2PT ") + ("MAKE" if (sh_in_0 and sh_in_0.get("outcome")) else "MISS") if sh_in_0 else "",
                "shot_made": bool(sh_in_0.get("outcome")) if sh_in_0 else None,
                "off_team_id": int(pk_ind["offTeamId"]),
                "tab": "3. Secondary PnR Gravity to 3PT FGM",
                "title": "Secondary PnR Gravity (Omitted from Season CSVs): Baskonia Screen to Weak-Side 3PT Make",
                "subtitle": "45.6% of ACB Picks Are Secondary Screens: Live EP Captures the Weak-Side Collapse and Skip Pass",
                "phase_notes": [
                    (0.00, "1. Secondary Action: Ball screen (absent from season aggregates) shifts help defense."),
                    (0.80, "2. Paint Collapse and Kick-Out: Help pulls off weak-side shooter; pass cashes in open 3PT EP."),
                ],
            },
        ],
        out_html=out_dir / "interactive_campazzo_tavares_pnr.html",
        step_frames=2,
        grid_step=1.25,
    )
    print(f"[4/6] Saved multi-play {html_p} ({time.time()-t0:.1f}s)", flush=True)

    # README Figures 1 & 2: Two separate smooth (pause only at shot finish) synchronized GIFs + MP4s
    g1_court, g2_tl = animate_split_play_gifs(
        model, g_rm, f_start_rm, max(f_end_rm, sh_rm_ef + 10), int(pk_rm["offTeamId"]),
        out_court_gif=out_dir / "fig1_live_court_ep.gif",
        out_timeline_gif=out_dir / "fig2_team_ep_timeline.gif",
        out_court_mp4=out_dir / "fig1_live_court_ep.mp4",
        out_timeline_mp4=out_dir / "fig2_team_ep_timeline.mp4",
        step_frames=2,
        grid_step=1.0,
        phase_notes=phase_notes_rm,
        key_markers=pause_moments_rm,
        shot_frame=sh_rm_f,
        shot_end_frame=sh_rm_ef,
        shot_result="2PT MAKE",
        shot_made=True,
    )
    print(f"[5a/6] Saved smooth split GIFs: {g1_court.name} + {g2_tl.name} ({time.time()-t0:.1f}s)", flush=True)

    # Combined smooth HD MP4 for YouTube video
    a1 = animate_play_mp4(
        model, g_rm, f_start_rm, max(f_end_rm, sh_rm_ef + 10), int(pk_rm["offTeamId"]),
        out_mp4=out_dir / "anim1_campazzo_tavares_pnr.mp4",
        out_gif=out_dir / "fig1_play_walkthrough_ep.gif",
        title="Visualizing Expected Points (EP): Real Madrid 5-Player Live Possession (Q1 vs. Tenerife)",
        step_frames=2,
        grid_step=1.0,
        phase_notes=phase_notes_rm,
        pause_moments=pause_moments_rm,
        pause_seconds=1.9,
        mp4_pauses=False,
        shot_frame=sh_rm_f,
        shot_end_frame=sh_rm_ef,
        shot_result="2PT MAKE",
        shot_made=True,
    )
    print(f"[5/6] Finished walkthrough animation ({'MP4 + ' if a1.exists() else ''}fig1_play_walkthrough_ep.gif, {time.time()-t0:.1f}s)", flush=True)

    a2 = animate_play_mp4(
        model, g_rm, f_s_co, max(f_e_co, sh_co_ef + 10), int(co_pm["offTeamId"]),
        out_mp4=out_dir / "anim2_campazzo_closeout_patty_mills.mp4",
        title=f"Closeout Erase (-{erase_pm:.2f} EP): Facundo Campazzo Closing 17.0 to 1.3 ft on Patty Mills",
        step_frames=2,
        grid_step=1.0,
        mp4_pauses=False,
        shot_frame=sh_co_f if sh_co_0 else None,
        shot_end_frame=sh_co_ef if sh_co_0 else None,
        shot_result=("3PT " if (sh_co_0 and sh_co_0.get("three")) else "2PT ") + ("MAKE" if (sh_co_0 and sh_co_0.get("outcome")) else "MISS") if sh_co_0 else "",
        shot_made=bool(sh_co_0.get("outcome")) if sh_co_0 else None,
    )
    print(f"[6/6] Closeout clip {'saved: ' + str(a2) if a2.exists() else 'skipped MP4 (no ffmpeg)'} (erase={erase_pm:.2f} xPts, {time.time()-t0:.1f}s)", flush=True)

    a3 = animate_play_mp4(
        model, g_bk, f_s_in, max(f_e_in, sh_in_ef + 10), int(pk_ind["offTeamId"]),
        out_mp4=out_dir / "anim3_indirect_pnr_gravity.mp4",
        title="Secondary PnR Gravity (Omitted from Season CSVs): Baskonia Screen to Weak-Side 3PT Make",
        step_frames=2,
        grid_step=1.0,
        mp4_pauses=False,
        shot_frame=sh_in_f if sh_in_0 else None,
        shot_end_frame=sh_in_ef if sh_in_0 else None,
        shot_result=("3PT " if (sh_in_0 and sh_in_0.get("three")) else "2PT ") + ("MAKE" if (sh_in_0 and sh_in_0.get("outcome")) else "MISS") if sh_in_0 else "",
        shot_made=bool(sh_in_0.get("outcome")) if sh_in_0 else None,
    )
    print(f"[Bonus] Secondary PnR clip {'saved: ' + str(a3) if a3.exists() else 'skipped MP4 (no ffmpeg)'} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
