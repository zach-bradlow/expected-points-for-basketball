"""Build a full-game interactive Expected Points (EP) Film Room HTML (all shot possessions across Q1-Q4).

Usage:
    python scripts/build_full_game_replay.py                # default: game 184439 (Real Madrid vs. Tenerife)
    python scripts/build_full_game_replay.py --game 184439 --curated-t3
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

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
from open_spaces.data import FPS, HOOP_XY, GameBundle
from open_spaces.viz import _badge_surname, export_multi_play_interactive_html
from open_spaces.xpts import _front_contest_geometry


def _fmt_clock(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


def _pid_by_surname(game: GameBundle, surname: str) -> Optional[int]:
    for pid, nm in game.player_names.items():
        if surname.lower() in nm.lower():
            return int(pid)
    return None


def build_game_possession_specs(
    game: GameBundle,
    max_window_s: Optional[float] = None,
    min_frames: int = 10,
    include_non_shots: bool = True,
    ds: Optional[SkillCornerDataset] = None,
) -> List[dict]:
    """Build chronological play_specs for EVERY valid half-court possession across Q1-Q4 (shots, turnovers & fouls)."""
    shots_by_ch: Dict[str, list] = {}
    for s in game.events.get("shots", []):
        shots_by_ch.setdefault(s["chanceId"], []).append(s)
    tovs_by_ch: Dict[str, list] = {}
    for t in game.events.get("turnovers", []):
        tovs_by_ch.setdefault(t["chanceId"], []).append(t)
    fouls_by_ch: Dict[str, list] = {}
    for fl in game.events.get("fouls", []):
        fouls_by_ch.setdefault(fl["chanceId"], []).append(fl)
    picks_by_ch: Dict[str, list] = {}
    for e in game.events.get("picks", []):
        picks_by_ch.setdefault(e["chanceId"], []).append(e)
    drives_by_ch: Dict[str, list] = {}
    for e in game.events.get("drives", []):
        drives_by_ch.setdefault(e["chanceId"], []).append(e)
    obs_by_ch: Dict[str, list] = {}
    for e in game.events.get("off_ball_screens", []):
        obs_by_ch.setdefault(e["chanceId"], []).append(e)
    co_by_ch: Dict[str, list] = {}
    for e in game.events.get("closeouts", []):
        co_by_ch.setdefault(e["chanceId"], []).append(e)
    oreb_next_ch = {
        r.get("nextChanceId")
        for r in game.events.get("rebounds", [])
        if (not r.get("defensive")) and r.get("nextChanceId")
    }

    # Signature Real Madrid Play 1 chance ID (gets curated key-moment pauses!)
    sig_chance_id = None
    for pk in game.events.get("picks", []):
        if pk.get("id") == "pick-184439-1-20":
            sig_chance_id = pk.get("chanceId")
            break

    # Sort chances strictly chronologically by startFrame
    sorted_chances = sorted(game.events.get("chances", []), key=lambda c: int(c["startFrame"]))

    specs: List[dict] = []
    play_num = 0
    for ch in sorted_chances:
        cid = ch["id"]
        has_shot = cid in shots_by_ch
        if not has_shot and not include_non_shots:
            continue
        off_tid = int(ch["offTeamId"])
        f_start_raw = int(ch["startFrame"])
        f_ch_end = int(ch["endFrame"])

        if has_shot:
            shots = sorted(shots_by_ch[cid], key=lambda x: int(x["startFrame"]))
            s_last = shots[-1]
            f_shot: Optional[int] = int(s_last["startFrame"])
            f_shot_end: Optional[int] = int(s_last.get("endFrame") or (f_shot + 25))
            if f_shot_end <= f_shot + 3:
                f_shot_end = f_shot + 12
            f_end = min(f_ch_end + 10, f_shot_end + 12)
            f_live_ref = f_shot
        else:
            s_last = None
            f_shot = None
            f_shot_end = None
            f_end = f_ch_end
            f_live_ref = f_ch_end

        if max_window_s is not None:
            f_start_raw = max(f_start_raw, f_live_ref - int(round(max_window_s * FPS)))

        # Start right as the ball enters the frontcourt so the FULL half-court play is shown cleanly
        if cid == sig_chance_id:
            f_start = max(int(ch["startFrame"]), 12400)
        else:
            fc_f = ch.get("frontcourtFrame")
            if fc_f is not None and int(fc_f) >= f_start_raw and int(fc_f) <= f_live_ref:
                f_start = int(fc_f)
                found_hc = True
            else:
                f_start = f_start_raw
                found_hc = False
                for fi in range(f_start_raw, max(f_start_raw + 1, f_live_ref - 2), 2):
                    fr_chk = game.get_oriented_frame(fi, off_tid)
                    if fr_chk is not None and np.isfinite(fr_chk["ball_xyz"][0]) and fr_chk["ball_xyz"][0] <= 0.0:
                        f_start = fi
                        found_hc = True
                        break
            # Skip pure backcourt turnovers/fouls that never entered the half-court
            if not has_shot and not found_hc:
                continue

        if f_live_ref - f_start < min_frames:
            f_start = max(int(ch["startFrame"]), f_live_ref - min_frames)
        if f_end - f_start < min_frames:
            continue

        fr_s = game.get_oriented_frame(f_live_ref, off_tid)
        if fr_s is None:
            fr_s = game.get_oriented_frame(f_start, off_tid)
        if fr_s is None:
            continue

        # Ensure at least 2 valid tracking frames in the live window
        v_step = max(1, min(5, max(1, (f_live_ref - f_start) // 3)))
        n_valid = sum(
            1
            for fi in range(f_start, f_live_ref + 1, v_step)
            if game.get_oriented_frame(fi, off_tid) is not None
        )
        if n_valid < 2:
            continue

        play_num += 1
        q = int(fr_s["period"])
        clk = _fmt_clock(float(fr_s["game_clock"]))
        team = game.home_team_name if off_tid == int(game.home_team_id) else game.away_team_name
        opp = game.away_team_name if off_tid == int(game.home_team_id) else game.home_team_name

        tags: List[str] = []
        act_bits: List[str] = []
        if cid in oreb_next_ch:
            act_bits.append("2nd Chance")

        if has_shot and s_last is not None:
            raw_sid = int(s_last["shooterId"])
            sh_id = ds.canon_id(raw_sid) if ds is not None else raw_sid
            sh_full = game.player_names.get(sh_id, game.player_names.get(raw_sid, str(sh_id)))
            sh_short = _badge_surname(sh_full)
            shot_type = "3PT" if s_last.get("three") else "2PT"
            made_flag: Optional[bool] = bool(s_last.get("outcome"))
            fouled_miss = bool(s_last.get("fouled")) and (not made_flag)
            outcome = "FGM" if made_flag else ("Foul (FTs)" if fouled_miss else "Miss")
            res_str = f"{shot_type} {outcome}"
            shot_result = f"{shot_type} {'MAKE' if made_flag else ('FOUL (FTs)' if fouled_miss else 'MISS')}"
            tags.extend([shot_type, "Make" if made_flag else "Miss"])
            if fouled_miss:
                tags.append("Foul")
            # Tag wide-open / breakaway rim looks using front-defender geometry at shot release
            m_sh = [i for i, pid in enumerate(fr_s["off_ids"]) if int(pid) == sh_id]
            sh_loc = fr_s["off_xy"][m_sh[0]] if m_sh else np.array(s_last.get("location", [0.0, 0.0]), dtype=float)
            sh_hd = float(np.hypot(sh_loc[0] - HOOP_XY[0], sh_loc[1] - HOOP_XY[1]))
            if sh_hd <= 6.5 and len(fr_s["def_xy"]):
                d_eff_sh, _, rim_occ_sh, _ = _front_contest_geometry(sh_loc[None, :], fr_s["def_xy"], fr_s["def_vxy"])
                if float(d_eff_sh[0]) >= 5.5 and float(rim_occ_sh[0]) < 0.65:
                    tags.append("Breakaway")
                    act_bits.append("Breakaway")
            actor_summary = f"{sh_full} {res_str}"
            tab_summary = f"{sh_short} {res_str}"
        else:
            made_flag = False
            ch_out = str(ch.get("outcome") or "")
            tags.append("Non-Shot")
            if cid in tovs_by_ch or ch_out == "TO":
                t0_ev = tovs_by_ch[cid][-1] if cid in tovs_by_ch else {}
                to_pid = t0_ev.get("turnedOverId")
                st_pid = t0_ev.get("stealerId")
                to_nm = _badge_surname(game.player_names.get(int(to_pid), "")) if to_pid is not None and int(to_pid) in game.player_names else ""
                st_nm = _badge_surname(game.player_names.get(int(st_pid), "")) if st_pid is not None and int(st_pid) in game.player_names else ""
                tags.append("Turnover")
                if st_nm:
                    shot_result = f"TURNOVER (Steal: {st_nm})"
                    actor_summary = f"{to_nm or team} Turnover (Steal by {st_nm})"
                    tab_summary = f"{to_nm or team} TOV (Stl {st_nm})"
                else:
                    shot_result = "TURNOVER"
                    actor_summary = f"{to_nm or team} Turnover"
                    tab_summary = f"{to_nm or team} TOV"
            elif cid in fouls_by_ch or ch_out == "FOU":
                fl_ev = fouls_by_ch[cid][-1] if cid in fouls_by_ch else {}
                fd_pid = fl_ev.get("fouledId")
                fd_nm = _badge_surname(game.player_names.get(int(fd_pid), "")) if fd_pid is not None and int(fd_pid) in game.player_names else ""
                is_sh_foul = bool(fl_ev.get("shooting") or fl_ev.get("isBonus"))
                tags.append("Foul")
                shot_result = "FOUL (FTs)" if is_sh_foul else "FOUL (Non-Shooting)"
                actor_summary = f"Foul Drawn by {fd_nm or team} ({'FTs' if is_sh_foul else 'Non-Shooting'})"
                tab_summary = f"{fd_nm or team} {'Foul (FTs)' if is_sh_foul else 'Foul'}"
            else:
                shot_result = ch_out.upper() if ch_out else "END OF PLAY"
                actor_summary = f"{team} {ch_out or 'Non-Shot Possession'}"
                tab_summary = f"{ch_out or 'No Shot'}"

        if cid in picks_by_ch:
            tags.append("PnR")
            act_bits.append("PnR")
        if cid in drives_by_ch:
            tags.append("Drive")
            act_bits.append("Drive")
        if cid in obs_by_ch:
            tags.append("Off-Ball")
            act_bits.append("Off-Ball Screen")
        if cid in co_by_ch:
            tags.append("Closeout")
            act_bits.append("Closeout")
        act_label = " + ".join(act_bits) if act_bits else "Half-Court Set"

        tab = f"#{play_num:03d} · Q{q} {clk} · {team} · {tab_summary}"
        if act_bits:
            tab += f" ({'/'.join(act_bits[:2])})"

        title = f"#{play_num:03d} | Q{q} {clk} | {team} vs. {opp}: {actor_summary}"
        subtitle = f"Actions: {act_label}  ·  Full play: {(f_end - f_start)/FPS:.1f}s  ·  Live EP Court & Team EP"

        pause_moments = None
        phase_notes = [
            (0.0, f"Q{q} {clk}: {team} possession ({act_label}), ending in {actor_summary}."),
        ]
        if cid == sig_chance_id:
            tab = f"#{play_num:03d} · Q{q} {clk} · {team} · Tavares 2PT FGM ★ (Signature 4-Step Play)"
            title = f"#{play_num:03d} | Q{q} {clk} | Real Madrid vs. Tenerife: Walter Tavares 2PT FGM"
            subtitle = "Okeke Off-Ball Screen, Tavares Secondary PnR, Abalde Closeout, Tavares Rim FGM + Finish"
            pause_moments = [
                {
                    "frame": 12404,
                    "badge": "1",
                    "heading": "Off-Ball Screen (0.2s)",
                    "caption": "Okeke screens for Llull (0.91) while Tavares holds up top (Team EP 0.91).",
                    "highlight_pid": _pid_by_surname(game, "Okeke"),
                },
                {
                    "frame": 12494,
                    "badge": "2",
                    "heading": "Secondary PnR Collapse (3.8s)",
                    "caption": "Campazzo turns Tavares's secondary screen (59% share), shifting help as Okeke lifts to 1.15 (Team EP 0.91).",
                    "highlight_pid": _pid_by_surname(game, "Campazzo"),
                },
                {
                    "frame": 12530,
                    "badge": "3",
                    "heading": "Kick-Out and Closeout (5.2s)",
                    "caption": "Skip pass puts Abalde at 1.17 (74% share, Team EP 1.12); closeout drops him to 0.95 as Tavares seals rim (1.16).",
                    "highlight_pid": _pid_by_surname(game, "Abalde"),
                },
                {
                    "frame": 12560,
                    "badge": "4",
                    "heading": "Dump-Off and Rim Finish (6.4s)",
                    "caption": "Abalde dumps inside; Tavares surges to peak rim threat (~1.83 EP, ~91% share, ~1.74 Team EP) for the make.",
                    "highlight_pid": _pid_by_surname(game, "Tavares"),
                },
            ]
            phase_notes = [
                (0.00, "1. Setup & Off-Ball Screen: Okeke screens for Llull; Abalde spaces right corner, Campazzo & Tavares top."),
                (1.60, "2. Swing & Ball Screen: Llull swings to Campazzo; Tavares sets middle PnR (over+show, secondary pick)."),
                (3.40, "3. PnR Paint Collapse: Campazzo turns corner drawing 2; Tavares dives down lane; Okeke & Abalde pin corners."),
                (4.25, "4. Kick-Out & Closeout: Campazzo whips to Abalde; defender closes out erasing corner 3 as Tavares seals rim."),
                (5.75, "5. Extra Pass & Finish: Abalde declines contested 3, dumps to Tavares at the rim (1.84 peak EP, FGM)."),
            ]

        specs.append({
            "game": game,
            "chance_id": cid,
            "start_frame": f_start,
            "end_frame": f_end,
            "shot_frame": f_shot,
            "shot_end_frame": f_shot_end,
            "shot_result": shot_result,
            "shot_made": made_flag,
            "off_team_id": off_tid,
            "tab": tab,
            "title": title,
            "subtitle": subtitle,
            "quarter": q,
            "team": team,
            "tags": tags,
            "phase_notes": phase_notes,
            "pause_moments": pause_moments,
            "is_sig": cid == sig_chance_id,
            "n_actions": len(act_bits),
            "made": made_flag,
            **({"step_frames": 2} if cid == sig_chance_id else {}),
        })
    return specs


def select_curated_all_quarters(all_specs: List[dict], per_quarter: int = 4) -> List[dict]:
    """Pick a balanced, high-action curated subset spanning Q1-Q4 (both teams, rich multi-action possessions)."""
    selected: List[dict] = []
    used_cids = set()
    for q in sorted({s["quarter"] for s in all_specs}):
        q_pool = [s for s in all_specs if s["quarter"] == q]
        # Always include signature Play 1 first in Q1
        sigs = [s for s in q_pool if s["is_sig"]]
        chosen_q: List[dict] = []
        for s in sigs:
            chosen_q.append(s)
            used_cids.add(s["chance_id"])
        # Rank remaining plays by action richness (PnR + Drive + Off-Ball + Closeout) & made shots, balancing teams
        teams = sorted({s["team"] for s in q_pool})
        rem = [s for s in q_pool if s["chance_id"] not in used_cids]
        rem.sort(key=lambda s: (s["n_actions"], int(s["made"]), "Closeout" in s["tags"], "PnR" in s["tags"]), reverse=True)
        # Ensure at least 2 per team per quarter when available
        for tm in teams:
            tm_cands = [s for s in rem if s["team"] == tm and s["chance_id"] not in used_cids]
            need = max(0, (per_quarter // 2) - sum(1 for c in chosen_q if c["team"] == tm))
            for cand in tm_cands[:need]:
                if len(chosen_q) < per_quarter:
                    chosen_q.append(cand)
                    used_cids.add(cand["chance_id"])
        for cand in rem:
            if len(chosen_q) >= per_quarter:
                break
            if cand["chance_id"] not in used_cids:
                chosen_q.append(cand)
                used_cids.add(cand["chance_id"])
        # Preserve chronological game order within each quarter (except keep signature play first in Q1)
        chosen_q.sort(key=lambda s: (0 if s["is_sig"] else 1, s["start_frame"]))
        selected.extend(chosen_q)
    return selected


def select_league_showcase_pack(
    games: Dict[int, GameBundle],
    per_game: int = 6,
    ds: Optional[SkillCornerDataset] = None,
) -> List[dict]:
    """Select a diverse showcase spanning all 10 Liga ACB games (PnR, Drives, Closeouts, Off-Ball, Breakaways, Turnovers)."""
    # Prioritize Real Madrid vs Tenerife first, then Barça, Malaga/Valencia, Murcia/Joventut, Gran Canaria/Baskonia, etc.
    ordered_gids = [184439, 188630, 179612, 114169, 114086, 178442, 114099, 114234, 114243, 191313]
    ordered_gids = [gid for gid in ordered_gids if gid in games] + [gid for gid in games if gid not in ordered_gids]

    pack: List[dict] = []
    for gid in ordered_gids:
        g = games[gid]
        all_s = build_game_possession_specs(g, max_window_s=None, include_non_shots=True, ds=ds)
        if not all_s:
            continue
        # Tag short matchup prefix into tab label so dropdown stays crystal clear across all 10 games
        h_short = g.home_team_name.replace("Dreamland ", "").replace("BC ", "").replace("CB ", "").replace("Casademont ", "").replace("BAXI ", "").replace("Basquet ", "").replace("Leche Rio ", "")
        a_short = g.away_team_name.replace("Bitci ", "").replace("Lenovo ", "").replace("San Pablo ", "").replace("Club ", "").replace("Dreamland ", "").replace("Leche Rio ", "").replace("Casademont ", "").replace("Coviran ", "")

        chosen: List[dict] = []
        used = set()

        def _pick_first(pred):
            if len(chosen) >= per_game:
                return False
            for s in all_s:
                if s["chance_id"] not in used and pred(s):
                    chosen.append(s)
                    used.add(s["chance_id"])
                    return True
            return False

        # 1. Signature play if present (e.g. Real Madrid Play 1) or richest PnR make
        if not _pick_first(lambda s: s["is_sig"]):
            _pick_first(lambda s: "PnR" in s["tags"] and s["made"] and s["n_actions"] >= 2)
        # 2. Closeout possession (prioritize Campazzo's closeout on Patty Mills in game 184439!)
        if gid == 184439:
            co_pm_cid = next((c.get("chanceId") for c in g.events.get("closeouts", []) if c.get("id") == "closeout-184439-4-3"), None)
            if co_pm_cid:
                _pick_first(lambda s: s["chance_id"] == co_pm_cid)
        if len(chosen) < min(2, per_game):
            _pick_first(lambda s: "Closeout" in s["tags"] and "3PT" in s["tags"])
        # 3. Drive possession (away team if home already picked, for team balance)
        _pick_first(lambda s: "Drive" in s["tags"] and s["team"] == g.away_team_name and s["made"]) or _pick_first(lambda s: "Drive" in s["tags"])
        # 4. Off-Ball Screen -> 3PT look
        _pick_first(lambda s: "Off-Ball" in s["tags"] and "3PT" in s["tags"]) or _pick_first(lambda s: "Off-Ball" in s["tags"])
        # 5. Breakaway / wide-open rim finish or late-game multi-action possession
        _pick_first(lambda s: "Breakaway" in s["tags"]) or _pick_first(lambda s: s["quarter"] >= 3 and s["n_actions"] >= 2 and s["made"]) or _pick_first(lambda s: s["quarter"] >= 3)
        # 6. Defensive stop: turnover or contested miss (shows defense shutting BLEP down!)
        _pick_first(lambda s: "Turnover" in s["tags"]) or _pick_first(lambda s: not s["made"] and ("Closeout" in s["tags"] or "PnR" in s["tags"])) or _pick_first(lambda s: not s["made"])

        # Fill to per_game if any bucket missed
        for s in sorted(all_s, key=lambda x: (x["n_actions"], int(x["made"])), reverse=True):
            if len(chosen) >= per_game:
                break
            if s["chance_id"] not in used:
                chosen.append(s)
                used.add(s["chance_id"])

        # Keep plays strictly in chronological order within each game!
        chosen.sort(key=lambda s: int(s["start_frame"]))
        for s in chosen:
            sc = dict(s)
            if not sc["is_sig"]:
                # Compact readable dropdown entry with matchup + quarter + team + result
                old_parts = sc["tab"].split(" · ", 1)
                rest = old_parts[1] if len(old_parts) > 1 else sc["tab"]
                sc["tab"] = f"{h_short} vs {a_short} · {rest}"
            pack.append(sc)
    return pack


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Full-Game or All-10-Games Interactive Expected Points (EP) Film Room HTML")
    ap.add_argument("--game", type=int, default=184439, help="Liga ACB SkillCorner game ID (default: 184439)")
    ap.add_argument("--step-frames", type=int, default=5, help="Frame stride for full-game export (default: 5 = 5 fps)")
    ap.add_argument("--grid-step", type=float, default=2.0, help="Court grid resolution in ft (default: 2.0)")
    ap.add_argument("--curated-t3", action="store_true", help="Also export lightweight 16-play Q1-Q4 T3 preview HTML")
    ap.add_argument("--league-pack", action="store_true", help="Export 60-play All-10-Games Liga ACB Film Room (T3 + standalone)")
    ap.add_argument("--per-game", type=int, default=6, help="Plays per game for --league-pack (default: 6 -> 60 plays)")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = SkillCornerDataset()
    games = ds.load_all_games(GAME_IDS)
    priors = build_leave_out_priors(ds, games.values(), subtract_held_out=True)
    co = fit_closeout_physics(games.values(), ds)
    model = fit_open_spaces_model(games.values(), ds, priors, co)
    print(f"Fitted full 10-game BLEP model in {time.time()-t0:.1f}s (pass LOGO AUC={co.diagnostics['pass_completion_logo_auc']:.4f})", flush=True)

    if args.league_pack:
        tl0 = time.time()
        league_specs = select_league_showcase_pack(games, per_game=args.per_game, ds=ds)
        print(f"Selected {len(league_specs)} diverse plays across all {len(games)} Liga ACB games", flush=True)
        lp_t3 = out_dir / "blep_league_film_room_rendered.html"
        export_multi_play_interactive_html(
            model,
            play_specs=league_specs,
            out_html=lp_t3,
            step_frames=4,
            grid_step=2.0,
            page_title="Expected Points (EP) All-10-Games Liga ACB Film Room (60 Plays)",
            t3_theme=True,
        )
        # Reuse the identical encoded payload for standalone Chrome viewing (avoids double encoding)
        lp_web = out_dir / "league_60play_blep_film_room.html"
        t3_css = """  html, body {
    margin: 0; padding: 0; color: var(--foreground);
    font-family: var(--font-sans, "Avenir Next", "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
  }"""
        web_css = """  :root {
    --bg: #f8fafc; --card: #ffffff; --secondary: #f1f5f9; --foreground: #0f172a;
    --muted-foreground: #64748b; --border: #e2e8f0; --primary: #2563eb; --primary-foreground: #ffffff;
  }
  body {
    margin: 0; padding: 14px 16px; background: var(--bg); color: var(--foreground);
    font-family: var(--font-sans, "Avenir Next", "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
  }"""
        lp_web.write_text(lp_t3.read_text().replace(t3_css, web_css, 1))
        print(
            f"Saved {len(league_specs)}-play League Film Room: T3={lp_t3.stat().st_size/1e6:.2f} MB, "
            f"Chrome={lp_web.stat().st_size/1e6:.2f} MB ({time.time()-tl0:.1f}s)",
            flush=True,
        )

    g = games[args.game]
    all_specs = build_game_possession_specs(g, max_window_s=None, include_non_shots=True, ds=ds)
    print(f"Found {len(all_specs)} full chronological possessions (shots + turnovers + fouls) in {g.home_team_name} vs. {g.away_team_name} (game {args.game})", flush=True)

    t1 = time.time()
    full_t3 = out_dir / f"blep_full_game_{args.game}_rendered.html"
    export_multi_play_interactive_html(
        model,
        play_specs=all_specs,
        out_html=full_t3,
        step_frames=args.step_frames,
        grid_step=args.grid_step,
        page_title=f"Expected Points (EP) Full-Game Film Room (Chronological): {g.home_team_name} vs. {g.away_team_name}",
        t3_theme=True,
    )
    full_out = out_dir / f"full_game_{args.game}_blep.html"
    t3_css = """  html, body {
    margin: 0; padding: 0; color: var(--foreground);
    font-family: var(--font-sans, "Avenir Next", "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
  }"""
    web_css = """  :root {
    --bg: #f8fafc; --card: #ffffff; --secondary: #f1f5f9; --foreground: #0f172a;
    --muted-foreground: #64748b; --border: #e2e8f0; --primary: #2563eb; --primary-foreground: #ffffff;
  }
  body {
    margin: 0; padding: 14px 16px; background: var(--bg); color: var(--foreground);
    font-family: var(--font-sans, "Avenir Next", "Helvetica Neue", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif);
  }"""
    full_out.write_text(full_t3.read_text().replace(t3_css, web_css, 1))
    sz_mb = full_out.stat().st_size / (1024 * 1024)
    print(f"Saved CHRONOLOGICAL FULL-GAME Film Room: {full_out} & {full_t3.name} ({len(all_specs)} plays, {sz_mb:.2f} MB, {time.time()-t1:.1f}s)", flush=True)

    if args.curated_t3:
        t2 = time.time()
        cur_specs = select_curated_all_quarters(all_specs, per_quarter=4)
        cur_out = out_dir / "blep_film_room_rendered.html"
        export_multi_play_interactive_html(
            model,
            play_specs=cur_specs,
            out_html=cur_out,
            step_frames=3,
            grid_step=1.6,
            page_title=f"Expected Points (EP) Film Room (Q1-Q4 Highlights): {g.home_team_name} vs. {g.away_team_name}",
            t3_theme=True,
        )
        csz_mb = cur_out.stat().st_size / (1024 * 1024)
        print(f"Saved CURATED 16-play Q1-Q4 T3 Film Room: {cur_out} ({len(cur_specs)} plays, {csz_mb:.2f} MB, {time.time()-t2:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
