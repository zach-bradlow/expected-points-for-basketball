"""Render a full animated half-court Expected Points (EP) replay for any Liga ACB chance_id locally.

Usage:
    python scripts/render_play.py --chance-id chance-184439-1-20
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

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
from open_spaces.viz import export_multi_play_interactive_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Render an interactive local EP court replay for any chance_id.")
    parser.add_argument("--chance-id", required=True, help="SkillCorner chanceId (e.g. chance-184439-1-20)")
    parser.add_argument("--out", default=None, help="Output HTML path (default: outputs/interactive_<chance_id>.html)")
    args = parser.parse_args()

    parts = args.chance_id.split("-")
    if len(parts) < 2 or not parts[1].isdigit():
        raise ValueError(f"Could not parse game_id from chance_id={args.chance_id!r}")
    target_gid = int(parts[1])
    if target_gid not in GAME_IDS:
        raise ValueError(f"game_id {target_gid} not in available ACB GAME_IDS={GAME_IDS}")

    ds = SkillCornerDataset()
    games = ds.load_all_games(GAME_IDS)
    priors = build_leave_out_priors(ds, games.values(), subtract_held_out=True)
    co = fit_closeout_physics(games.values(), ds)
    model = fit_open_spaces_model(games.values(), ds, priors, co)

    g = games[target_gid]
    ch = next((c for c in g.events.get("chances", []) if str(c["id"]) == args.chance_id), None)
    if ch is None:
        raise KeyError(f"chance_id {args.chance_id} not found in game {target_gid}")

    fc = ch.get("frontcourtFrame")
    f_start = int(fc) if (fc is not None and int(fc) >= int(ch["startFrame"])) else int(ch["startFrame"])
    ch_shots = sorted([s for s in g.events.get("shots", []) if str(s.get("chanceId")) == args.chance_id], key=lambda s: int(s["startFrame"]))
    sh0 = ch_shots[0] if ch_shots else None
    sh_f = int(sh0["startFrame"]) if sh0 else None
    sh_ef = int(sh0.get("endFrame") or (sh_f + 16)) if sh0 else None
    f_end = max(int(ch["endFrame"]), (sh_ef + 10) if sh_ef else int(ch["endFrame"]))
    sh_res = (("3PT " if sh0.get("three") else "2PT ") + ("MAKE" if sh0.get("outcome") else "MISS")) if sh0 else str(ch.get("outcome") or "")

    out_path = Path(args.out) if args.out else (ROOT / "outputs" / f"interactive_{args.chance_id}.html")
    export_multi_play_interactive_html(
        model,
        play_specs=[{
            "game": g,
            "start_frame": f_start,
            "end_frame": f_end,
            "shot_frame": sh_f,
            "shot_end_frame": sh_ef,
            "shot_result": sh_res,
            "shot_made": bool(sh0.get("outcome")) if sh0 else None,
            "off_team_id": int(ch["offTeamId"]),
            "tab": f"{args.chance_id}",
            "title": f"Expected Points (EP) Local Replay: {g.home_team_name} vs. {g.away_team_name} ({args.chance_id})",
            "subtitle": f"Q{ch.get('period', 1)} | Outcome: {sh_res} ({int(round(float(ch.get('ptsScored') or 0)))} pts)",
        }],
        out_html=out_path,
        step_frames=2,
        grid_step=1.25,
    )
    print(f"Saved local interactive replay: {out_path}")


if __name__ == "__main__":
    main()
