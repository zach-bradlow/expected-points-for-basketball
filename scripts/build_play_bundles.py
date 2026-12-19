"""Build lazy-loaded per-game interactive Figure 1 + Figure 2 play replay bundles for EP Dashboard.

Generates `outputs/plays/game_<gameId>.js` (one file per ACB game, ~4-6 MB each) containing
compact Hermite-ready 2D EP surfaces, Voronoi ownership grids, 10-player trajectories, 3D ball
flight, and 5-player Team EP timelines for every frontcourt play in all 10 games.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_full_game_replay import build_game_possession_specs
from open_spaces import (
    GAME_IDS,
    SkillCornerDataset,
    build_leave_out_priors,
    fit_closeout_physics,
    fit_open_spaces_model,
)
from open_spaces.viz import _encode_play_payload


def _fit_shared_model():
    ds = SkillCornerDataset()
    games = [ds.load_game(gid) for gid in GAME_IDS]
    priors = build_leave_out_priors(ds, games, subtract_held_out=True)
    co = fit_closeout_physics(games, ds)
    model = fit_open_spaces_model(games, ds, priors, co)
    return ds, model


_WORKER_DS = None
_WORKER_MODEL = None


def _init_worker(model_obj) -> None:
    global _WORKER_DS, _WORKER_MODEL
    _WORKER_DS = SkillCornerDataset()
    _WORKER_MODEL = model_obj


def _build_one_game(gid: int, out_dir_str: str) -> Tuple[int, int, float, float]:
    t0 = time.time()
    g = _WORKER_DS.load_game(gid)
    specs = build_game_possession_specs(
        g, max_window_s=None, min_frames=2, include_non_shots=True, ds=_WORKER_DS
    )
    plays_by_cid: Dict[str, dict] = {}
    for spec in specs:
        cid = str(spec["chance_id"])
        is_sig = bool(spec.get("is_sig"))
        payload = _encode_play_payload(
            model=_WORKER_MODEL,
            game=g,
            start_frame=int(spec["start_frame"]),
            end_frame=int(spec["end_frame"]),
            off_team_id=int(spec["off_team_id"]),
            tab_label=str(spec.get("tab", "")),
            title=str(spec["title"]),
            subtitle=str(spec.get("subtitle", "")),
            step_frames=3 if is_sig else 8,
            grid_step=1.5 if is_sig else 2.0,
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
        # Drop unused verbose arrays for non-signature plays to keep bundles compact
        if not is_sig:
            payload["phase_notes"] = []
            payload["pauses"] = []
        plays_by_cid[cid] = payload

    out_path = Path(out_dir_str) / f"game_{gid}.js"
    js_str = (
        f"window.EP_PLAY_CACHE=window.EP_PLAY_CACHE||{{}};"
        f"window.EP_PLAY_CACHE[{int(gid)}]="
        + json.dumps(plays_by_cid, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    out_path.write_text(js_str, encoding="utf-8")
    return gid, len(plays_by_cid), len(js_str) / 1e6, time.time() - t0


def main() -> None:
    t_all = time.time()
    out_dir = ROOT / "outputs" / "plays"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Fitting shared Voronoi EP model across all 10 games...")
    _, model = _fit_shared_model()
    print(f"Model ready in {time.time() - t_all:.1f}s. Building 10 per-game interactive Figure 1+2 bundles...")

    total_plays = 0
    total_mb = 0.0
    with ProcessPoolExecutor(max_workers=5, initializer=_init_worker, initargs=(model,)) as ex:
        futs = {ex.submit(_build_one_game, gid, str(out_dir)): gid for gid in GAME_IDS}
        for fut in as_completed(futs):
            gid, n_plays, mb, secs = fut.result()
            total_plays += n_plays
            total_mb += mb
            print(f"  Game {gid}: {n_plays:3d} plays -> game_{gid}.js ({mb:.2f} MB) in {secs:.1f}s", flush=True)

    print(f"Done! Built {total_plays} interactive plays across 10 games ({total_mb:.1f} MB total) in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
