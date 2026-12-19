# Expected Points (EP) for Basketball

To answer *"what makes one shot better than another?"*, I built an open-source **Expected Points (EP)** pipeline from 10 Liga ACB 2025-26 games (829,704 5v5 frames, 25 fps, 3D ball) and 293 season games. Inspired by nflverse EP and soccer xG, it measures expected points at every floor spot every frame. Using Voronoi floor ownership and next-shot probability, I connect individual and team value: **Team EP = Σ (Individual EP × Next-Shot Probability)**. **Individual EP** (and frame-to-frame **ΔEP**) evaluates on-ball and off-ball offense; **Team EP** evaluates offensive playcalling, defensive coverages, and team strength. Live EP also supports frame-by-frame coaching film review.

> **Video (≤3 min):** [Watch 3-Min Video](https://youtu.be/wgYBxCquYOo) | [EP Dashboard](https://zach-bradlow.github.io/expected-points-for-basketball/) | [Interactive Leaderboards](https://zach-bradlow.github.io/expected-points-for-basketball/#leaderboards)

## How Expected Points (EP) Works

Soccer maps space via spatial influence (**Wide Open Spaces**, Fernández & Bornn, 2018) and arrival (**Pitch Control**, Spearman et al., 2017; Spearman, 2018). In basketball, **EPV** (Cervone et al., 2016) values possessions as a scalar, while court-wide models (Kono & Fujii, 2024; Blommesteyn, 2026) use uniform/role kinematics and player-agnostic value. I add four extensions:

1. **Eight-zone shooting baselines:** Extending spatial Empirical Bayes (Sandholtz, Mortensen & Bornn, 2020), I estimate SkillCorner eight-zone make rates from the 283 *other* games, anchoring each player to their profile (FT%, 3PT/rim rates, catch-and-shoot share), borrowing across 3PT zones, and preserving the FIBA 3PT cliff (Shortridge et al., 2014).
2. **Closeouts & pass completion:** Building on 3D tracking (Daly-Grafstein & Bornn, 2020) and spatial defense (Franks et al., 2015), 3D ball height diagnoses lob hang time while shrunk player speed and change-of-direction profiles model closeouts and pass completion.
3. **Shot-make model & court-wide EP:** From each player's 283-game prior offset, L2 logistic regression adjusts make probability for local Voronoi space, front-defender distance (with 3PT interaction), closing speed, uncontested-rim spacing, and deep-3 decay (>25 ft), yielding **player-specific EP at every (x, y) spot**.
4. **5-player Team EP attribution:** Multinomial logistic regression predicts **next-shot probability** from live EP, half-court Voronoi ownership, possession, and pass completion, decomposing **Team EP** across all five players.

*Limitations:* One-season priors (283 games), 10-game speed/change-of-direction profiles (1-2 games/player), shooting-opportunity Team EP (no turnover/FT/OREB branch), no orientation or man-vs.-zone labels.

## Visualizing Expected Points

I map EP to the half-court for timestamp-syncable film review (no open video). Dotted Voronoi lines (Voronoi, 1908; Taki et al., 1996) divide offensive ownership; each (x, y) spot projects flight/release closeouts, weighted by arrival and pass completion, fading where offense cannot arrive. Dot sizes show next-shot probability, arrows defender velocity, dashed lines pass completion.

![Figure 1: Live Half-Court Expected Points Replay (Real Madrid Q1 vs. Tenerife)](outputs/fig1_live_court_ep.gif)

Stacking **Individual EP × Next-Shot Probability** tracks **Team EP** with a live 5-player scorecard. This Real Madrid vs. Tenerife play spans Okeke's screen, Campazzo turning Tavares's screen, Abalde's closeout, and Tavares's catch peak before his 7.2s dunk.

![Figure 2: Team Expected Points and 5-Player Attribution Over the Play](outputs/fig2_team_ep_timeline.gif)

## Validation & Results

**Calibration & Validation:** In 10-fold leave-one-game-out CV (1,315 shots), EP calibrates closely to scoring (1,366.8 expected vs. 1,367.0 actual pts; 10-decile ECE 0.024). Player priors, Voronoi space, and defender geometry each cut log-loss and Brier over baselines; SkillCorner's release-only `shotQuality` separates actual shots better (0.613 vs. 0.636 log-loss; 0.71 vs. 0.66 AUC), while EP calibrates tighter (0.024 vs. 0.050 ECE) across all five players every frame. Nested next-shot probability (1.105 NLL), pass completion (0.792 vs. 0.656 AUC), and fold-local closeouts (1.556 vs. 1.562 ft RMSE) beat baselines too ([`submission.ipynb`](submission.ipynb)).

Pairing EP with SkillCorner events yields 10-game metrics from start to peak (`outputs/`):

**Individual Offense** (10-game sample, 1-2 games/player; [Interactive Leaderboards](https://zach-bradlow.github.io/expected-points-for-basketball/#leaderboards)):
- **Shot Selection** (EP<sub>release</sub>): Mean release shot quality (≥10 FGA).
- **Shot-Making** (Pts−EP<sub>release</sub>): Points above expected/shot (≥10 FGA).
- **Self Shot Creation** (EP<sub>peak</sub>−EP<sub>catch</sub>): On-ball EP gained (≥0.4s, ≥15).
- **Drive Creation** (ΔTeam EP<sub>drive</sub>): Team EP gained driving (≥10).
- **PnR Ball Handling** (ΔTeam EP<sub>pnr</sub>): Team EP gained off ball screens (≥15).
- **On-Ball Screens** (ΔTeam EP<sub>pnr</sub>): Team EP created setting ball screens (≥15).
- **On-Ball Rolls** (ΔEP<sub>roll</sub>): Screener EP gained rolling/popping (≥15).
- **Passing Value** (EP<sub>rec</sub>−EP<sub>pass</sub>): Catch receiver EP minus release passer EP (≥20).
- **Passing Vision** (EP<sub>rec</sub>−max EP<sub>j</sub>): Target EP minus best open teammate (≥20).
- **Off-Ball Positioning** (EP<sub>off-ball</sub>): Mean off-ball shooting threat (≥1.5 min).
- **Off-Ball Cuts** (ΔEP<sub>cut</sub>): Cutter EP gained off screens (≥10).
- **Off-Ball Screens** (ΔTeam EP<sub>obs</sub>): Team EP gained setting off-ball screens (≥10).

**Team Schemes & Trends (1,906 Plays, 17 Teams):**
- **Team Offense** (Team EP<sub>end</sub>): Mean play-end Team EP created (Baskonia 0.990 to Granada 0.876).
  - **By Play Type** (overlapping tags; Direct PnR is outcome-defined): Direct PnR (0.962), Drives (0.956), Post-Ups (0.953), Off-Ball Screens (0.946), Handoffs (0.935), Isolations (0.924).
- **Team Defense** (Team EP<sub>def</sub>): Mean play-end Team EP allowed (Baskonia 0.849 to Zaragoza 0.987).
  - **By Defensive Coverage** (ΔTeam EP, 10-game associations): PnR switching (+0.258) vs. under+soft (+0.270), under+show (+0.287), over+soft (+0.319), over+show (+0.320); off-ball switching coincides with lower cutter touch rate (41.1% vs. 61.2% trail/whip) and cutter ΔEP (+0.261 vs. +0.283), though higher Team ΔEP (+0.291 vs. +0.261).
- **Net Team Rating** (Team EP<sub>off</sub>−Team EP<sub>def</sub>): Offensive minus defensive Team EP/play (Baskonia +0.141 to Zaragoza -0.091).

**Takeaways & Future Work:** Shot quality depends on shooter identity, closeout speed during flight, and five-player spacing. Combining 283-game priors, 3D timing, closeouts, and 5-player attribution gives coaches an open framework for film review and scouting. Future work adds turnover/FT/OREB branches, shot-clock selection, shooter gravity, and man/zone matchup defense.

## Reproducibility & Reuse

Modular MIT package (`open_spaces`; [`LICENSE.md`](LICENSE.md)) for SkillCorner tracking/event feeds (`ffmpeg` optional):

```bash
pip install -e ".[dev]" && pytest -q && python scripts/run_pipeline.py && python scripts/build_visuals.py
```

Exports CSVs (`outputs/play_level_ep_10g.csv`), leaderboards, and validation ([`submission.ipynb`](submission.ipynb)); optional `build_play_bundles.py`, `build_leaderboards.py`, and `build_notebook.py` rebuild derived/downsampled GitHub Pages replays and notebook. Data: SkillCorner Liga ACB 2025-26 open data (© 2026 [SkillCorner](https://skillcorner.com), MIT).
