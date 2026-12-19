"""Programmatically build and execute `submission.ipynb` in a clean environment."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Expected Points (EP) for Basketball\n"
        "**Live Player-Specific Shot Quality, Closeout Physics, and Multi-Role Scouting on SkillCorner Liga ACB 2025-26 Data**\n\n"
        "This notebook runs the `expected-points-for-basketball` package (`src/open_spaces/`), built exclusively on SkillCorner's public Liga ACB dataset "
        "(10 tracking games at 25 fps with 3D ball coordinates and 293 season aggregate games). "
        "All modeling, spatial geometry, validation, and plotting code lives under `src/open_spaces/`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "import sys, warnings\n"
        "from pathlib import Path\n"
        "warnings.filterwarnings('ignore')\n"
        "sys.path.insert(0, str(Path('src').resolve()))\n\n"
        "import pandas as pd\n"
        "from IPython.display import Image, display\n"
        "from open_spaces import (\n"
        "    GAME_IDS, SkillCornerDataset, build_leave_out_priors,\n"
        "    fit_closeout_physics, fit_open_spaces_model,\n"
        "    evaluate_pred_error_sensitivity, evaluate_all_games, compare_prior_models,\n"
        ")\n"
        "from open_spaces.viz import plot_calibration_reliability_figure\n\n"
        "ds = SkillCornerDataset()\n"
        "games = ds.load_all_games(GAME_IDS)\n"
        "print(f'Loaded {len(games)} ACB games ({sum(len(g.frame_idx) for g in games.values()):,} live 5v5 frames at 25 fps).')"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 1. 283-Game Leave-Out Shooting Baselines Across All Eight Court Zones\n"
        "Open space in basketball depends on *who* occupies it. I strictly subtract all 10 tracking games from SkillCorner's 293-game shot aggregates, "
        "estimate each player's baseline shooting rates across **all 8 SkillCorner court zones** "
        "(`rim`, `paint_non_ra`, `mid_range`, `corner_3_left`, `corner_3_right`, `wing_3_left`, `wing_3_right`, `top_3`), "
        "and blend smoothly within 2PT and 3PT regions while preserving the sharp FIBA three-point cliff."
    ))

    cells.append(nbf.v4.new_code_cell(
        "priors = build_leave_out_priors(ds, games.values(), subtract_held_out=True)\n"
        "active_ids = set().union(*[g.player_names.keys() for g in games.values()])\n"
        "pt = priors.table.loc[priors.table.index.isin(active_ids)]\n"
        "cols = ['player_name', 'team_name', 'eb_ft_pct', 'three_attempts', 'eb_corner_3_left', 'eb_corner_3_right', 'eb_wing_3_left', 'eb_wing_3_right', 'eb_top_3', 'eb_rim']\n"
        "print('Top 5 Three-Point Threats (283-game leave-out 8-zone prior):')\n"
        "display(pt.sort_values('eb_above_break_3', ascending=False)[cols].head(5).round(3))\n"
        "print('Bottom 5 Three-Point Threats (Non-Shooting Bigs):')\n"
        "display(pt.sort_values('eb_above_break_3', ascending=True)[cols].head(5).round(3))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Out-of-Fold Calibration, 3D Flight Physics & Component Validation\n"
        "Every component is evaluated under **10-fold leave-one-game-out cross-validation** (holding out each entire game):\n"
        "- **Shot-make calibration & ablation:** Comparing league average, player priors only, defender geometry only, full EP (priors + defense), and SkillCorner's release-only `shotQuality` reference, including logistic calibration slope, intercept, and 10-decile reliability curve.\n"
        "- **Individualized closeouts & pass completion:** Fold-local leave-one-game-out arrival RMSE comparing individualized reaction/closing-speed profiles against uniform speed and static baselines, 3D ball-height lob timing diagnostics, and release-frame pass completion AUC against a distance-only baseline.\n"
        "- **Strictly nested next-shot probability:** Multinomial logistic regression predicting which of the five offensive players shoots next using fold-fitted upstream closeout and shot-make models."
    ))

    cells.append(nbf.v4.new_code_cell(
        "co = fit_closeout_physics(games.values(), ds)\n"
        "model = fit_open_spaces_model(games.values(), ds, priors, co)\n"
        "pe = evaluate_pred_error_sensitivity(games.values(), model, n_shots_sample=300, n_mc_draws=30)\n"
        "cal_path = plot_calibration_reliability_figure(model, Path('outputs') / 'fig_calibration_reliability.png')\n\n"
        "cd = co.diagnostics\n"
        "print(f\"Closeout physics (n={cd['n_closeout_checkpoints']} checkpoints, {cd['n_players_profiled']} players):\")\n"
        "print(f\"  Leave-one-game-out RMSE: static {cd['closeout_static_rmse_ft']:.2f} ft -> uniform {cd['closeout_logo_rmse_uniform_ft']:.4f} ft -> individualized {cd['closeout_logo_rmse_indiv_ft']:.4f} ft (bootstrap win={cd['prob_indiv_beats_uniform_logo_pct']:.1f}%)\")\n"
        "print(f\"  3D ball height: high-arc lobs (z>8 ft) add {cd['lob_extra_flight_s']:+.3f}s hang time (r={cd['ball_z_flight_resid_corr']:+.3f})\")\n"
        "print(f\"  Pass completion LOGO-CV AUC (n={cd['n_passes_completion']}): {cd['pass_completion_logo_auc']:.3f} full vs. {cd['pass_completion_logo_auc_dist_only']:.3f} distance-only\")\n\n"
        "cv = model.cv_metrics\n"
        "cv_df = pd.DataFrame([\n"
        "    {'Model': 'League Average (Constant)', 'LOGO LogLoss': cv['logo_logloss_league_avg'], 'LOGO Brier': cv['logo_brier_league_avg'], 'LOGO AUC': None, '10-Bin ECE': None},\n"
        "    {'Model': 'Player Priors Only (No Defense)', 'LOGO LogLoss': cv['logo_logloss_priors_only'], 'LOGO Brier': cv['logo_brier_priors_only'], 'LOGO AUC': cv['logo_auc_priors_only'], '10-Bin ECE': cv['calibration_ece_priors_only']},\n"
        "    {'Model': 'Defense Geometry Only (No Priors)', 'LOGO LogLoss': cv['logo_logloss_agnostic'], 'LOGO Brier': cv['logo_brier_agnostic'], 'LOGO AUC': cv['logo_auc_agnostic'], '10-Bin ECE': cv['calibration_ece_agnostic']},\n"
        "    {'Model': 'Full EP (Priors + Defense)', 'LOGO LogLoss': cv['logo_logloss_full'], 'LOGO Brier': cv['logo_brier_full'], 'LOGO AUC': cv['logo_auc_full'], '10-Bin ECE': cv['calibration_ece_full']},\n"
        "    {'Model': 'SkillCorner shotQuality (Release-Only Ref.)', 'LOGO LogLoss': cv['skc_sq_logloss'], 'LOGO Brier': cv['skc_sq_brier'], 'LOGO AUC': cv['skc_sq_auc'], '10-Bin ECE': cv['skc_sq_ece']},\n"
        "])\n"
        "display(cv_df.round(4))\n"
        "print(f\"Calibration (n={cv['n_shots']} held-out shots): slope={cv['calibration_slope_full']:.3f}, intercept={cv['calibration_intercept_full']:+.3f}, ECE={cv['calibration_ece_full']:.4f} | pred={cv['oof_total_xpts_full']:.1f} vs. actual={cv['actual_total_pts']:.1f} pts (2PT {cv['oof_2pt_pps_full']:.3f} vs. {cv['actual_2pt_pps']:.3f}; 3PT {cv['oof_3pt_pps_full']:.3f} vs. {cv['actual_3pt_pps']:.3f})\")\n"
        "print(f\"Next-shot probability LOGO-CV NLL (n={cv['target_choice_n_shots']}): {cv['target_choice_nll_learned']:.3f} vs. {cv['target_choice_nll_bh_only']:.3f} ball-handler vs. {cv['target_choice_nll_uniform']:.3f} uniform\")\n"
        "print(f\"Tracking uncertainty (predError): +/-{pe['detected_mean_std']:.3f} EP on-screen vs. +/-{pe['extrapolated_mean_std']:.3f} off-screen\")\n"
        "display(Image(filename=str(cal_path), width=920))\n\n"
        "print('\\nPaired-Bootstrap Comparison of Prior Models (B=2,000 resamples, 10-fold LOGO-CV):')\n"
        "display(compare_prior_models(games.values(), ds, model).round(4))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 3. Live Expected Points (EP) Visuals\n"
        "Below are the synchronized animated replays for Real Madrid's Q1 possession against Lenovo Tenerife "
        "(`outputs/fig1_live_court_ep.gif` and `outputs/fig2_team_ep_timeline.gif`), matching Figures 1 and 2 in `README.md`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "for _p in ('outputs/fig1_live_court_ep.gif', 'outputs/fig2_team_ep_timeline.gif'):\n"
        "    if Path(_p).exists():\n"
        "        display(Image(filename=_p, width=920))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 4. Reproducible Individual Offense, Team Schemes & Validation Tables\n"
        "Every metric reported in `README.md` is reproduced directly below from `evaluate_all_games` and the saved pipeline CSVs under `outputs/`."
    ))

    cells.append(nbf.v4.new_code_cell(
        "res = evaluate_all_games(games.values(), ds, model)\n\n"
        "s10 = res['shooters_10g']\n"
        "print('1. Shot Selection (min 10 FGA, mean EP at release):')\n"
        "display(s10[s10['fga'] >= 10].sort_values('mean_ep_release', ascending=False)[['shooter_name', 'team', 'fga', 'pts', 'mean_ep_release', 'poe_per_shot_prior']].head(6).round(3))\n\n"
        "print('2. Shot-Making / POE (min 10 FGA, Pts - EP_release per shot):')\n"
        "display(s10[s10['fga'] >= 10].sort_values('poe_per_shot_prior', ascending=False)[['shooter_name', 'team', 'fga', 'pts', 'mean_ep_release', 'poe_per_shot_prior']].head(6).round(3))\n\n"
        "sc = res['self_shot_creation']\n"
        "print('3. Self Shot Creation (touches >= 0.4s, min 15 touches):')\n"
        "display(sc[sc['touches'] >= 15][['player_name', 'team', 'touches', 'mean_ep_catch', 'mean_ep_peak', 'mean_delta_ep']].head(6).round(3))\n\n"
        "dr = res['drives']['drivers']\n"
        "print('4. Drive Creation (min 10 drives, Team EP gain):')\n"
        "display(dr[dr['drives'] >= 10].sort_values('mean_delta_team_ep', ascending=False)[['driver_name', 'team', 'drives', 'blowby_rate', 'mean_delta_team_ep', 'total_delta_team_ep', 'mean_delta_floor']].head(6).round(3))\n\n"
        "plb = res['passers']\n"
        "print('5. Passing Value (min 20 passes, EP_rec - EP_pass):')\n"
        "display(plb[plb['passes'] >= 20].sort_values('mean_xpts_created', ascending=False)[['passer_name', 'team', 'passes', 'mean_xpts_created', 'mean_vision_gap', 'pct_optimal_target']].head(6).round(3))\n\n"
        "print('6. Passing Vision (min 20 passes, EP_rec - max_j EP_j):')\n"
        "display(plb[plb['passes'] >= 20].sort_values('mean_vision_gap', ascending=False)[['passer_name', 'team', 'passes', 'mean_vision_gap', 'mean_xpts_created', 'pct_optimal_target']].head(6).round(3))\n\n"
        "obp = res['offball_positioning']\n"
        "print('7. Off-Ball Positioning (min 1.5 off-ball minutes):')\n"
        "display(obp[obp['offball_minutes'] >= 1.5][['player_name', 'team', 'offball_minutes', 'mean_offball_ep']].head(6).round(3))\n\n"
        "cut = res['offball_screens']['cutters']\n"
        "print('8. Off-Ball Cuts (min 10 cuts):')\n"
        "display(cut[cut['offball_screens'] >= 10][['cutter_name', 'team', 'offball_screens', 'mean_delta_cutter', 'mean_delta_team_ep']].head(6).round(3))\n\n"
        "obs_s = res['offball_screens']['screeners']\n"
        "print('9. Off-Ball Screens (min 10 screens, Team EP gain):')\n"
        "display(obs_s[obs_s['offball_screens'] >= 10].sort_values('mean_delta_team_ep', ascending=False)[['screener_name', 'team', 'offball_screens', 'mean_delta_team_ep', 'mean_delta_cutter', 'mean_delta_floor']].head(6).round(3))\n\n"
        "pnr_h = res['pnr']['handlers']\n"
        "print('10a. PnR Ball Handling (min 15 picks, Team EP gain):')\n"
        "display(pnr_h[pnr_h['picks'] >= 15].sort_values('mean_delta_team_ep', ascending=False)[['handler_name', 'team', 'picks', 'mean_delta_team_ep', 'mean_delta_floor', 'mean_delta_gravity']].head(6).round(3))\n\n"
        "pnr_s = res['pnr']['screeners']\n"
        "print('10b. On-Ball Screens & Rolls (min 15 picks, Team EP & Roll EP gain):')\n"
        "display(pnr_s[pnr_s['picks'] >= 15].sort_values('mean_delta_team_ep', ascending=False)[['screener_name', 'team', 'picks', 'mean_delta_team_ep', 'mean_delta_screener', 'mean_delta_floor']].head(6).round(3))\n\n"
        "print('11. Team Offense, Defense, Net EP Ratings & Play Types (1,906 plays, 17 teams):')\n"
        "display(res['team_ep_ratings'].round(3))\n"
        "display(res['play_design_ep'].round(3))\n\n"
        "print('12. Defensive Coverages (PnR & Off-Ball Screens):')\n"
        "display(res['pnr']['coverage'].head(6).round(3))\n"
        "obs_cov = res['offball_screens']['coverage']\n"
        "display(obs_cov.head(6).round(3))\n"
        "tw = obs_cov[obs_cov['coverage'].str.startswith(('trail', 'whip'))]\n"
        "sw = obs_cov[obs_cov['coverage'].str.startswith('switch')]\n"
        "print(f\"  Pooled off-ball switch (n={int(sw['offball_screens'].sum())}): touch={(sw['touch_rate']*sw['offball_screens']).sum()/sw['offball_screens'].sum():.3f}, cutter_dEP={(sw['mean_delta_cutter']*sw['offball_screens']).sum()/sw['offball_screens'].sum():+.3f}, team_dEP={(sw['mean_delta_team_ep']*sw['offball_screens']).sum()/sw['offball_screens'].sum():+.3f}\")\n"
        "print(f\"  Pooled off-ball trail/whip (n={int(tw['offball_screens'].sum())}): touch={(tw['touch_rate']*tw['offball_screens']).sum()/tw['offball_screens'].sum():.3f}, cutter_dEP={(tw['mean_delta_cutter']*tw['offball_screens']).sum()/tw['offball_screens'].sum():+.3f}, team_dEP={(tw['mean_delta_team_ep']*tw['offball_screens']).sum()/tw['offball_screens'].sum():+.3f}\")\n\n"
        "print('13. Matched No-Action Placebo Bootstrap, Tracking Noise & Nested Next-3s LOGO-CV:')\n"
        "display(pd.read_csv('outputs/action_placebo_comparison_10g.csv')[['action', 'n_action', 'raw_mean_lift', 'placebo_matched_lift', 'net_lift_above_placebo', 'boot_p_value']].round(4))\n"
        "display(pd.read_csv('outputs/tracking_noise_robustness_10g.csv').round(4))\n"
        "p3 = pd.read_csv('outputs/prospective_next3s_logo_cv_10g.csv')\n"
        "display(p3[(p3['model']=='logit') & (p3['kind']=='clf')].pivot(index='target', columns='features', values='auc')[['ball_only', 'baseline_16', 'baseline_16+BLEP', 'baseline_16+BLEP+dyn', 'BLEP_only']].round(4))\n\n"
        "print('14. Bonus Future-Work Exploratory Checks (Shooter Gravity, 293-Game POE, Lineup Spacing):')\n"
        "og = res['offball_gravity']['summary']\n"
        "print(f\"  Off-Ball 3PT Gravity (n={og['n_players']} players): r={og['corr_3pt_prior_vs_def_dist']:+.3f} (p={og['p_value']:.3f}, slope={og['slope_ft_per_10pct_3pt']:+.2f} ft per +10% 3PT prior)\")\n"
        "s293 = res['shooters_293g']\n"
        "display(s293[s293['attempts'] >= 150][['player_name', 'team_name', 'attempts', 'three_rate', 'open_share', 'poe_293', 'poe_per_shot_293']].head(6).round(3))"
    ))

    cells.append(nbf.v4.new_markdown_cell(
        "## 5. Limitations & Future Work\n"
        "- **Sample horizons:** Shooting priors draw from one season (283 leave-out games), while speed/change-of-direction profiles and 10-game tracking leaderboards reflect 1-2 games per player.\n"
        "- **Team EP scope:** Team EP is a 5-player shooting-opportunity metric without explicit turnover, free-throw, or offensive-rebound branches.\n"
        "- **Tracking scope:** SkillCorner player coordinates are 2D without body orientation or man-vs.-zone coverage tags.\n"
        "- **Next extensions:** Turnover/FT/OREB branches, shot-clock selection adjustments, floor spacing, shooter gravity, and matchup/attention models for player-level defense."
    ))

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    out_nb = ROOT / "submission.ipynb"

    client = NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbf.write(nb, out_nb)
    print(f"Built and executed {out_nb} cleanly!")
    return out_nb


if __name__ == "__main__":
    build_notebook()
