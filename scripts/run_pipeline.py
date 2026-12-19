"""End-to-end reproducible pipeline for Expected Points (EP) for Basketball (Analytics Cup 2.0)."""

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
    build_halfcourt_frame_table,
    build_leave_out_priors,
    build_nested_logo_frame_table,
    compare_prior_models,
    evaluate_all_games,
    evaluate_pred_error_sensitivity,
    evaluate_prospective_next_3s,
    evaluate_tracking_noise_robustness,
    evaluate_unified_action_currency,
    fit_closeout_physics,
    fit_open_spaces_model,
    is_three_pointer,
)
from open_spaces.xpts import FEATURE_NAMES


def _sanitize_json(obj):
    """Recursively convert NaN/Inf and numpy scalars to valid RFC-8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("EXPECTED POINTS (EP) FOR BASKETBALL - END-TO-END PIPELINE")
    print("=" * 78)

    ds = SkillCornerDataset()
    games = ds.load_all_games(GAME_IDS)
    print(f"1. Loaded {len(games)} ACB games ({sum(len(g.frame_idx) for g in games.values()):,} live 5v5 frames) in {time.time()-t0:.2f}s")

    priors = build_leave_out_priors(ds, games.values(), subtract_held_out=True)
    co = fit_closeout_physics(games.values(), ds)
    model = fit_open_spaces_model(games.values(), ds, priors, co)

    print("\n2. CORE MODEL VALIDATION (10-FOLD LEAVE-ONE-GAME-OUT CV):")
    for k, v in model.cv_metrics.items():
        print(f"   {k:28s}: {v:.4f}" if isinstance(v, float) else f"   {k:28s}: {v}")
    print("   Bayesian Offset weights (physically monotonic signs):")
    for nm, w in zip(FEATURE_NAMES, model.w_full):
        print(f"     {nm:24s}: {w:+.4f}")

    # Demonstrate player-prior contrast on the exact same Real Madrid vs Tenerife frame
    active_ids = set().union(*[g.player_names.keys() for g in games.values()])
    pt = priors.table.loc[priors.table.index.isin(active_ids)]
    sniper_id = int(pt.sort_values("eb_above_break_3", ascending=False).index[0])
    big_id = int(pt.sort_values("eb_above_break_3", ascending=True).index[0])
    g_rm = games[184439]
    s0 = [s for s in g_rm.events["shots"] if s["three"] and s["catchAndShoot"]][0]
    fr = g_rm.get_oriented_frame(s0["startFrame"], s0["offTeamId"])
    surf_s = model.compute_court_surface(fr, sniper_id)
    surf_b = model.compute_court_surface(fr, big_id)
    m3 = is_three_pointer(surf_s["gx"], surf_s["gy"])
    print("\n   Same defensive frame — Player-Prior Surface Contrast:")
    print(f"     Elite Sniper ({pt.loc[sniper_id, 'player_name']}): max 3PT = {surf_s['xpts'][m3].max():.3f} xPts | max Rim = {surf_s['xpts'][~m3].max():.3f} xPts")
    print(f"     Non-Shooter  ({pt.loc[big_id, 'player_name']}): max 3PT = {surf_b['xpts'][m3].max():.3f} xPts | max Rim = {surf_b['xpts'][~m3].max():.3f} xPts")

    print("\n3. RUNNING 4 DOWNSTREAM SCOUTING MODULES ACROSS ALL 10 GAMES...")
    t_m = time.time()
    res = evaluate_all_games(games.values(), ds, model)
    print(f"   Completed all 4 modules in {time.time()-t_m:.2f}s")

    # Save clean CSV outputs
    res["passers"].to_csv(out_dir / "passer_leaderboard_10g.csv", index=False)
    res["shooters_10g"].to_csv(out_dir / "shooter_poe_10g.csv", index=False)
    res["shooters_293g"].to_csv(out_dir / "shooter_poe_293g.csv", index=False)
    res["closeout_defenders"].to_csv(out_dir / "closeout_defenders_10g.csv", index=False)
    res["contest_defenders_dpoe"].to_csv(out_dir / "contest_defenders_dpoe_10g.csv", index=False)
    res["pnr"]["handlers"].to_csv(out_dir / "pnr_handlers_10g.csv", index=False)
    res["pnr"]["screeners"].to_csv(out_dir / "pnr_screeners_10g.csv", index=False)
    res["pnr"]["coverage"].to_csv(out_dir / "pnr_coverage_summary.csv", index=False)
    res["offball_gravity"]["table"].to_csv(out_dir / "offball_gravity_10g.csv", index=False)
    res["closeout_timing_windows"].to_csv(out_dir / "closeout_timing_windows_10g.csv", index=False)
    res["drives"]["drivers"].to_csv(out_dir / "drives_handlers_10g.csv", index=False)
    res["drives"]["by_blowby"].to_csv(out_dir / "drives_blowby_summary.csv", index=False)
    res["offball_screens"]["cutters"].to_csv(out_dir / "offball_screens_cutters_10g.csv", index=False)
    res["offball_screens"]["screeners"].to_csv(out_dir / "offball_screens_screeners_10g.csv", index=False)
    res["offball_screens"]["coverage"].to_csv(out_dir / "offball_screens_coverage_10g.csv", index=False)
    res["self_shot_creation"].to_csv(out_dir / "self_shot_creation_10g.csv", index=False)
    res["offball_positioning"].to_csv(out_dir / "offball_positioning_10g.csv", index=False)
    res["shot_selection_lineups"]["team_shot_selection"].to_csv(out_dir / "team_shot_selection_10g.csv", index=False)
    res["shot_selection_lineups"]["lineup_spacing"].to_csv(out_dir / "lineup_spacing_10g.csv", index=False)
    res["action_placebo_comparison"].to_csv(out_dir / "action_placebo_comparison_10g.csv", index=False)
    res["play_level_ep"].to_csv(out_dir / "play_level_ep_10g.csv", index=False)
    res["team_ep_ratings"].to_csv(out_dir / "team_ep_ratings_10g.csv", index=False)
    res["play_design_ep"].to_csv(out_dir / "play_design_ep_10g.csv", index=False)
    prior_cmp_df = compare_prior_models(games.values(), ds, model)
    prior_cmp_df.to_csv(out_dir / "prior_model_comparison_10g.csv", index=False)

    print("\n4. RUNNING UNIFIED ACTION CURRENCY, TRACKING-NOISE STRESS TEST & NESTED NEXT-3S LOGO-CV...")
    t_val = time.time()
    hc_frames = build_halfcourt_frame_table(games.values(), ds, model, step_frames=5)
    uac = evaluate_unified_action_currency(hc_frames, games.values(), passes_df=res["passes"])
    noise_rob = evaluate_tracking_noise_robustness(games.values(), ds, model, n_draws=5)
    # Strictly nested 10-fold LOGO-CV frame table: each held-out game scored by fold-fitted closeout+BLEP!
    hc_frames_oof = build_nested_logo_frame_table(games.values(), ds, priors, step_frames=5)
    next3_df = evaluate_prospective_next_3s(hc_frames_oof, games.values())
    uac["action_summary"].to_csv(out_dir / "unified_action_currency_10g.csv", index=False)
    uac["context_splits"].to_csv(out_dir / "unified_action_context_splits_10g.csv", index=False)
    noise_rob["draws"].to_csv(out_dir / "tracking_noise_robustness_10g.csv", index=False)
    next3_df.to_csv(out_dir / "prospective_next3s_logo_cv_10g.csv", index=False)
    print(f"   Completed validation suite on {len(hc_frames):,} pre-shot non-cutaway 5Hz frames in {time.time()-t_val:.1f}s")
    print("\n--- F1. UNIFIED ACTION CURRENCY & REPAIR HALF-LIFE (Team BLEP, mean[0..1.5s] - mean[-1..0s]) ---")
    print(uac["action_summary"][["action", "n", "delta_blep", "excess_over_null", "repaired_within_3s", "median_half_life_s", "pass_receiver_delta_blep", "boot_p_vs_null"]].round(4).to_string(index=False))
    print("\n--- F2. TRACKING-NOISE PERTURBATION STRESS TEST (SkillCorner 90% predError radius) ---")
    for k_r, v_r in noise_rob["summary"].items():
        print(f"   {k_r:34s}: {v_r:.4f}" if isinstance(v_r, float) else f"   {k_r:34s}: {v_r}")
    print("\n--- F3. PROSPECTIVE NEXT-3S LOGO-CV (AUC / R2 BEYOND 16-FEATURE SPACING BASELINE) ---")
    c_ord = ["ball_only", "baseline_16", "baseline_16+BLEP", "baseline_16+BLEP+dyn", "BLEP_only"]
    for m_k in ("logit", "gbm"):
        sub_c = next3_df[(next3_df["model"] == m_k) & (next3_df["kind"] == "clf")]
        if not sub_c.empty:
            print(f"   Classification AUC ({m_k}):")
            print(sub_c.pivot(index="target", columns="features", values="auc")[c_ord].round(4).to_string())
    for m_k in ("ridge", "gbm"):
        sub_r = next3_df[(next3_df["model"] == m_k) & (next3_df["kind"] == "reg")]
        if not sub_r.empty:
            print(f"   Regression R2 ({m_k}):")
            print(sub_r.pivot(index="target", columns="features", values="r2")[c_ord].round(4).to_string())

    pe_sens = evaluate_pred_error_sensitivity(games.values(), model, n_shots_sample=300, n_mc_draws=30)
    summary = {
        "cv_metrics": model.cv_metrics,
        "pred_error_sensitivity": pe_sens,
        "tracking_noise_robustness": noise_rob["summary"],
        "unified_action_currency": uac["action_summary"].to_dict(orient="records"),
        "prospective_next3s_logo_cv": next3_df.to_dict(orient="records"),
        "n_non_cutaway_hc_5hz_frames": int(len(hc_frames)),
        "closeout_diagnostics": co.diagnostics,
        "closeout_timing_windows": res["closeout_timing_windows"].to_dict(orient="records"),
        "drives_by_blowby": res["drives"]["by_blowby"].to_dict(orient="records"),
        "action_placebo_comparison": res["action_placebo_comparison"].to_dict(orient="records"),
        "shot_selection_summary": res["shot_selection_lineups"]["shot_selection_summary"],
        "lineup_spacing_summary": res["shot_selection_lineups"]["lineup_summary"],
        "shot_arc_3d": res["shot_arc_3d"]["summary"],
        "offball_gravity": res["offball_gravity"]["summary"],
        "counterpoints": res["counterpoints"]["summary"],
        "closeout_params": {
            "tau_react": co.tau_react,
            "v_close": co.v_close,
            "min_contest_dist": co.min_contest_dist,
            "speed_alpha": co.speed_alpha,
            "accel_alpha": co.accel_alpha,
            "median_p95_speed": co.median_p95_speed,
            "median_p95_accel": co.median_p95_accel,
            "flight_intercept": co.flight_intercept,
            "flight_slope": co.flight_slope,
            "lob_extra_flight_s": co.lob_extra_flight_s,
            "cns_release_time": co.cns_release_time,
        },
        "weights_full": dict(zip(FEATURE_NAMES, [float(x) for x in model.w_full])),
    }
    (out_dir / "model_summary.json").write_text(json.dumps(_sanitize_json(summary), indent=2, allow_nan=False))

    # Print crisp leaderboards
    print("\n--- A. TOP 10 PASSERS BY xPts CREATED (min 20 passes, 10 games) ---")
    plb = res["passers"]
    p_filt = plb[plb["passes"] >= 20].head(10)
    print(p_filt[["passer_name", "team", "passes", "assist_opps", "high_value_looks", "total_xpts_created", "xpts_created_per_100p", "pct_optimal_target"]].to_string(index=False))

    print("\n--- B1. TOP 10 SHOOTERS BY 293-GAME ZONE-ADJUSTED SEASON POE (min 150 FGA) ---")
    s293 = res["shooters_293g"]
    print(s293[s293["attempts"] >= 150][["player_name", "team_name", "attempts", "three_rate", "open_share", "xpts_zone_293", "actual_zone_pts_293", "poe_293", "poe_per_shot_293"]].head(10).to_string(index=False))

    print("\n--- B2. TOP 8 SHOOTERS BY 10-GAME TRACKING POE_AGNOSTIC (min 10 FGA) ---")
    s10 = res["shooters_10g"]
    print(s10[s10["fga"] >= 10][["shooter_name", "team", "fga", "pts", "xpts_agnostic", "poe_agnostic", "poe_vs_prior", "mean_prior_premium"]].head(8).to_string(index=False))

    print("\n--- C1. TOP 10 CLOSEOUT DEFENDERS BY NET CLOSEOUT VALUE (min 5 closeouts) ---")
    clb = res["closeout_defenders"]
    c_filt = clb[clb["closeouts"] >= 5].head(10)
    print(c_filt[["def_name", "def_team", "closeouts", "mean_erase_flight", "mean_erase_recovery", "blowby_rate", "mean_dist_closed_oe", "total_net_closeout_val"]].to_string(index=False))

    print("\n--- C2. TOP 8 SHOT-CONTEST DEFENDERS BY dPOE (min 12 shots contested) ---")
    dlb = res["contest_defenders_dpoe"]
    print(dlb[dlb["shots_contested"] >= 12][["closest_def_name", "def_team", "shots_contested", "opp_fg_pct", "opp_xpts_per_shot", "opp_pts_per_shot", "total_dpoe", "mean_front_dist"]].head(8).to_string(index=False))

    print(f"\n--- D1. PICK-AND-ROLL: DIRECT vs INDIRECT PICKS (n={len(res['pnr']['picks']):,}) ---")
    print(res["pnr"]["direct_vs_indirect"].to_string(index=False))
    print("\n--- D1b. MATCHED NO-ACTION PLACEBO BASELINE COMPARISON (Start-Level Stratified) ---")
    print(res["action_placebo_comparison"].round(4).to_string(index=False))

    print("\n--- D2. PICK-AND-ROLL BY ACB DEFENSIVE COVERAGE ---")
    print(res["pnr"]["coverage"].head(8).to_string(index=False))

    print("\n--- D3. TOP 8 PnR BALL HANDLERS BY TOTAL FLOOR VALUE LIFT (min 12 picks) ---")
    hlb = res["pnr"]["handlers"]
    print(hlb[hlb["picks"] >= 12][["handler_name", "team", "picks", "direct_pct", "mean_delta_floor", "mean_delta_handler", "mean_delta_screener", "mean_delta_gravity", "total_delta_floor"]].head(8).to_string(index=False))

    print("\n--- D4. TOP 8 PnR SCREENERS BY TOTAL FLOOR VALUE LIFT (min 12 picks) ---")
    sclb = res["pnr"]["screeners"]
    print(sclb[sclb["picks"] >= 12][["screener_name", "team", "picks", "direct_pct", "mean_delta_floor", "mean_delta_handler", "mean_delta_screener", "mean_delta_gravity", "total_delta_floor"]].head(8).to_string(index=False))

    print(f"\n--- D5. DRIVING & PAINT-COLLAPSE CREATION (n={len(res['drives']['drives']):,} half-court drives) ---")
    print(res["drives"]["by_blowby"].round(3).to_string(index=False))
    dlb_dr = res["drives"]["drivers"]
    print("\nTop 8 Drivers by Per-Drive Floor Lift (min 8 drives):")
    print(dlb_dr[dlb_dr["drives"] >= 8][["driver_name", "team", "drives", "blowby_rate", "mean_delta_floor", "mean_delta_driver", "mean_delta_collapse", "mean_delta_perim_collapse"]].head(8).round(3).to_string(index=False))

    print(f"\n--- D6. TRUE OFF-BALL SCREENS (n={len(res['offball_screens']['screens']):,} off-ball screens by coverage) ---")
    print(res["offball_screens"]["coverage"].head(6).round(3).to_string(index=False))

    print("\n--- D7. SHOT SELECTION DISCIPLINE & 5-MAN LINEUP SPACING ---")
    ss_s = res["shot_selection_lineups"]["shot_selection_summary"]
    lu_s = res["shot_selection_lineups"]["lineup_summary"]
    print(f"  Shot Selection (n={ss_s['n_hc_shooting_chances']} HC shots): mean shot BLEP={ss_s['mean_shot_xpts']:.3f} vs peak poss BLEP={ss_s['mean_peak_poss_xpts']:.3f} (capture ratio={ss_s['mean_capture_ratio']:.3f}, passed-up >=1.20 open look rate={ss_s['passed_up_open_rate']*100:.1f}%)")
    print(f"    Actual pts/shot: clean capture={ss_s['pts_when_clean_capture']:.3f} vs passed-up open look={ss_s['pts_when_passed_up_open']:.3f} (corr capture_ratio vs pts: r={ss_s['corr_capture_ratio_vs_pts']:+.3f}, p={ss_s['p_value_capture_vs_pts']:.2e})")
    print(f"  Lineup Spacing (n={lu_s['n_hc_chances']} HC chances, {lu_s['n_unique_lineups']} lineups): mean 5P space={lu_s['mean_total_5p_space']:.3f}, best option={lu_s['mean_best_option_xpts']:.3f}")
    print(f"    Actual pts/HC chance: top-quartile spacing={lu_s['pts_top_quartile_spacing']:.3f} vs bottom-quartile={lu_s['pts_bottom_quartile_spacing']:.3f} (corr 5P space vs pts: r={lu_s['corr_5p_space_vs_pts']:+.3f}, p={lu_s['p_value_5p_space_vs_pts']:.2e})")
    print("  Top 6 5-Man Lineups by Combined Floor Space (min 12 HC chances):")
    lu_lb = res["shot_selection_lineups"]["lineup_spacing"]
    print(lu_lb[lu_lb["hc_chances"] >= 12][["team", "lineup", "hc_chances", "mean_total_5p_space", "mean_best_option_xpts", "pct_high_threat", "mean_pts_per_chance"]].head(6).round(3).to_string(index=False))

    print("\n--- E. EMPIRICAL VALIDATIONS & PRIOR MODEL COMPARISON ---")
    sa = res["shot_arc_3d"]["summary"]
    og = res["offball_gravity"]["summary"]
    cp = res["counterpoints"]["summary"]
    cd = co.diagnostics
    print(f"  0. Individualized Closeout Physics (n={cd['n_closeout_checkpoints']} checkpoints, {cd['n_players_profiled']} players profiled):")
    print(f"     Per-player tau_i range: {cd['tau_min_s']:.2f}–{cd['tau_max_s']:.2f}s (med {cd['tau_median_s']:.2f}s) | v_close_i range: {cd['v_close_min_fps']:.1f}–{cd['v_close_max_fps']:.1f} ft/s (med {cd['v_close_median_fps']:.1f})")
    print(f"     Strict LOGO-CV RMSE: static {cd['closeout_static_rmse_ft']:.2f} ft -> uniform {cd['closeout_logo_rmse_uniform_ft']:.4f} ft -> Level-1 speed/agility prior {cd['closeout_logo_rmse_indiv_ft']:.4f} ft (OOF bootstrap win={cd['prob_indiv_beats_uniform_logo_pct']:.1f}%)")
    print(f"     Level-2 EB shrinkage (shrinking observed closeout speed toward speed prior, lambda={cd['eb_speed_lambda']:.0f}): leave-one-closeout-out RMSE drops to {cd['closeout_loeo_eb_rmse_ft']:.4f} ft (vs {cd['closeout_l1_prior_rmse_ft']:.4f} ft prior-only)")
    print(f"     Closeout Time vs Ball Arrival: corr(pred t_closeout, obs) = {cd['closeout_time_vs_obs_corr']:+.3f} | prospective LOGO clean-window AUC = {cd['clean_window_prospective_logo_auc']:.3f} (obs-flight diag AUC = {cd['clean_window_shot_taken_auc']:.3f})")
    print("\n     Closeouts by Clean Shooting Window (t_closeout - t_ball):")
    print(res["closeout_timing_windows"].round(3).to_string(index=False))
    if sa:
        print(f"\n  1. 3D Shot-Arc Closeout (Daly-Grafstein 2020, n={sa['n_3pa']}): r={sa['corr_peak_z_vs_def_dist']:+.3f} (95% CI [{sa['ci95_lo']:+.3f}, {sa['ci95_hi']:+.3f}], p={sa['p_value']:.2e})")
    if og:
        print(f"  2. Off-Ball 3PT Gravity (Barron DFFT, n={og['n_players']}): r={og['corr_3pt_prior_vs_def_dist']:+.3f} (95% CI [{og['ci95_lo']:+.3f}, {og['ci95_hi']:+.3f}], p={og['p_value']:.3f})")
    if cp:
        print(f"  3. Counterpoints 2-Axis Defense (Franks 2015, n={cp['n_defenders']}): r={cp['corr_closeout_vs_dpoe']:+.3f} (95% CI [{cp['ci95_lo']:+.3f}, {cp['ci95_hi']:+.3f}], p={cp['p_value']:.3f})")
    print("\n  Paired-Bootstrap Prior Model Comparison (B=2,000 resamples, 10-fold LOGO-CV):")
    print(prior_cmp_df.round(4).to_string(index=False))

    print(f"\nDone! Total wall time: {time.time()-t0:.2f}s. Outputs written to {out_dir}")


if __name__ == "__main__":
    main()
