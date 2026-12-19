"""Unit tests for open_spaces 8-zone geometry, smooth blending, individualized (tau_i, v_i), and 3D ball arrival."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from open_spaces.closeout import CloseoutPhysicsModel
from open_spaces.data import (
    HOOP_XY,
    classify_court_zone,
    compute_smooth_zone_weights,
    is_three_pointer,
    point_value,
)
from open_spaces.xpts import _front_contest_geometry


def test_fiba_three_point_and_eight_zone_geometry() -> None:
    assert not bool(is_three_pointer(np.array([-40.0]), np.array([0.0]))[0])
    assert str(classify_court_zone(np.array([-40.0]), np.array([0.0]))[0]) == "rim"
    assert float(point_value(np.array([-40.0]), np.array([0.0]))[0]) == 2.0

    # Left corner 3 (attacking -x -> left is +y, angle >= +78 deg)
    assert bool(is_three_pointer(np.array([-40.75]), np.array([22.0]))[0])
    assert str(classify_court_zone(np.array([-40.75]), np.array([22.0]))[0]) == "corner_3_left"
    assert str(classify_court_zone(np.array([-40.75]), np.array([-22.0]))[0]) == "corner_3_right"
    assert str(classify_court_zone(np.array([-40.75]), np.array([22.0]), n_zones=5)[0]) == "corner_3"
    assert float(point_value(np.array([-40.75]), np.array([22.0]))[0]) == 3.0

    # Left & right wing 3s
    assert str(classify_court_zone(np.array([-26.0]), np.array([18.0]))[0]) == "wing_3_left"
    assert str(classify_court_zone(np.array([-26.0]), np.array([-18.0]))[0]) == "wing_3_right"

    # Top of the key 3 (> 22.15 ft straight out from hoop at -40.75, 0)
    assert bool(is_three_pointer(np.array([-17.0]), np.array([0.0]))[0])
    assert str(classify_court_zone(np.array([-17.0]), np.array([0.0]))[0]) == "top_3"
    assert str(classify_court_zone(np.array([-17.0]), np.array([0.0]), n_zones=5)[0]) == "above_break_3"

    # Mid-range two inside arc (20 ft from hoop)
    assert not bool(is_three_pointer(np.array([HOOP_XY[0] + 20.0]), np.array([0.0]))[0])
    assert str(classify_court_zone(np.array([HOOP_XY[0] + 20.0]), np.array([0.0]))[0]) == "mid_range"


def test_front_defender_exerts_stronger_contest_than_trailing_defender() -> None:
    shooter = np.array([[-25.0, 0.0]])  # 15.75 ft straight in front of hoop (-40.75, 0)
    def_front = np.array([[-28.0, 0.0]])  # 3 ft between shooter and hoop
    def_behind = np.array([[-22.0, 0.0]])  # 3 ft behind shooter (away from hoop)
    zero_v = np.zeros((1, 2))

    d_front, _, _, _ = _front_contest_geometry(shooter, def_front, zero_v)
    d_behind, _, _, _ = _front_contest_geometry(shooter, def_behind, zero_v)
    assert float(d_front[0]) < float(d_behind[0]), "Front defender must yield smaller effective contest distance"


def test_smooth_eight_zone_weights_unity_symmetry_and_arc_cliff() -> None:
    xs = np.array([-40.0, -33.0, -24.0, -40.0, -40.0, -26.0, -26.0, -16.0])
    ys = np.array([0.0, 2.0, 12.0, 22.5, -22.5, 18.0, -18.0, 0.0])
    w = compute_smooth_zone_weights(xs, ys, n_zones=8)
    assert w.shape == (8, 8)
    assert np.all(w >= -1e-12)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(w[:3, 3:], 0.0)
    assert np.allclose(w[3:, :3], 0.0)
    assert np.isclose(w[3, 3], w[4, 4], atol=1e-6)
    assert np.isclose(w[5, 5], w[6, 6], atol=1e-6)
    assert int(np.argmax(w[7])) == 7


def test_individualized_closeout_time_and_3d_ball_arrival() -> None:
    co = CloseoutPhysicsModel(
        flight_intercept=0.03,
        flight_slope=0.019,
        lob_extra_flight_s=0.13,
        cns_release_time=0.80,
        tau_react=0.47,
        v_close=12.6,
        min_contest_dist=4.27,
        speed_alpha=0.89,
        accel_alpha=1.78,
        pass_clf=LogisticRegression(),
        pass_feat_mean=np.zeros(7),
        pass_feat_std=np.ones(7),
        diagnostics={},
        player_p95_speed={101: 15.8, 202: 11.5},
        player_p95_accel={101: 15.4, 202: 11.8},
        median_p95_speed=13.7,
        median_p95_accel=13.75,
    )
    target = np.array([[-20.0, 0.0]])
    def_xy = np.array([[-34.0, 0.0]])  # 14 ft away
    def_vxy = np.zeros((1, 2))

    # Quicker-reacting, faster guard (101) arrives strictly sooner & closer than slower big (202)
    t_fast, _ = co.predict_closeout_time(target, def_xy, def_vxy, def_ids=np.array([101]))
    t_slow, _ = co.predict_closeout_time(target, def_xy, def_vxy, def_ids=np.array([202]))
    assert float(t_fast[0]) < float(t_slow[0])

    d_fast, _, _ = co.project_defender_distances(
        target, def_xy, def_vxy, np.array([1.0]), def_ids=np.array([101]), tighten_early_arrival=True
    )
    d_slow, _, _ = co.project_defender_distances(
        target, def_xy, def_vxy, np.array([1.0]), def_ids=np.array([202]), tighten_early_arrival=True
    )
    assert float(d_fast[0]) < float(d_slow[0])

    # 3D ball height: high-arc lob (z=11 ft) takes strictly longer to arrive than chest pass (z=4 ft)
    t_chest = float(co.predict_ball_arrival_time(np.array([20.0]), ball_z=4.0)[0])
    t_lob = float(co.predict_ball_arrival_time(np.array([20.0]), ball_z=11.0)[0])
    assert t_lob > t_chest + 0.05

    # Exact quadratic first-crossing (6 ft away closing at 25 ft/s crosses 4.5 ft at t = 1.5/25 = 0.060s)
    t_cross, _ = co.predict_closeout_time(
        np.array([[0.0, 0.0]]), np.array([[-6.0, 0.0]]), np.array([[25.0, 0.0]])
    )
    assert np.isclose(float(t_cross[0]), 0.06, atol=1e-4), f"Expected 0.0600s, got {t_cross[0]}"

    # Initial distance preservation at dt=0 (1 ft away must stay 1.00 ft, NOT snap to min_contest_dist=4.27!)
    d_zero, _, _ = co.project_defender_distances(
        np.array([[0.0, 0.0]]), np.array([[-1.0, 0.0]]), np.zeros((1, 2)), np.array([0.0])
    )
    assert np.isclose(float(d_zero[0]), 1.0, atol=1e-4), f"Expected 1.00 ft, got {d_zero[0]}"


def test_drives_offball_screens_and_shot_selection_invariants() -> None:
    """Verify new drives, off-ball screens, and shot-selection/lineup modules on one real ACB game."""
    from open_spaces import (
        SkillCornerDataset,
        build_leave_out_priors,
        build_play_level_ep_table,
        evaluate_drives,
        evaluate_offball_screens,
        evaluate_shot_selection_and_lineups,
        fit_closeout_physics,
        fit_open_spaces_model,
    )

    ds = SkillCornerDataset()
    g = ds.load_game(184439)
    g2 = ds.load_game(114086)
    pr = build_leave_out_priors(ds, [g, g2], subtract_held_out=True)
    co = fit_closeout_physics([g, g2], ds)
    md = fit_open_spaces_model([g, g2], ds, pr, co)

    # Paint-aware pass completion: congested paint pass must score strictly lower than open perimeter pass
    assert "pass_completion_logo_auc" in co.diagnostics
    p_perim = float(co.predict_pass_completion(
        np.array([18.0]), np.array([6.0]), np.array([7.0]),
        targets_xy=np.array([[-20.0, 16.0]]), n_crowd_at_catch=np.array([0.0]),
    )[0])
    p_paint = float(co.predict_pass_completion(
        np.array([18.0]), np.array([1.5]), np.array([3.5]),
        targets_xy=np.array([[-38.5, 2.0]]), n_crowd_at_catch=np.array([2.0]),
    )[0])
    assert p_paint < p_perim - 0.02, f"Expected congested paint pass ({p_paint:.3f}) < open perimeter ({p_perim:.3f})"

    # Breakaway open rim must clearly exceed contested rim, and 33 ft deep-3 must be smooth (>0, not a 0.00 cliff)
    sh_id = int(g.home_ids[0, 0])
    rim_xy = np.array([-39.5, 0.0])
    x_break = md.evaluate_single_shot_context(sh_id, rim_xy, np.array([[-25.0, 0.0]]), np.zeros((1, 2)), catch_and_shoot=False)
    x_cont = md.evaluate_single_shot_context(sh_id, rim_xy, np.array([[-40.2, 1.0], [-39.0, -1.5]]), np.zeros((2, 2)), catch_and_shoot=False)
    assert x_break > x_cont + 0.35 and x_break > 1.55, f"Breakaway ({x_break:.3f}) vs contested ({x_cont:.3f})"
    x_deep33 = md.evaluate_single_shot_context(sh_id, np.array([-7.75, 0.0]), np.array([[-20.0, 0.0]]), np.zeros((1, 2)), catch_and_shoot=False)
    assert 0.15 < x_deep33 < 1.05, f"Expected smooth deep-3 BLEP at 33 ft, got {x_deep33:.3f}"

    dr = evaluate_drives([g], ds, md)
    assert len(dr["drives"]) > 30
    assert (dr["drives"]["delta_floor_xpts"] >= -1e-9).all()

    obs = evaluate_offball_screens([g], ds, md)
    assert len(obs["screens"]) > 50
    assert (obs["screens"]["delta_cutter_xpts"] >= -1e-9).all()

    ssl = evaluate_shot_selection_and_lineups([g], ds, md)
    ss = ssl["shot_selection_events"]
    assert len(ss) > 50
    assert (ss["shot_capture_gap"] >= -1e-9).all()
    assert (ss["shot_capture_ratio"] <= 1.0 + 1e-6).all()
    assert len(ssl["lineup_spacing"]) > 5

    # nflverse-style play-level EP/EPA export invariants
    ple = build_play_level_ep_table([g], ds, md, step_frames=15)
    assert len(ple) > 100
    for col in ("game_id", "play_id", "posteam", "defteam", "qtr", "ep", "epa", "shot_quality_epa", "poe", "fgoe", "cp", "success", "total_home_epa", "total_away_epa"):
        assert col in ple.columns, f"Missing nflverse column {col}"
    assert np.allclose(ple["epa"], ple["actual_pts"] - ple["ep"], atol=1e-3)
    assert ((ple["epa"] > 0).astype(int) == ple["success"]).all()
    home_sum = float(ple.loc[ple["posteam"] == g.home_team_name, "epa"].sum())
    assert np.isclose(float(ple["total_home_epa"].iloc[-1]), home_sum, atol=1e-2)

    # Exact additive Option-Weighted Team BLEP & Physics-Reachable floor-integral invariants
    tl = md.evaluate_play_timeline(g, 12405, 12475, 1338, step_frames=35, include_voronoi_integral=True, voronoi_grid_step=1.5)
    assert not tl.empty
    opt_share_sum = sum(tl[f"p{k}_opt_share"] for k in range(5))
    opt_wt_sum = sum(tl[f"p{k}_opt_weight"] for k in range(5))
    assert np.allclose(opt_share_sum, tl["team_floor_soft"], atol=1e-10)
    assert np.allclose(opt_wt_sum, 1.0, atol=1e-10)
    share_sum = sum(tl[f"p{k}_voronoi_share"] for k in range(5))
    ft2_sum = sum(tl[f"p{k}_space_ft2"] for k in range(5))
    area_sum = sum(tl[f"p{k}_voronoi_area"] for k in range(5))
    assert np.allclose(share_sum, tl["court_mean_blep"], atol=1e-10)
    assert np.allclose(ft2_sum, tl["total_space_ft2"], atol=1e-10)
    assert np.allclose(area_sum, 1.0, atol=1e-10)
    # Empty defended paint at f=12405 must NOT glow as phantom high EP
    fr0 = g.get_oriented_frame(12405, 1338)
    s0 = md.compute_combined_team_surface(fr0, grid_step=1.0, pass_adjusted=True)
    rim_i = int(np.argmin(np.hypot(s0["gx"].ravel() - (-40.75), s0["gy"].ravel())))
    assert float(s0["xpts_reachable"].ravel()[rim_i]) < 0.15
    # Voronoi ownership feeds directly into Individual EP and compute_team_ep
    ev0 = md.evaluate_frame_players(fr0, compute_agnostic=False)
    assert "voronoi_share" in ev0 and "voronoi_space_now" in ev0
    assert np.all((ev0["voronoi_space_now"] >= 0.0) & (ev0["voronoi_space_now"] <= 1.0))
    tep0, w0, sh0 = md.compute_team_ep(ev0["xpts_pass"], ev0["bh_idx"], ev0["pass_prob"], voronoi_share=ev0["voronoi_share"])
    assert np.isclose(np.sum(w0), 1.0, atol=1e-10)
    assert np.isclose(np.sum(sh0), tep0, atol=1e-10)
    assert not hasattr(md, "compute_team_blep")

    # Region-based held-out subtraction must produce zero negative residuals across all zones,
    # handle single-pass generator inputs, and keep special zones (far/backcourt/other) out of ordinary zones
    from open_spaces.priors import ZONE_5_COL_MAP, ZONE_8_COL_MAP, _aggregate_heldout_events

    aggs = ds.load_aggregates()["shots"]
    s_team = aggs[aggs["team_name"] != "total"]
    cols = list(dict.fromkeys([c for m in (ZONE_8_COL_MAP, ZONE_5_COL_MAP) for pair in m.values() for c in pair]))
    df_tot = s_team.groupby("canonical_player_id")[cols].sum()
    ho = _aggregate_heldout_events((x for x in [g]), ds).reindex(df_tot.index).fillna(0)
    assert int(ho["ho_games_played"].sum()) > 0, "Generator input must preserve games_played subtraction"
    assert int(ho["ho_ft_att"].sum()) > 0, "Generator input must preserve free-throw subtraction"
    for z, (ac, mc) in {**ZONE_8_COL_MAP, **ZONE_5_COL_MAP}.items():
        assert (df_tot[ac] - ho[f"ho_{z}_att"] >= 0).all()
        assert (df_tot[mc] - ho[f"ho_{z}_made"] >= 0).all()
    assert int(co.diagnostics["n_closeout_checkpoints"]) > 0 and len(co.fold_models) == 2


def test_cutaway_filter_clark_uncertainty_and_validation_suite(tmp_path) -> None:
    """Verify cutaway detection, SkillCorner predError arrival uncertainty, validation suite, and multi-play HTML."""
    from open_spaces import (
        SkillCornerDataset,
        arrival_time_std,
        build_halfcourt_frame_table,
        build_leave_out_priors,
        evaluate_tracking_noise_robustness,
        evaluate_unified_action_currency,
        fit_closeout_physics,
        fit_open_spaces_model,
        gaussian_min_moments,
        is_low_confidence_frame,
    )
    from open_spaces.viz import export_multi_play_interactive_html

    # Cutaway frame detection
    good_fr = {"off_det": np.ones(5), "def_det": np.ones(5), "off_err": np.full(5, 0.7), "def_err": np.full(5, 0.8)}
    bad_extrap = {"off_det": np.zeros(5), "def_det": np.array([1, 0, 0, 0, 0]), "off_err": np.ones(5), "def_err": np.ones(5)}
    bad_err = {"off_det": np.ones(5), "def_det": np.ones(5), "off_err": np.full(5, 5.0), "def_err": np.full(5, 4.5)}
    assert not is_low_confidence_frame(good_fr)
    assert is_low_confidence_frame(bad_extrap)
    assert is_low_confidence_frame(bad_err)

    # Arrival uncertainty grows monotonically with predError & extrapolation; Clark min <= min(mu)
    t_mat = np.array([[0.8, 1.2, 1.5, 2.0, 2.5]])
    sd_clean = arrival_time_std(t_mat, np.full(5, 0.5), np.ones(5))
    sd_noisy = arrival_time_std(t_mat, np.full(5, 3.0), np.zeros(5))
    assert np.all(sd_noisy > sd_clean)
    mu_min, sd_min = gaussian_min_moments(t_mat, sd_clean)
    assert float(mu_min[0]) <= float(t_mat.min()) and float(sd_min[0]) > 0.0

    # End-to-end validation helpers + multi-play HTML on 1 real game
    ds = SkillCornerDataset()
    g = ds.load_game(184439)
    g2 = ds.load_game(114086)
    pr = build_leave_out_priors(ds, [g, g2], subtract_held_out=True)
    co = fit_closeout_physics([g, g2], ds)
    md = fit_open_spaces_model([g, g2], ds, pr, co)

    fdf = build_halfcourt_frame_table([g], ds, md, step_frames=10)
    assert len(fdf) > 500
    # Verify strict pre-shot censoring: zero frames after the first shot startFrame in any chance!
    first_sh = {}
    for sh in g.events.get("shots", []):
        if sh.get("chanceId") is not None and sh.get("startFrame") is not None:
            cid = str(sh["chanceId"])
            first_sh[cid] = min(first_sh.get(cid, 10**9), int(sh["startFrame"]))
    for cid, grp_c in fdf.groupby("chance_id"):
        if cid in first_sh:
            assert int(grp_c["frame"].max()) <= first_sh[cid]

    # Verify out-of-bounds zeroing on evaluate_frame_players
    fr_oob = dict(g.get_oriented_frame(12405, 1338))
    fr_oob["off_xy"] = fr_oob["off_xy"].copy()
    fr_oob["off_xy"][0] = np.array([-47.5, 0.0])  # > 0.6 ft past baseline (-45.93)
    ev_oob = md.evaluate_frame_players(fr_oob, compute_agnostic=False)
    assert float(ev_oob["xpts_now"][0]) == 0.0 and float(ev_oob["xpts_pass"][0]) == 0.0

    assert "clean_window_prospective_logo_auc" in co.diagnostics
    uac = evaluate_unified_action_currency(fdf, [g])
    assert not uac["action_summary"].empty
    assert "closeout" in set(uac["action_summary"]["action"])
    assert "boot_p_vs_null" in uac["action_summary"].columns

    rob = evaluate_tracking_noise_robustness([g], ds, md, n_draws=2, n_events_per_kind=10)
    assert rob["summary"]["mean_shot_blep_r"] > 0.85
    assert "mean_shooter_xpts_spearman" in rob["summary"]

    out_html = export_multi_play_interactive_html(
        md,
        play_specs=[{
            "game": g, "start_frame": 12405, "end_frame": 12450, "off_team_id": 1338,
            "tab": "Test Play", "title": "Test Multi-Play Replay", "subtitle": "Test",
        }],
        out_html=tmp_path / "test_replay.html",
        step_frames=15,
        grid_step=2.0,
    )
    txt = out_html.read_text()
    assert "ev-chip" in txt and "grid_full_b64" in txt and "owner_b64" in txt and "ball_z" in txt and "PAUSE_MAP" in txt
    assert "scorecard" in txt and 'id="ind"' not in txt
    assert len(md.w_target) == 4 and md.w_target[0] > 0 and md.w_target[1] > 0 and md.w_target[3] > 0



