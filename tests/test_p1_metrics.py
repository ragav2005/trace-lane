"""Synthetic ground-truth tests for the P1 geometry metrics (laptop, no GPU)."""
import math
import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
from camera_norm import build_virtual_K  # noqa: E402
from p1_metrics import (  # noqa: E402
    bottom_band_static_profile,
    detect_step_anomalies,
    dpvo_crop_height,
    dpvo_crop_rows,
    ecef_course_fn,
    estimate_gps_time_offset,
    evaluate_geometry_gates,
    evaluate_vo_against_gps,
    foe_points,
    forward_motion_fraction,
    gps_track_from_positions,
    interpolate_keyframe_poses,
    matrix_to_quat,
    quat_to_matrix,
    gps_track_from_speed,
    ground_height_from_points,
    height_along_normal,
    height_stability,
    plane_horizon_row,
    road_roi_mask,
    triangulate_correspondences,
)

GATES = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "gates.yaml")))
GEO = GATES["p1_kill_switches"]["geometry"]
K = build_virtual_K(960, 544, GATES["virtual_camera"]["hfov_deg"])
FPS = 15.0


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def make_drive(duration=60.0, speed_fn=lambda t: 8.0, yaw_rate_fn=lambda t: 0.0, pitch_deg=3.0, height=1.45):
    """Level-ground drive. Ground frame G: x right, y down, z forward; ground plane y = +height.

    Returns metric T_wc poses expressed in the camera-0 frame, timestamps, the
    true compass heading (deg) and speed per frame, and R_cg (ground->camera rotation).
    """
    n = int(duration * FPS) + 1
    t = np.arange(n) / FPS
    psi = np.zeros(n)
    pos = np.zeros((n, 3))
    for k in range(1, n):
        dt = t[k] - t[k - 1]
        psi[k] = psi[k - 1] + math.radians(yaw_rate_fn(t[k - 1])) * dt
        v = speed_fn(t[k - 1])
        pos[k] = pos[k - 1] + v * dt * np.array([math.sin(psi[k - 1]), 0.0, math.cos(psi[k - 1])])
    R_pitch = rot_x(-math.radians(pitch_deg))  # camera looks slightly down
    T_g = np.zeros((n, 4, 4))
    for k in range(n):
        T_g[k] = np.eye(4)
        T_g[k, :3, :3] = rot_y(psi[k]) @ R_pitch
        T_g[k, :3, 3] = pos[k]
    T0_inv = np.linalg.inv(T_g[0])
    poses = np.einsum("ij,njk->nik", T0_inv, T_g)
    speeds = np.array([speed_fn(x) for x in t])
    return {"poses": poses, "t": t, "heading_deg": np.degrees(psi), "speed": speeds,
            "R_cg": R_pitch.T, "T_g": T_g, "height": height}


def heading_course_fn(t, heading_deg):
    def course(a, b):
        sel = (t >= a) & (t <= b)
        if sel.sum() < 2:
            return None
        h = np.radians(heading_deg[sel])
        return math.degrees(math.atan2(np.mean(np.sin(h)), np.mean(np.cos(h))))
    return course


def scaled(poses, s):
    p = poses.copy()
    p[:, :3, 3] /= s
    return p


# --------------------------------------------------------------------------- #
def test_vo_vs_gps_perfect_vo_with_turn():
    yaw = lambda t: 9.0 if 32.0 <= t < 37.0 else 0.0  # 45 deg right turn
    d = make_drive(yaw_rate_fn=yaw, speed_fn=lambda t: 6.0 + 2.0 * math.sin(t / 7.0))
    s_true = 7.3
    track = gps_track_from_speed(d["t"], d["speed"], course_fn=heading_course_fn(d["t"], d["heading_deg"]))
    r = evaluate_vo_against_gps(scaled(d["poses"], s_true), d["t"], track, step_anomaly=detect_step_anomalies(d["poses"], FPS))

    assert r["moving_windows"] == 6
    assert abs(r["scale_gps_median"] - s_true) / s_true < 0.01
    assert r["scale_gps_cv"] < 0.01
    assert r["window_err_median_pct"] < 1.0
    assert r["window_err_loo_median_pct"] < 1.0
    assert r["seg3s_err_median_pct"] < 1.0
    assert r["tracked_fraction"] == 1.0
    assert r["heading_err_median_deg"] < 0.5 and r["heading_err_max_deg"] < 1.0
    assert any(w["is_turn_window"] for w in r["windows"])  # 45 deg turn detected and excluded
    assert r["yaw_signal_deg"] > 40.0
    assert abs(r["yaw_slope"] - 1.0) < 0.02


def test_vo_scale_drift_is_detected_and_loo_is_not_circular():
    d = make_drive()
    vo = d["poses"].copy()
    # VO scale collapses by 40% after t = 30 s (what hood-locked DPVO does)
    steps = np.diff(vo[:, :3, 3], axis=0)
    steps[d["t"][:-1] >= 30.0] *= 0.6
    vo[1:, :3, 3] = np.cumsum(steps, axis=0)
    track = gps_track_from_speed(d["t"], d["speed"])
    r = evaluate_vo_against_gps(vo, d["t"], track)
    assert r["scale_gps_cv"] > 0.15
    # median-scale window error sees the 40% step
    assert r["window_err_median_pct"] > 15.0
    # leave-one-out: window [30,40] has scale s/0.6; neighbours s and s/0.6 average to 1.333 s,
    # so the prediction is 1.333/1.667 = 0.8 of GPS -> 20% (13.3% if the own window leaked in)
    w30 = next(w for w in r["windows"] if w["window_s"][0] == 30.0)
    assert w30["err_loo_pct"] == pytest.approx(20.0, abs=0.5)
    # the piecewise-scaled total matches GPS anyway -> proves it is circular
    assert abs(r["scaled_vo_piecewise_m_circular"] - r["total_gps_m"]) / r["total_gps_m"] < 0.01


def test_vo_teleport_lowers_tracked_fraction():
    d = make_drive()
    vo = d["poses"].copy()
    vo[450:, :3, 3] += np.array([0.0, 0.0, 25.0])  # jump at t = 30 s
    track = gps_track_from_speed(d["t"], d["speed"])
    r = evaluate_vo_against_gps(vo, d["t"], track, step_anomaly=detect_step_anomalies(vo, FPS))
    bad = [s for s in r["segments_3s"] if s["vo_jump"]]
    assert len(bad) == 3  # the three 3 s segments that contain t = 30 s
    assert r["tracked_fraction"] == pytest.approx(1.0 - 3.0 / r["seg3s_count"], abs=1e-4)


def test_late_gps_start_window_is_skipped_not_biased():
    d = make_drive()
    keep = d["t"] >= 3.0  # GPS fix arrives 3 s after video start
    track = gps_track_from_speed(d["t"][keep], d["speed"][keep])
    r = evaluate_vo_against_gps(scaled(d["poses"], 4.0), d["t"], track)
    assert all(w["window_s"][0] >= 3.0 for w in r["windows"])
    assert r["scale_gps_cv"] < 0.01


def test_yaw_slope_recovers_focal_error():
    """If VO rotations are 20% too small (focal over-estimated), the slope reports ~0.8."""
    yaw = lambda t: 10.0 if 12.0 <= t < 18.0 else (-8.0 if 42.0 <= t < 48.0 else 0.0)
    d_true = make_drive(yaw_rate_fn=yaw)
    d_vo = make_drive(yaw_rate_fn=lambda t: 0.8 * yaw(t))
    track = gps_track_from_speed(d_true["t"], d_true["speed"], course_fn=heading_course_fn(d_true["t"], d_true["heading_deg"]))
    r = evaluate_vo_against_gps(d_vo["poses"], d_vo["t"], track)
    assert abs(r["yaw_slope"] - 0.8) < 0.03


def test_partial_gps_coverage_does_not_bias_scale():
    d = make_drive()
    keep = d["t"] <= 55.0  # GPS ends 5 s early
    track = gps_track_from_speed(d["t"][keep], d["speed"][keep])
    r = evaluate_vo_against_gps(scaled(d["poses"], 4.0), d["t"], track)
    assert r["scale_gps_cv"] < 0.01
    assert all(w["window_s"][1] <= 55.0 + 1e-6 for w in r["windows"])


def test_step_anomalies():
    d = make_drive()
    assert not detect_step_anomalies(d["poses"], FPS).any()
    p = d["poses"].copy()
    p[400:, :3, 3] += np.array([0.0, 0.0, 30.0])  # teleport between 399 and 400
    a = detect_step_anomalies(p, FPS)
    assert a[399] and a.sum() == 1
    p = d["poses"].copy()
    p[500:, :3, :3] = rot_y(math.radians(15.0)) @ p[500:, :3, :3]  # 15 deg in 1/15 s
    a = detect_step_anomalies(p, FPS)
    assert a[499]


def test_foe_matches_plane_horizon_straight_and_turning():
    pitch = 4.0
    d = make_drive(pitch_deg=pitch, yaw_rate_fn=lambda t: 6.0 if 20 <= t < 30 else 0.0)
    n_cam = d["R_cg"] @ np.array([0.0, -1.0, 0.0])  # ground "up" normal in camera frame
    expected = K[1, 2] - K[1, 1] * math.tan(math.radians(pitch))
    assert abs(plane_horizon_row(n_cam, K) - expected) < 1e-6
    idx = list(range(0, len(d["poses"]) - 20, 15))
    u, v = foe_points(scaled(d["poses"], 9.0), K, idx, k=15)
    ok = np.isfinite(v)
    assert ok.sum() > 0.9 * len(idx)
    for uu, vv in zip(u[ok], v[ok]):
        assert abs(vv - plane_horizon_row(n_cam, K, uu)) < 0.5


def test_vo_triangulated_height_recovers_metric_height():
    rng = np.random.default_rng(0)
    h, s_true = 1.52, 11.0
    d = make_drive(pitch_deg=2.5, height=h)
    T_g = d["T_g"]
    i, j = 300, 304  # ~2.1 m baseline at 8 m/s
    # ground points in G (plane y = h) plus 30% off-plane clutter (vehicles)
    cam_i = T_g[i, :3, 3]
    fwd = np.array([math.sin(math.radians(d["heading_deg"][i])), 0, math.cos(math.radians(d["heading_deg"][i]))])
    right = np.array([fwd[2], 0, -fwd[0]])
    z = rng.uniform(6, 25, 300)
    x = rng.uniform(-3, 3, 300)
    pts_g = cam_i + np.outer(z, fwd) + np.outer(x, right)
    pts_g[:, 1] = h
    clutter = rng.random(300) < 0.3
    pts_g[clutter, 1] = h - rng.uniform(0.4, 1.5, clutter.sum())

    def project(T, P):
        Pc = (np.linalg.inv(T)[:3, :3] @ P.T).T + np.linalg.inv(T)[:3, 3]
        uv = (K @ Pc.T).T
        return uv[:, :2] / uv[:, 2:3]

    pa = project(T_g[i], pts_g) + rng.normal(0, 0.3, (300, 2))
    pb = project(T_g[j], pts_g) + rng.normal(0, 0.3, (300, 2))
    vo = scaled(d["poses"], s_true)
    pts_vo = triangulate_correspondences(pa, pb, vo[i], vo[j], K)
    res = ground_height_from_points(pts_vo * s_true)
    assert res is not None
    assert abs(res["height_m"] - h) < 0.05

    # wrong GPS scale -> proportionally wrong height (so the check has teeth)
    res_bad = ground_height_from_points(pts_vo * s_true * 1.3)
    assert abs(res_bad["height_m"] - 1.3 * h) < 0.08


def test_height_stability_alignment_with_missing_frames():
    t = np.arange(0, 60, 1.0)
    h = np.where(t < 30, 1.40, 1.60)
    keep = np.ones_like(t, dtype=bool)
    keep[[3, 4, 5, 17, 18, 41]] = False  # failed plane fits
    s = height_stability(t[keep].tolist(), h[keep].tolist())
    assert s["rolling_10s_medians_m"] == [1.4, 1.4, 1.4, 1.6, 1.6, 1.6]
    assert s["half_clip_diff_m"] == pytest.approx(0.2, abs=1e-6)
    perm = np.random.default_rng(3).permutation(keep.sum())  # order must not matter
    s2 = height_stability(t[keep][perm].tolist(), h[keep][perm].tolist())
    assert s2["rolling_10s_medians_m"] == s["rolling_10s_medians_m"]
    assert s2["half_clip_diff_m"] == s["half_clip_diff_m"]
    with pytest.raises(AssertionError):
        height_stability([0.0, 1.0], [1.4])


def test_dpvo_crop_height_multiple_of_16():
    assert dpvo_crop_height(544, 0.0) == 544
    assert dpvo_crop_height(544, 0.08) == 496
    for f in np.linspace(0, 0.3, 31):
        h = dpvo_crop_height(544, f)
        assert h % 16 == 0 and h <= 544 * (1 - f) + 1e-9


def test_bottom_band_static_profile_detects_hood():
    rng = np.random.default_rng(1)
    H, W = 136, 240
    hood = rng.integers(0, 255, (H, W)).astype(np.uint8)
    frames = []
    for _ in range(40):
        f = rng.integers(0, 255, (H, W)).astype(np.uint8)
        f[int(H * 0.94):] = hood[int(H * 0.94):]  # static bottom 6%
        frames.append(f)
    prof, _ = bottom_band_static_profile(frames)
    assert prof["0-4%"] > 0.95
    assert 0.3 < prof["4-8%"] < 0.7
    assert prof["8-12%"] < 0.05


def test_gps_time_offset_recovered_and_applied():
    # turn ends right at the window's closing course span, so a 1.35 s heading lag matters
    d = make_drive(speed_fn=lambda t: 7.0 + 4.0 * math.sin(t / 3.0), yaw_rate_fn=lambda t: 9.0 if 33 <= t < 39 else 0.0)
    lag = 1.35
    track = gps_track_from_speed(d["t"] + lag, d["speed"], course_fn=heading_course_fn(d["t"] + lag, d["heading_deg"]))
    vo = scaled(d["poses"], 5.0)
    r = estimate_gps_time_offset(vo, d["t"], track)
    assert r["best_lag_s"] == pytest.approx(lag, abs=0.06)
    assert r["confident"] and r["corr_at_best"] > r["corr_at_zero"]
    bad = evaluate_vo_against_gps(vo, d["t"], track)
    good = evaluate_vo_against_gps(vo, d["t"], track.shifted(r["best_lag_s"]))
    assert good["seg3s_err_median_pct"] < 1.0 < bad["seg3s_err_median_pct"]
    assert abs(good["yaw_slope"] - 1.0) < 0.03 < abs(bad["yaw_slope"] - 1.0)  # lag fix also repairs turn headings


def test_gps_time_offset_not_confident_at_constant_speed():
    d = make_drive(speed_fn=lambda t: 20.0)
    rng = np.random.default_rng(5)
    noisy = d["speed"] + rng.normal(0, 0.3, len(d["speed"]))
    vo = scaled(d["poses"], 5.0)
    steps = np.diff(vo[:, :3, 3], axis=0) * (1.0 + rng.normal(0, 0.02, (len(vo) - 1, 1)))  # VO jitter
    vo[1:, :3, 3] = np.cumsum(steps, axis=0)
    r = estimate_gps_time_offset(vo, d["t"], gps_track_from_speed(d["t"], noisy))
    assert r["best_lag_s"] is not None and r["corr_at_best"] < 0.9  # evaluated, but no timing signal
    assert not r["confident"]


def test_flank_scale_handles_smooth_drift():
    """DPVO-style 4x scale drift over 60 s: a continuous flank scale tracks it, window scale lags."""
    d = make_drive()
    vo = d["poses"].copy()
    steps = np.diff(vo[:, :3, 3], axis=0) * np.exp(-np.log(4.0) * d["t"][:-1, None] / 60.0)
    vo[1:, :3, 3] = np.cumsum(steps, axis=0)
    r = evaluate_vo_against_gps(vo, d["t"], gps_track_from_speed(d["t"], d["speed"]))
    assert r["scale_gps_cv"] > 0.3
    assert r["seg3s_err_flank_median_pct"] < 1.0 < r["seg3s_err_median_pct"]
    assert r["seg3s_err_flank_p90_pct"] < 2.0


def test_road_roi_below_horizon_and_widens():
    hor = 382.0
    m = road_roi_mask(544, 960, K, hor, bottom_row=520)
    rows = np.where(m.any(axis=1))[0]
    assert rows.min() >= hor + 30 and rows.max() < 520
    widths = m.sum(axis=1)
    assert widths[rows.max()] > widths[rows.min()] > 0
    cols = np.where(m[rows.max()])[0]
    assert abs((cols.min() + cols.max()) / 2 - K[0, 2]) <= 1.0  # centred
    # +-3 m at the bottom row on a flat road at 1.4 m
    assert (cols.max() - cols.min()) / 2 == pytest.approx(3.0 * (rows.max() - hor) / 1.4, abs=1.5)


def test_dpvo_crop_rows():
    assert dpvo_crop_rows(544, 0.0, 0.0) == (0, 544)
    top, bot = dpvo_crop_rows(544, 0.3, 0.08)
    assert top == 163 and (bot - top) % 16 == 0 and bot <= 544 * 0.92


def test_ecef_course_north_and_east():
    lat, lon, R = math.radians(17.4), math.radians(78.5), 6378137.0
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.cross(up, east)
    t = np.arange(0, 10.0, 1.0)
    for direction, expected in ((north, 0.0), (east, 90.0), (-north, 180.0)):
        xyz = R * up + np.outer(t * 15.0, direction)
        c = ecef_course_fn(t, xyz)(1.0, 3.0)
        assert abs(((c - expected + 180) % 360) - 180) < 0.5
    track = gps_track_from_positions(t, R * up + np.outer(t * 15.0, east))
    assert track.dist(2.0, 7.0) == pytest.approx(75.0, rel=1e-6)


def _passing_report():
    return {
        "black_border_fraction": 0.0, "moving_gps_windows": 5, "dpvo_tracked_fraction": 0.97,
        "scale_gps_window_cv": 0.08, "gps_window_err_median_pct": 4.0, "seg3s_err_median_pct": 5.0,
        "seg3s_err_flank_median_pct": 3.0, "seg3s_err_flank_p90_pct": 8.0,
        "heading_err_median_deg": 1.5, "heading_err_max_deg": 3.0, "yaw_slope": 0.97, "yaw_signal_deg": 70.0,
        "plane_success_rate": 0.95, "cam_height_m": 1.45, "cam_height_trimmed_std_m": 0.1,
        "cam_height_half_clip_diff_m": 0.03, "cam_height_rolling_10s_std_m": 0.04,
        "height_unidepth_vs_vo_gps_rel_diff": 0.05, "scale_unidepth_vs_gps_rel_diff": 0.04,
        "horizon_foe_vs_plane_px": 6.0, "geocalib_focal_cv": None,
        "usable_seg_count": 40, "usable_fraction": 0.9, "usable_flank_err_median_pct": 3.0,
        "usable_flank_err_p90_pct": 8.0, "usable_heading_err_median_deg": 1.0, "usable_heading_err_p90_deg": 3.0,
    }


def test_gate_evaluator():
    r = _passing_report()
    g = evaluate_geometry_gates(r, GEO)
    assert g["overall"] == "PASS", g
    assert g["checks"]["geocalib_focal_cv"]["status"] == "na"

    r2 = dict(r, usable_flank_err_p90_pct=22.0)
    g2 = evaluate_geometry_gates(r2, GEO)
    assert g2["overall"] == "FAIL" and "usable_flank_err_p90_pct" in g2["required_not_passed"]

    # owner's decision: whole-clip tracking is a warning; labels use only usable segments
    g_seg = evaluate_geometry_gates(dict(r, seg3s_err_flank_p90_pct=40.0, dpvo_tracked_fraction=0.6,
                                         heading_err_max_deg=40.0, usable_fraction=0.4), GEO)
    assert g_seg["overall"] == "PASS"
    assert {"seg3s_flank_err_p90_pct", "dpvo_tracked_fraction", "heading_err_max_deg", "usable_fraction"} <= set(g_seg["warnings"])
    assert evaluate_geometry_gates(dict(r, usable_seg_count=4), GEO)["overall"] == "FAIL"

    # smooth DPVO scale drift alone (METEOR) is reported but does not block when flank error is fine
    g_drift = evaluate_geometry_gates(dict(r, scale_gps_window_cv=0.57, gps_window_err_median_pct=55.0), GEO)
    assert "scale_gps_window_cv" in g_drift["failed"] and not g_drift["required_not_passed"]
    assert g_drift["overall"] == "PASS" and "scale_gps_window_cv" in g_drift["warnings"]

    r3 = dict(r, horizon_foe_vs_plane_px=None)  # required check missing -> FAIL
    g3 = evaluate_geometry_gates(r3, GEO)
    assert g3["overall"] == "FAIL" and "horizon_foe_vs_plane_px" in g3["required_not_passed"]

    r4 = dict(r, yaw_signal_deg=10.0, yaw_slope=0.5)  # too little turning -> NA, not FAIL
    assert evaluate_geometry_gates(r4, GEO)["checks"]["yaw_slope_abs_err"]["status"] == "na"

    r5 = dict(r, cam_height_m=2.4)
    assert "cam_height_max" in evaluate_geometry_gates(r5, GEO)["failed"]


def test_gates_yaml_camera_settings():
    assert GEO["min_cam_height_m"] == 0.9 and GEO["max_cam_height_m"] == 1.8
    cam = GATES["cameras"]["bengaluru"]
    assert 1400 <= cam["effective_focal_px"] <= 1550 and cam["calib_yaml_focal_px"] == pytest.approx(1250.6)


def test_gates_yaml_virtual_camera_consistent():
    vc = GATES["virtual_camera"]
    Kv = build_virtual_K(vc["width"], vc["height"], vc["hfov_deg"])
    assert Kv[0, 0] == pytest.approx(vc["focal_px"], abs=0.05)
    for name in GEO["required_checks"]:
        assert name in evaluate_geometry_gates(_passing_report(), GEO)["checks"]


def test_height_along_normal_robust_to_clutter_and_few_points():
    rng = np.random.default_rng(11)
    h, pitch = 1.21, math.radians(-7.5)  # camera looking up, like both datasets
    R_cg = rot_x(-pitch).T
    n_cam = R_cg @ np.array([0.0, -1.0, 0.0])
    # 14 far-field road points (12-40 m) with 2% depth noise + 5 vehicle points 0.5-1.5 m above road
    z = rng.uniform(12, 40, 14)
    x = rng.uniform(-3, 3, 14)
    road_g = np.stack([x, np.full(14, h), z], 1)
    veh_g = np.stack([rng.uniform(-3, 3, 5), h - rng.uniform(0.5, 1.5, 5), rng.uniform(12, 25, 5)], 1)
    pts = np.concatenate([road_g, veh_g]) @ R_cg.T
    pts *= (1.0 + rng.normal(0, 0.02, (len(pts), 1)))
    res = height_along_normal(pts, n_cam, z_range=(3, 45))
    assert res is not None and abs(res["height_m"] - h) < 0.04
    assert res["inlier_ratio"] < 0.9  # vehicles rejected
    free = ground_height_from_points(pts, z_range=(3, 45))
    assert free is None or abs(free["height_m"] - h) > 0.0  # free RANSAC needs >= 30 points
    assert height_along_normal(pts[:6], n_cam) is None


def test_quaternion_roundtrip():
    rng = np.random.default_rng(2)
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_matrix(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.linalg.det(R) > 0
        assert np.allclose(quat_to_matrix(matrix_to_quat(R)), R, atol=1e-10)


def test_keyframe_interpolation_and_forward_fraction():
    d = make_drive(yaw_rate_fn=lambda t: 10.0 if 20 <= t < 30 else 0.0)
    P = d["poses"]
    kf = np.arange(0, len(P), 6)
    est = interpolate_keyframe_poses(kf.astype(float), P[kf], len(P))
    assert np.allclose(est[kf], P[kf], atol=1e-9)
    pos_err = np.linalg.norm(est[:, :3, 3] - P[:, :3, 3], axis=1)
    # linear interpolation on an arc: chord sagitta L^2 / (8 R), L = 8 m/s * 0.4 s, R = v / omega
    sagitta = (8.0 * 6 / FPS) ** 2 / (8 * 8.0 / math.radians(10.0))
    assert pos_err[: kf[-1]].max() < 1.05 * sagitta
    ang = [np.degrees(np.arccos(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1))) for a, b in zip(est, P)]
    assert max(ang[: kf[-1]]) < 0.01
    assert forward_motion_fraction(P, 15) == 1.0
    assert forward_motion_fraction(np.linalg.inv(P), 15) < 0.1


def _rescale_steps(poses, t, factor_fn):
    vo = poses.copy()
    f = np.array([factor_fn(x) for x in t[:-1]])[:, None]
    vo[1:, :3, 3] = np.cumsum(np.diff(poses[:, :3, 3], axis=0) * f, axis=0)
    return vo


def test_usable_segments_reject_loop_failure_and_stay_honest():
    """METEOR failure mode: VO misses half of a 270 deg loop and its scale collapses 5x in it.
    The flank-only gate must drop the loop, keep the straights, and still count an error that
    only the segment itself shows (it must never select on the segment's own error)."""
    loop = lambda t: 18.0 if 30.0 <= t < 45.0 else 0.0
    truth = make_drive(yaw_rate_fn=loop, speed_fn=lambda t: 10.0)
    vo_d = make_drive(yaw_rate_fn=lambda t: 0.5 * loop(t), speed_fn=lambda t: 10.0)  # VO turns half as much
    factor = lambda t: (0.2 if 33.0 <= t < 45.0 else 1.0) * (1.3 if 10.0 <= t < 13.0 else 1.0)
    vo = scaled(_rescale_steps(vo_d["poses"], vo_d["t"], factor), 5.0)
    track = gps_track_from_speed(truth["t"], truth["speed"], course_fn=heading_course_fn(truth["t"], truth["heading_deg"]))
    r = evaluate_vo_against_gps(vo, truth["t"], track, step_anomaly=detect_step_anomalies(vo, FPS))

    segs = {tuple(s["t"]): s for s in r["segments_3s"]}
    for a in range(29, 46):  # every segment touching the loop is rejected
        assert not segs[(float(a), float(a + 3))]["usable"], (a, segs[(float(a), float(a + 3))])
    for a in (4, 18, 22, 50):  # clean straights are kept
        assert segs[(float(a), float(a + 3))]["usable"], a
    bump = segs[(10.0, 13.0)]  # error only inside the segment: flanks look clean -> usable, error counted
    assert bump["usable"] and bump["err_flank_pct"] > 25.0
    assert 0.4 < r["usable_fraction"] < 0.8
    assert r["usable_flank_err_median_pct"] < 1.0
    assert r["usable_flank_err_p90_pct"] > 5.0  # the honest bump shows up in the tail
    u = [s["err_flank_pct"] for s in r["segments_3s"] if s["usable"]]
    assert r["usable_flank_err_p90_pct"] == pytest.approx(float(np.percentile(u, 90)), abs=0.01)
    assert r["rejected_flank_err_median_pct"] > 20.0
    assert r["usable_heading_err_median_deg"] < 0.5


def test_usable_rotation_check_needs_course():
    d = make_drive()
    r = evaluate_vo_against_gps(scaled(d["poses"], 3.0), d["t"], gps_track_from_speed(d["t"], d["speed"]))
    assert r["usable_seg_count"] == 0  # no GPS course -> rotation unmeasured -> nothing usable
    assert all({"flank_rotation_unmeasured", "no_two_sided_flank"} & set(s["reject"]) for s in r["segments_3s"])


def test_usable_scale_check_alone_catches_scale_collapse():
    """Straight road, correct rotation, VO scale drops 4x at 30 s (DPVO after a hard turn)."""
    d = make_drive(speed_fn=lambda t: 10.0)
    vo = scaled(_rescale_steps(d["poses"], d["t"], lambda t: 0.25 if t >= 30.0 else 1.0), 4.0)
    track = gps_track_from_speed(d["t"], d["speed"], course_fn=heading_course_fn(d["t"], d["heading_deg"]))
    r = evaluate_vo_against_gps(vo, d["t"], track)
    segs = {tuple(s["t"]): s for s in r["segments_3s"]}
    for a in range(27, 31):  # flanks straddle the collapse
        s = segs[(float(a), float(a + 3))]
        assert s["reject"] == ["flank_scale_mismatch"], (a, s)
    assert segs[(10.0, 13.0)]["usable"] and segs[(45.0, 48.0)]["usable"]
    u = [s["err_flank_pct"] for s in r["segments_3s"] if s["usable"]]
    assert r["usable_flank_err_p90_pct"] == pytest.approx(float(np.percentile(u, 90)), abs=0.01)


def test_usable_jump_check_alone_catches_rotation_glitch():
    """A one-frame 25 deg orientation glitch (positions intact) is invisible to scale and chord
    rotation; only the VO step-anomaly flag can reject the segments around it."""
    d = make_drive(speed_fn=lambda t: 10.0)
    vo = scaled(d["poses"], 2.0)
    k = int(20.0 * FPS)
    vo[k, :3, :3] = vo[k, :3, :3] @ rot_y(math.radians(25.0))
    track = gps_track_from_speed(d["t"], d["speed"], course_fn=heading_course_fn(d["t"], d["heading_deg"]))
    r = evaluate_vo_against_gps(vo, d["t"], track, step_anomaly=detect_step_anomalies(vo, FPS))
    segs = {tuple(s["t"]): s for s in r["segments_3s"]}
    assert segs[(18.0, 21.0)]["reject"] == ["vo_jump"]
    assert segs[(14.0, 17.0)]["reject"] == ["vo_jump"]  # glitch inside the right flank
    assert segs[(40.0, 43.0)]["usable"]


def test_usable_heading_metric_reports_slow_yaw_drift():
    """VO drifts 1 deg/s in yaw on a straight road: too slow for the within-flank rotation check
    (segments stay usable) but the honest flank-to-flank heading error must expose it (~6.5 deg)."""
    truth = make_drive(speed_fn=lambda t: 10.0)
    vo_d = make_drive(speed_fn=lambda t: 10.0, yaw_rate_fn=lambda t: 1.0)
    track = gps_track_from_speed(truth["t"], truth["speed"], course_fn=heading_course_fn(truth["t"], truth["heading_deg"]))
    r = evaluate_vo_against_gps(scaled(vo_d["poses"], 2.0), truth["t"], track)
    assert r["usable_fraction"] > 0.8
    assert 5.0 < r["usable_heading_err_median_deg"] < 8.0


def test_gps_fix_arrivals_fixes_stale_stride30_sampling():
    """27-frame fix cadence (seen on METEOR): arrival-frame sampling recovers true distances, stride-30 does not."""
    from p1_metrics import gps_fix_arrivals
    fps, cad = 30.0, 27
    frames = np.arange(1800)
    speed = np.where((frames > 600) & (frames < 900), 0.0, 10.0)        # a 10 s stop mid-clip
    true_pos = np.concatenate([[0.0], np.cumsum(speed[:-1] / fps)])
    fix_frames = frames[frames % cad == 0]
    held = fix_frames[np.searchsorted(fix_frames, frames, side="right") - 1]   # XML repeats the last fix
    xyz = np.stack([true_pos[held], np.zeros(1800), np.zeros(1800)], 1)
    fr, p, cadence = gps_fix_arrivals(frames, xyz)
    assert cadence == cad
    t = fr / fps
    tr = frames / fps
    ts = frames[::30] / fps                                                    # the old reader
    for t0 in np.arange(1.0, 55.0, 3.0):
        truth = np.interp(t0 + 3, tr, true_pos) - np.interp(t0, tr, true_pos)
        new = np.interp(t0 + 3, t, p[:, 0]) - np.interp(t0, t, p[:, 0])
        assert abs(new - truth) <= 0.35 + 1e-9                                  # < 1 frame of travel
    old_err = [abs((np.interp(t0 + 3, ts, xyz[::30, 0]) - np.interp(t0, ts, xyz[::30, 0]))
                   - (np.interp(t0 + 3, tr, true_pos) - np.interp(t0, tr, true_pos))) for t0 in np.arange(1.0, 19.0, 3.0)]
    assert max(old_err) > 3.0                                                   # metres: the bug being fixed
    # the stop stays a stop: samples inside it all sit at the same position
    stop = (fr > 650) & (fr < 880)
    assert stop.sum() >= 7 and np.ptp(p[stop, 0]) < 1e-9


def test_gps_fix_arrivals_keeps_30_frame_clips():
    from p1_metrics import gps_fix_arrivals
    frames = np.arange(0, 1800, 30)
    xyz = np.stack([frames * 0.3, np.zeros(len(frames)), np.zeros(len(frames))], 1)
    fr, p, cadence = gps_fix_arrivals(frames, xyz)
    assert cadence == 30 and np.array_equal(fr, frames)
