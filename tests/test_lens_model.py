"""Fixed METEOR lens: projection, plumb-line valley and rotation scale (synthetic fisheye scenes)."""
import math
import os
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "labelling"))
from camera_norm import build_virtual_K  # noqa: E402
from lens_model import (  # noqa: E402
    build_lens_remap, edge_chains, fit_lens_valley, kb_is_valid, kb_theta, lens_on_valley,
    pixels_to_bearings, rays_to_pixels,
)
from lens_scale import clip_foe_row, clip_yaw_steps, clip_yaw_track, pair_yaw_deg, yaw_slope_vs_gps  # noqa: E402
from p1_metrics import gps_track_from_positions  # noqa: E402

W, H = 1920, 1080
C = ((W - 1) / 2.0, (H - 1) / 2.0)
TRUE = dict(f=900.0, k1=-0.04, k2=0.0, cx=C[0], cy=C[1])


def kb(lens):
    return lens["f"], lens["k1"], lens.get("k2", 0.0)


# --------------------------------------------------------------------------- #
# Synthetic scenes
# --------------------------------------------------------------------------- #
def street_segments(rng):
    segs = []
    for z0 in np.arange(4, 60, 3.0):
        for x in (-7 + rng.normal(0, .5), 7 + rng.normal(0, .5)):
            segs.append(((x, 1.4, z0), (x, 1.4 - rng.uniform(3, 9), z0)))
    for x, y in ((-7, 1.4), (7, 1.4), (-3.5, 1.4), (3.5, 1.4), (-7, -2.5), (7, -3.5), (-7, -6), (7, -5)):
        segs.append(((x, y, 3), (x, y, 80)))
    for z in np.arange(6, 40, 6.0):
        for side in (-1, 1):
            y = -rng.uniform(1, 6)
            segs.append(((side * 7, y, z), (side * 7, y, z + 2.5)))
            segs.append(((side * 4, y - 3, z), (side * 9, y - 3, z)))
    return segs


def render_street(lens, rng, distract=25):
    img = cv2.GaussianBlur(rng.normal(110, 12, (H, W)), (0, 0), 3).clip(0, 255).astype(np.uint8)
    c = (lens["cx"], lens["cy"])
    for a, b in street_segments(rng):
        t = np.linspace(0, 1, 400)[:, None]
        P = np.array(a) * (1 - t) + np.array(b) * t
        uv = rays_to_pixels(P[P[:, 2] > 0.3], *kb(lens), c)
        ok = (uv[:, 0] > -50) & (uv[:, 0] < W + 50) & (uv[:, 1] > -50) & (uv[:, 1] < H + 50)
        if ok.sum() >= 2:
            cv2.polylines(img, [np.round(uv[ok] * 4).astype(np.int32)], False, int(rng.uniform(190, 250)), 3,
                          cv2.LINE_AA, shift=2)
    for _ in range(distract):  # genuinely curved distractors (wheels, foliage)
        centre = (int(rng.uniform(100, W - 100)), int(rng.uniform(100, H - 250)))
        axes = (int(rng.uniform(30, 160)), int(rng.uniform(30, 160)))
        cv2.ellipse(img, centre, axes, rng.uniform(0, 180), 0, rng.uniform(90, 360), int(rng.uniform(0, 60)), 3, cv2.LINE_AA)
    return img


def street_chains(lens, n_frames=5):
    rng = np.random.default_rng(0)
    valid = np.zeros((H, W), bool)
    valid[8:H - 216, 8:W - 8] = True
    return np.concatenate([edge_chains(render_street(lens, rng), valid) for _ in range(n_frames)])


def same_shape(f_a):
    """k1 that keeps tan(theta) a pure scale of TRUE at focal f_a (a point on the true valley)."""
    r = np.linspace(50, 900, 30)
    tt = np.tan(kb_theta(r, TRUE["f"], TRUE["k1"]))
    k1 = min(np.linspace(-0.3, 0.3, 601), key=lambda k: np.std(np.tan(kb_theta(r, f_a, k)) / tt))
    return dict(f=f_a, k1=float(k1), k2=0.0, cx=C[0], cy=C[1])


def drive(T=22.0, fps=5.0, v=8.0):
    t = np.arange(0, T + 1e-9, 1 / fps)
    rate = np.zeros_like(t)  # deg/s, compass sense (right turn positive)
    rate[(t > 5) & (t < 9)] = 30 / 4
    rate[(t > 14) & (t < 19)] = -45 / 5
    yaw = np.concatenate([[0], np.cumsum(rate[:-1] * np.diff(t))])
    e = np.concatenate([[0], np.cumsum(v * np.sin(np.deg2rad(yaw[:-1])) * np.diff(t))])
    n = np.concatenate([[0], np.cumsum(v * np.cos(np.deg2rad(yaw[:-1])) * np.diff(t))])
    return t, yaw, e, n


def render_dots(poses, seed=0, pitch_up_deg=0.0):
    """Fisheye (TRUE lens) frames of a 3D dot field; poses = [(yaw_deg, east, north)]; the camera
    is tilted up by ``pitch_up_deg`` (the horizon then sits below the image centre)."""
    rng = np.random.default_rng(seed)
    N = 6000
    P = np.stack([rng.uniform(-90, 130, N), rng.uniform(-8, 1.4, N), rng.uniform(-60, 200, N)], 1)
    P[: N // 3, 1] = 1.4
    inten, rad = rng.uniform(150, 255, N), rng.integers(2, 5, N)
    bg = cv2.GaussianBlur(rng.normal(100, 10, (H, W)), (0, 0), 2).clip(0, 255).astype(np.uint8)
    frames = []
    for yaw, e, n in poses:
        a = math.radians(yaw)
        d = P - np.array([e, 0.0, n])
        cam = np.stack([d[:, 0] * math.cos(a) - d[:, 2] * math.sin(a), d[:, 1],
                        d[:, 0] * math.sin(a) + d[:, 2] * math.cos(a)], 1)
        if pitch_up_deg:
            p = math.radians(pitch_up_deg)
            cam = np.stack([cam[:, 0], cam[:, 1] * math.cos(p) + cam[:, 2] * math.sin(p),
                            -cam[:, 1] * math.sin(p) + cam[:, 2] * math.cos(p)], 1)
        ok = (cam[:, 2] > 1.0) & (np.linalg.norm(cam, axis=1) < 150)
        uv = rays_to_pixels(cam[ok], *kb(TRUE), C)
        img = bg.copy()
        for (x, y), inten_k, r in zip(uv, inten[ok], rad[ok]):
            if 0 <= x < W and 0 <= y < H:
                cv2.circle(img, (int(round(x)), int(round(y))), int(r), int(inten_k), -1, cv2.LINE_AA)
        frames.append(img)
    return frames


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #
def test_projection_round_trip_and_valid_range():
    rng = np.random.default_rng(1)
    px = np.stack([rng.uniform(0, W, 500), rng.uniform(0, H, 500)], 1)
    rays = pixels_to_bearings(px, *kb(TRUE), C)
    assert np.allclose(np.linalg.norm(rays, axis=1), 1.0)
    assert np.abs(rays_to_pixels(rays, *kb(TRUE), C) - px).max() < 1e-6
    assert kb_is_valid(900, -0.04, 0.0, 1101.0)
    assert not kb_is_valid(900, -0.40, 0.0, 1101.0)   # r(theta) folds back before the image corner


def test_remap_matches_opencv_fisheye():
    Kv = build_virtual_K(960, 544, 60.0)
    mx, my = build_lens_remap(Kv, (960, 544), TRUE)
    K = np.array([[TRUE["f"], 0, C[0]], [0, TRUE["f"], C[1]], [0, 0, 1]], dtype=np.float64)
    D = np.array([TRUE["k1"], 0.0, 0.0, 0.0])
    ox, oy = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), Kv, (960, 544), cv2.CV_32FC1)
    assert max(np.abs(mx - ox).max(), np.abs(my - oy).max()) < 0.05


def test_lens_on_valley_refuses_extrapolation():
    shape = {"valley_f": [700.0, 900.0, 1100.0], "valley_k1": [0.0, -0.04, -0.1], "cx": C[0], "cy": C[1]}
    assert lens_on_valley(shape, 800.0)["k1"] == pytest.approx(-0.02)
    with pytest.raises(ValueError):
        lens_on_valley(shape, 1200.0)


# --------------------------------------------------------------------------- #
# Shape: straight lines pin the lens up to scale
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lens", [TRUE, dict(TRUE, cx=C[0] + 15.0, cy=C[1] - 12.0), dict(TRUE, f=1200.0, k1=0.0)])
def test_valley_recovers_lens_shape(lens):
    v = fit_lens_valley(street_chains(lens), C, float(np.hypot(W, H) / 2))
    assert v["valley_f"][0] <= lens["f"] <= v["valley_f"][-1]
    on = lens_on_valley(v, lens["f"])
    assert on["k1"] == pytest.approx(lens["k1"], abs=0.01)
    # anywhere on the valley the view is the true one up to a near-uniform scale
    r = np.linspace(50, 900, 10)
    for f_a in (lens["f"] * 0.9, lens["f"] * 1.1):
        o = lens_on_valley(v, f_a)
        q = np.tan(kb_theta(r, o["f"], o["k1"])) / np.tan(kb_theta(r, *kb(lens)))
        assert q.max() / q.min() - 1.0 < 0.04
        assert np.median(q) == pytest.approx(lens["f"] / f_a, rel=0.03)


def test_valley_needs_straight_edges():
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.normal(110, 12, (H, W)), (0, 0), 3).clip(0, 255).astype(np.uint8)
    for _ in range(60):
        cv2.circle(img, (int(rng.uniform(150, W - 150)), int(rng.uniform(150, H - 300))), int(rng.uniform(40, 120)), 230, 3)
    with pytest.raises(ValueError):
        fit_lens_valley(edge_chains(img), C, float(np.hypot(W, H) / 2))


# --------------------------------------------------------------------------- #
# Scale: image yaw vs GPS course
# --------------------------------------------------------------------------- #
def test_pair_yaw_sign_right_turn_positive():
    frames = render_dots([(0.0, 0.0, 0.0), (1.5, 0.3, 1.6), (3.0, 0.6, 3.2)])
    Kv = build_virtual_K(960, 544, 60.0)
    mx, my = build_lens_remap(Kv, (960, 544), TRUE, (W, H))
    gv = [cv2.remap(f, mx, my, cv2.INTER_LINEAR) for f in frames]
    yaw, n_in = pair_yaw_deg(gv, Kv, None)
    assert n_in >= 40
    assert yaw == pytest.approx(3.0, abs=0.3)


def test_yaw_slope_matches_filtered_gps_and_finds_lag():
    """Signal-level check: image yaw = 1.1 x heading, GPS 1 Hz with a 3 s late clock."""
    t, yaw, e, n = drive(T=40.0)
    lag = 3.0
    tg = np.arange(0, 41, 1.0)
    eg, ng = np.interp(tg - lag, t, e), np.interp(tg - lag, t, n)

    def course(a, b):
        if a < tg[0] or b > tg[-1]:
            return None
        de = np.interp(b, tg, eg) - np.interp(a, tg, eg)
        dn = np.interp(b, tg, ng) - np.interp(a, tg, ng)
        return None if math.hypot(de, dn) < 1 else math.degrees(math.atan2(de, dn))

    track = gps_track_from_positions(tg, np.stack([eg, ng, 0 * eg], 1), course_fn=course)
    r = yaw_slope_vs_gps(t, 1.1 * yaw, track)
    assert r["lag_s"] == pytest.approx(lag, abs=0.25)
    assert r["slope"] == pytest.approx(1.1, rel=0.02)
    assert r["n_turn_windows"] >= 6


def test_scale_recovers_focal_from_wrong_start():
    t, yaw, e, n = drive()
    frames = render_dots(list(zip(yaw, e, n)))
    lag = 2.0
    tg = np.arange(0, 23, 1.0)
    eg, ng = np.interp(tg - lag, t, e), np.interp(tg - lag, t, n)

    def course(a, b):
        if a < tg[0] or b > tg[-1]:
            return None
        de = np.interp(b, tg, eg) - np.interp(a, tg, eg)
        dn = np.interp(b, tg, ng) - np.interp(a, tg, ng)
        return None if math.hypot(de, dn) < 1 else math.degrees(math.atan2(de, dn))

    track = gps_track_from_positions(tg, np.stack([eg, ng, 0 * eg], 1), course_fn=course)
    Kv = build_virtual_K(960, 544, 60.0)
    for f_a in (1000.0, 820.0):
        mx, my = build_lens_remap(Kv, (960, 544), same_shape(f_a), (W, H))
        gv = [cv2.remap(f, mx, my, cv2.INTER_LINEAR) for f in frames]
        te, steps, _ = clip_yaw_steps(gv, t, Kv, None, stride=5)
        r = yaw_slope_vs_gps(*clip_yaw_track(te, steps), track)
        assert r["lag_s"] == pytest.approx(lag, abs=0.5)
        assert r["slope"] * f_a == pytest.approx(TRUE["f"], rel=0.03)


# --------------------------------------------------------------------------- #
# Virtual pitch (camera mounted tilted up)
# --------------------------------------------------------------------------- #
def test_virtual_pitch_moves_axis_and_masks_overlay_rows():
    Kv = build_virtual_K(960, 544, 60.0)
    mx, my = build_lens_remap(Kv, (960, 544), TRUE, (W, H), pitch_deg=10.0, src_max_row=1030.0)
    cy_v = (544 - 1) / 2.0
    # the virtual principal point looks 10 deg below the source axis
    y_src = float(my[int(round(cy_v)), 480])
    assert y_src == pytest.approx(C[1] + kb_radius_at(math.radians(10.0)), abs=1.0)
    assert (my[-1] == -1).any() or my[-1].max() <= 1030.0
    assert my[my >= 0].max() <= 1030.0


def kb_radius_at(theta):
    return TRUE["f"] * (theta + TRUE["k1"] * theta ** 3)


def test_foe_row_recovers_mount_pitch_and_pitch_recentres_it():
    Kv = build_virtual_K(960, 544, 60.0)
    poses = [(0.0, 0.0, 1.6 * i) for i in range(16)]   # straight drive, 8 m/s at 5 fps
    frames = render_dots(poses, pitch_up_deg=8.0)
    mx, my = build_lens_remap(Kv, (960, 544), TRUE, (W, H))
    gv = [cv2.remap(f, mx, my, cv2.INTER_LINEAR) for f in frames]
    row, n = clip_foe_row(gv, Kv, None, stride=5)
    assert n >= 2
    pitch = math.degrees(math.atan((row - Kv[1, 2]) / Kv[1, 1]))
    assert pitch == pytest.approx(8.0, abs=0.7)
    mx, my = build_lens_remap(Kv, (960, 544), TRUE, (W, H), pitch_deg=pitch)
    gv = [cv2.remap(f, mx, my, cv2.INTER_LINEAR) for f in frames]
    row2, _ = clip_foe_row(gv, Kv, None, stride=5)
    assert row2 == pytest.approx(Kv[1, 2], abs=12.0)
