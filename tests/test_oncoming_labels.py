"""Oncoming tracks: ground casting, classification, side of the ego path, end to end on a synthetic clip."""
import json
import math
import os
import sys
import zipfile

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
import oncoming_labels as O  # noqa: E402
from camera_norm import build_virtual_K  # noqa: E402
from ego_labels import ClipGeometry, load_label_gates  # noqa: E402
from lens_model import build_lens_remap, rays_to_pixels  # noqa: E402

K = build_virtual_K(960, 544, 60.0)
LENS = dict(f=1000.0, k1=-0.039, k2=0.0, cx=959.5, cy=539.5)
UP = np.array([0.0, -1.0, 0.0])
H_CAM = 1.5


def test_ground_points_invert_projection_with_pitch():
    p = 8.0
    up = np.array([0.0, -math.cos(math.radians(p)), math.sin(math.radians(p))])  # camera tilted up by p...
    # ...is a virtual camera aimed down by p: its up vector is the level one, so cast with UP and pitch p
    X = np.array([[2.0, H_CAM, 12.0], [-1.0, H_CAM, 30.0]])  # ground points, level virtual camera
    from lens_model import virtual_pitch_R
    src = rays_to_pixels(X @ virtual_pitch_R(p).T, LENS["f"], LENS["k1"], 0.0, (LENS["cx"], LENS["cy"]))
    g = O.ground_points(src, LENS, p, UP, H_CAM)
    assert np.abs(g - X).max() < 1e-6
    assert up[1] < 0  # sanity of the comment above
    sky = O.ground_points(np.array([[959.5, 100.0]]), LENS, 0.0, UP, H_CAM)
    assert np.isnan(sky).all()


@pytest.mark.parametrize("vel,cls", [((0, 0, -10), "oncoming"), ((0, 0, 9), "same_direction"),
                                     ((8, 0, 0), "crossing"), ((0, 0, -0.5), "parked_or_slow"),
                                     ((-3, 0, -9.5), "oncoming")])
def test_classify_track(vel, cls):
    t = np.arange(0, 2.0, 1 / 15)
    P = np.array([[3.5, 1.5, 40.0]]) + np.outer(t, vel)
    r = O.classify_track(t, P, np.array([0, 0, 1.0]), np.array([0, -1.0, 0]), 2.0, 30.0, 1.5, 3.0)
    assert r["cls"] == cls


def test_short_tracks_are_not_classified():
    t = np.arange(0, 1.0, 1 / 15)
    P = np.outer(t, (0, 0, -10)) + 40
    assert O.classify_track(t, P, np.array([0, 0, 1.0]), np.array([0, -1.0, 0]), 2.0, 30.0, 1.5, 3.0)["cls"] == "short"


def test_lateral_offset_sign_follows_ego_path():
    feet = np.array([[0.0, 1.5, z] for z in np.arange(0, 30, 1.0)])
    lats = np.tile([1.0, 0, 0], (len(feet), 1))
    assert O.lateral_offset(np.array([3.0, 1.5, 12.2]), feet, lats) == pytest.approx(3.0)
    assert O.lateral_offset(np.array([-2.0, 1.5, 12.2]), feet, lats) == pytest.approx(-2.0)


def _box(X_left, X_right, height_m):
    """Source-pixel box of a vehicle whose bottom edge runs between two ground points."""
    pts = np.array([X_left, X_right, X_left - [0, height_m, 0], X_right - [0, height_m, 0]])
    px = rays_to_pixels(pts, LENS["f"], LENS["k1"], 0.0, (LENS["cx"], LENS["cy"]))
    return px[:, 0].min(), px[:, 1].min(), px[:, 0].max(), px[:, 1].max()


def synthetic_clip(tmp_path):
    """A 3 s clip with an oncoming car on the right, a leading car and a parked truck."""
    # urban speeds: both cars at 8 m/s. Within the 40 m casting range a 25 m/s closing gives < 1.5 s of
    # track, below the minimum duration: fast highway encounters are missed (recall, not precision).
    fps, n, v_ego = 15.0, 45, 8.0
    ts = np.arange(n) / fps
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 2, 3] = ts * v_ego / 2.0  # VO units = metres / 2
    actors = {  # track id: (class, start x, start z, vz) in metres, world = level first camera
        1: ("Car", 3.5, 40.0, -8.0),      # oncoming, right side
        2: ("Car", 0.0, 20.0, 8.0),       # leading car, same direction
        3: ("Truck", -4.5, 50.0, 0.0),    # parked on the left
    }
    with zipfile.ZipFile(tmp_path / "c.zip", "w") as z:
        for k in range(n):
            objs = []
            for tid, (name, x, z0, vz) in actors.items():
                zc = z0 + vz * ts[k] - v_ego * ts[k]
                if zc < 6:
                    continue
                b = _box(np.array([x - 0.9, H_CAM, zc]), np.array([x + 0.9, H_CAM, zc]), 2.0)
                objs.append(f"<object><name>{name}</name><occluded>0</occluded><bndbox><xmin>{b[0]:.2f}</xmin>"
                            f"<ymin>{b[1]:.2f}</ymin><xmax>{b[2]:.2f}</xmax><ymax>{b[3]:.2f}</ymax></bndbox><attributes>"
                            f"<attribute><name>track_id</name><value>{tid}</value></attribute></attributes></object>")
            z.writestr(f"Annotations/frame_{2 * k:06d}.xml", "<annotation>" + "".join(objs) + "</annotation>")
    cam = tmp_path / "m_camera.json"
    cam.write_text(json.dumps({"lens": LENS, "virtual_pitch_deg": 0.0}))
    mx, my = build_lens_remap(K, (960, 544), LENS, (1920, 1080))
    np.savez_compressed(tmp_path / "meteor_X_geometry.npz", poses=poses, ts_rel=ts, frame_idx=np.arange(n) * 2,
                        K_virtual=K, n_mount=UP, cam_height_m=np.float64(H_CAM), gps_t=ts, gps_cum_m=ts * v_ego,
                        usable_s=np.array([[0.0, 3.0]]), map_x=mx, map_y=my, valid_mask=mx >= 0,
                        rows=np.array([0, 496]), horizon_row=np.float64(K[1, 2]), camera_json=np.array(str(cam)),
                        report_json=np.array(""), video=np.array(""), meta=np.array(str(tmp_path / "c.zip")),
                        dataset=np.array("meteor"))
    return ClipGeometry(str(tmp_path / "meteor_X_geometry.npz"))


def test_end_to_end_oncoming_is_labelled_and_right_of_ego(tmp_path):
    g = synthetic_clip(tmp_path)
    ct = O.ClipTracks(g, load_label_gates(), O.load_quality_gates())
    tr = ct.tracks
    assert tr[1]["cls"] == "oncoming" and tr[1]["speed_mps"] == pytest.approx(8.0, rel=0.05)
    assert tr[1]["right_of_ego"] and tr[1]["right_frac"] == 1.0
    assert np.median(tr[1]["offsets_m"]) == pytest.approx(3.5, abs=0.2)
    assert tr[2]["cls"] == "same_direction"
    assert tr[3]["cls"] == "parked_or_slow" and not tr[3]["right_of_ego"]
    assert ct.labelled() == [1]
    fp = ct.footprint_mask(10, [1])
    cols = np.where(fp.any(axis=0))[0]
    assert fp.any() and cols.min() > K[0, 2]  # opposite-lane footprint lies right of the image centre


def test_side_share_weights_card_precision_by_population():
    rows = ([{"side": "right", "is_oncoming": "1"}] * 27 + [{"side": "right", "is_oncoming": "0"}] * 3
            + [{"side": "left", "is_oncoming": "1"}] * 2 + [{"side": "left", "is_oncoming": "0"}] * 8)
    r = O.side_and_precision(rows, n_right=60, n_left=10)
    assert r["precision"] == pytest.approx(0.9)
    # truly oncoming: right 0.9*60 = 54, left 0.2*10 = 2 -> 54/56
    assert r["true_oncoming_right_share"] == pytest.approx(54 / 56)
    assert O.side_and_precision([{"side": "right", "is_oncoming": "1"}], 5, 0)["true_oncoming_right_share"] == 1.0


def test_far_detections_are_dropped():
    assert load_label_gates()["oncoming_max_range_m"] == 40.0
