"""Ego footprint geometry, METEOR box mapping and audit sampling (synthetic)."""
import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
import ego_labels as E  # noqa: E402
from camera_norm import build_virtual_K  # noqa: E402
from lens_model import build_lens_remap  # noqa: E402

K = build_virtual_K(960, 544, 60.0)
H, W = 544, 960
UP = np.array([0.0, -1.0, 0.0])  # level camera: y points down, so "up" is -y


def drive(n=60, fps=15.0, step=0.5, yaw_deg_per_frame=0.0):
    """camera-to-world poses in VO units (step per frame), turning right by yaw per frame."""
    poses, pos, yaw = [], np.zeros(3), 0.0
    for _ in range(n):
        a = math.radians(yaw)
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pos
        poses.append(T)
        pos = pos + step * R[:, 2]
        yaw += yaw_deg_per_frame
    return np.array(poses), np.arange(n) / fps


def test_straight_strip_width_and_centre_match_pinhole_geometry():
    poses, ts = drive()
    left, right = E.footprint_edges(poses, ts, 0, scale=2.0, n_up=UP, height_m=1.5, width_m=1.8, horizon_s=3.0)
    m = E.strip_mask((H, W), K, left, right)
    z = 10.0
    v = int(round(K[1, 2] + K[1, 1] * 1.5 / z))
    cols = np.where(m[v])[0]
    assert len(cols) == pytest.approx(K[0, 0] * 1.8 / z, abs=3)
    assert cols.mean() == pytest.approx(K[0, 2], abs=1.5)
    assert not m[: int(K[1, 2])].any()                      # nothing above the horizon of a level camera
    assert m[-1].any()                                       # runs off the bottom of the image


def test_right_turn_bends_strip_right_and_scale_sets_length():
    poses, ts = drive(yaw_deg_per_frame=0.6)
    left, right = E.footprint_edges(poses, ts, 0, 2.0, UP, 1.5, 1.8, 3.0)
    m = E.strip_mask((H, W), K, left, right)
    rows = np.where(m.any(axis=1))[0]
    far = np.where(m[rows.min() + 2])[0]
    assert far.mean() > K[0, 2] + 20
    # half the scale -> half the metric path -> the strip stops lower in the image (nearer)
    l2, r2 = E.footprint_edges(poses, ts, 0, 1.0, UP, 1.5, 1.8, 3.0)
    assert np.where(E.strip_mask((H, W), K, l2, r2).any(axis=1))[0].min() > rows.min() + 5


def test_pitched_camera_keeps_strip_below_its_plane_horizon():
    p = math.radians(8.0)  # camera tilted up 8 deg: world up in camera coords is (0, -cos p, +sin p)
    up = np.array([0.0, -math.cos(p), math.sin(p)])
    Rc = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])
    base, ts = drive()
    poses = np.array([np.block([[T[:3, :3] @ Rc.T, T[:3, 3:]], [np.zeros((1, 3)), np.ones((1, 1))]]) for T in base])
    left, right = E.footprint_edges(poses, ts, 0, 2.0, up, 1.5, 1.8, 3.0)
    m = E.strip_mask((H, W), K, left, right)
    hor = E.horizon_rows(up, K, W)
    assert hor[480] == pytest.approx(K[1, 2] + K[1, 1] * math.tan(p), abs=0.5)
    assert not (m & (np.arange(H)[:, None] < hor[None, :])).any()
    assert m.any()


def test_src_to_virtual_inverts_the_lens_remap():
    lens = dict(f=1000.0, k1=-0.039, k2=0.0, cx=959.5, cy=539.5)
    mx, my = build_lens_remap(K, (W, H), lens, (1920, 1080), pitch_deg=8.0)
    rng = np.random.default_rng(0)
    uv = np.stack([rng.integers(0, W, 200), rng.integers(0, H, 200)], 1)
    src = np.stack([mx[uv[:, 1], uv[:, 0]], my[uv[:, 1], uv[:, 0]]], 1).astype(float)
    ok = (src >= 0).all(axis=1)
    back = E.src_to_virtual(src[ok], lens, 8.0, K)
    assert np.abs(back - uv[ok]).max() < 0.05


def test_box_polygon_covers_mapped_box_centre():
    lens = dict(f=1000.0, k1=-0.039, k2=0.0, cx=959.5, cy=539.5)
    poly = E.box_polygon((900, 500, 1000, 600), lens, 0.0, K)
    c = E.src_to_virtual(np.array([[950.0, 550.0]]), lens, 0.0, K)[0]
    import cv2
    assert cv2.pointPolygonTest(poly, (float(c[0]), float(c[1])), False) > 0


def test_box_regex_reads_objects(tmp_path):
    import zipfile
    xml = (b"<annotation><object><name>Car</name><occluded>0</occluded><bndbox><xmin>1.5</xmin><ymin>2</ymin>"
           b"<xmax>30</xmax><ymax>40.25</ymax><x-axis>1</x-axis></bndbox></object><object><name>EgoVehicle</name>"
           b"<occluded>0</occluded><bndbox><xmin>0.0</xmin><ymin>896.82</ymin><xmax>1920.0</xmax><ymax>1080.0</ymax>"
           b"</bndbox></object></annotation>")
    p = tmp_path / "c.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("Annotations/frame_000007.xml", xml)
    b = E.MeteorBoxes(str(p))
    assert b.frame(7) == [("Car", (1.5, 2.0, 30.0, 40.25)), ("EgoVehicle", (0.0, 896.82, 1920.0, 1080.0))]
    assert b.frame(8) == []
    # 2020 zips nest the folder under the clip name
    q = tmp_path / "d.zip"
    with zipfile.ZipFile(q, "w") as z:
        z.writestr("REC_X_F/Annotations/frame_000007.xml", xml)
    assert E.MeteorBoxes(str(q)).frame(7)[0][0] == "Car"


def test_intervals_and_audit_sampling_spacing():
    m = E.merge_intervals(np.array([[0, 3], [1, 4], [6, 9]]))
    assert m == [(0.0, 4.0), (6.0, 9.0)]
    assert E.inside(m, 0.5, 3.5) and not E.inside(m, 3.5, 6.5)

    class G:
        def __init__(self, n):
            self.ts = np.arange(n) / 15.0
        def labellable(self, *a):
            return list(range(len(self.ts)))
    picks = E.draw_audit([G(300), G(300)], 20, 0, 30.0, 10.0)
    assert len(picks) == 20 and {c for c, _ in picks} == {0, 1}
    for c in (0, 1):
        t = sorted(i / 15.0 for cc, i in picks if cc == c)
        assert min(np.diff(t)) >= 1.0 - 1e-9


def test_clip_geometry_end_to_end_labels(tmp_path):
    poses, ts = drive(n=90)
    cam = tmp_path / "x_camera.json"
    cam.write_text(json.dumps({"source": "test"}))
    npz = tmp_path / "bengaluru_test_geometry.npz"
    np.savez_compressed(npz, poses=poses, ts_rel=ts, frame_idx=np.arange(90) * 2, K_virtual=K, n_mount=UP,
                        cam_height_m=np.float64(1.5), gps_t=ts, gps_cum_m=ts * 15.0,  # 1 m per frame = 2x VO
                        usable_s=np.array([[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]), map_x=np.zeros((H, W), np.float32),
                        map_y=np.zeros((H, W), np.float32), valid_mask=np.ones((H, W), bool), rows=np.array([0, 496]),
                        horizon_row=np.float64(K[1, 2]), camera_json=np.array(str(cam)), report_json=np.array(""),
                        video=np.array(""), meta=np.array(""), dataset=np.array("bengaluru"))
    g = E.ClipGeometry(str(npz))
    assert g.ok()
    # 15 m/s: 30 m takes 2 s; usable [0, 5] s -> poses with t <= 3 s are labellable
    assert g.path_end(0, 30.0, 10.0) == pytest.approx(2.0, abs=1e-6)
    assert g.path_end(0, 30.0, 1.5) is None  # not reached within the time limit
    lab_frames = g.labellable(30.0, 10.0)
    assert lab_frames[0] == 0 and g.ts[lab_frames[-1]] <= 3.0 + 1e-9 and g.ts[lab_frames[-1]] >= 3.0 - 1 / 15
    assert g.scale(0, 2.0) == pytest.approx(2.0, rel=0.02)
    lab = g.label(0, 1.8, 30.0, 10.0)
    assert lab["ego_px"] > 0 and lab["above_horizon_px"] == 0
    assert (lab["label"][496:] == E.IGNORE).all()


def test_score_skips_frames_without_ego_pixels(tmp_path, capsys):
    import argparse
    import csv as _csv
    cols = ["id", "condition", "ego_px", "above_horizon_px", "on_road", "on_vehicle"]
    rows = [{"id": i, "condition": "day", "ego_px": 5000, "above_horizon_px": 0, "on_road": 1, "on_vehicle": 0}
            for i in range(1, 20)]
    rows.append({"id": 20, "condition": "day", "ego_px": 0, "above_horizon_px": 0, "on_road": "", "on_vehicle": ""})
    p = tmp_path / "audit.csv"
    with open(p, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    E.cmd_score(argparse.Namespace(csv=str(p)))
    out = capsys.readouterr().out
    assert "ids ['20']" in out and "19/19" in out and "PASS" in out


def test_path_end_waits_for_distance_when_slow_or_stopped(tmp_path):
    poses, ts = drive(n=150)
    cam = tmp_path / "x_camera.json"
    cam.write_text(json.dumps({"source": "test"}))
    # 0-2 s stopped, then 5 m/s: 30 m from t=0 is reached at 8 s
    gps_t = np.arange(0, 10.01, 0.5)
    gps_cum = np.clip(gps_t - 2.0, 0, None) * 5.0
    npz = tmp_path / "bengaluru_slow_geometry.npz"
    np.savez_compressed(npz, poses=poses, ts_rel=ts, frame_idx=np.arange(150), K_virtual=K, n_mount=UP,
                        cam_height_m=np.float64(1.5), gps_t=gps_t, gps_cum_m=gps_cum, usable_s=np.array([[0.0, 9.9]]),
                        map_x=np.zeros((H, W), np.float32), map_y=np.zeros((H, W), np.float32),
                        valid_mask=np.ones((H, W), bool), rows=np.array([0, 496]), horizon_row=np.float64(K[1, 2]),
                        camera_json=np.array(str(cam)), report_json=np.array(""), video=np.array(""), meta=np.array(""),
                        dataset=np.array("bengaluru"))
    g = E.ClipGeometry(str(npz))
    assert g.path_end(0, 30.0, 10.0) == pytest.approx(8.0, abs=1e-6)
    assert g.path_end(0, 30.0, 7.0) is None
    assert g.path_end(int(4.0 * 15), 30.0, 10.0) is None  # 4 s + 6 s = 10 s > clip end (9.93 s)


def test_recordings_meteor_sessions_and_bengaluru_drives():
    from ego_labels import recordings
    clips = ["1652937970859_c03", "1652937970859_c04", "REC_2020_10_10_22_00_00_F", "REC_2020_10_10_22_20_00_F",
             "REC_2020_10_11_09_00_00_F"]
    r = recordings(clips, 30.0)
    assert r["1652937970859_c04"] == "1652937970859"
    assert r["REC_2020_10_10_22_20_00_F"] == r["REC_2020_10_10_22_00_00_F"] == "REC_2020_10_10_22_00_00_F"
    assert r["REC_2020_10_11_09_00_00_F"] == "REC_2020_10_11_09_00_00_F"
    assert recordings(clips, None)["REC_2020_10_10_22_20_00_F"] == "REC_2020_10_10_22_20_00_F"
