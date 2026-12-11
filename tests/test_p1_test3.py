"""P1 Test 3: hand-label corridor geometry, scorer, frame draw, Bengaluru chunking, training/eval smoke run."""
import csv
import json
import math
import os
import random
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
for d in ("labelling", "training", "eval"):
    sys.path.insert(0, os.path.join(ROOT, d))
import bengaluru_chunks as BC  # noqa: E402
import ego_labels as E  # noqa: E402
import hand_label_ego as HL  # noqa: E402
import p1_learnability as PL  # noqa: E402
import p1_test3_frames as TF  # noqa: E402
from camera_norm import build_virtual_K  # noqa: E402

K = build_virtual_K(960, 544, 60.0)
H, W = 544, 960
UP = np.array([0.0, -1.0, 0.0])
CAM_H = 1.5


def px_at(x_m, z_m, h=CAM_H):
    return (K[0, 2] + K[0, 0] * x_m / z_m, K[1, 2] + K[1, 1] * h / z_m)


# ------------------------------------------------------------------ hand-label tool geometry
def test_ground_point_inverts_projection_and_rejects_sky():
    p = HL.ground_point(K, UP, CAM_H, px_at(1.0, 12.0))
    assert p == pytest.approx([1.0, CAM_H, 12.0], abs=1e-6)
    assert HL.ground_point(K, UP, CAM_H, (480, 100)) is None  # above the horizon (row 272)


def test_corridor_has_vehicle_width_at_depth():
    clicks = [HL.ground_point(K, UP, CAM_H, px_at(0.0, z)) for z in (8.0, 20.0, 35.0)]
    m = HL.corridor_mask((H, W), K, UP, CAM_H, clicks, 1.8)
    z = 15.0
    v = int(round(px_at(0, z)[1]))
    cols = np.where(m[v])[0]
    zr = CAM_H * K[1, 1] / (v - K[1, 2])  # exact depth of that row
    assert len(cols) == pytest.approx(1.8 * K[0, 0] / zr, abs=3)
    assert cols.mean() == pytest.approx(K[0, 2], abs=2)


def test_corridor_matches_auto_label_strip_on_the_same_path():
    # the auto-label path of a right-turning drive, re-entered as clicks, gives the same strip
    from test_ego_labels import drive
    poses, ts = drive(yaw_deg_per_frame=0.6)
    left, right = E.footprint_edges(poses, ts, 0, scale=2.0, n_up=UP, height_m=CAM_H, width_m=1.8, horizon_s=3.0)
    auto = E.strip_mask((H, W), K, left, right)
    centre = 0.5 * (left + right)
    clicks = [HL.ground_point(K, UP, CAM_H, tuple(E.project(K, c[None])[0])) for c in centre[3::6]]
    hand = HL.corridor_mask((H, W), K, UP, CAM_H, [c for c in clicks if c is not None], 1.8)
    iou = (auto & hand).sum() / (auto | hand).sum()
    assert iou > 0.9


def test_todo_respects_order_quota_and_skips():
    order = [{"order": str(k), "name": f"f{k}", "condition": "day" if k % 4 else "night"} for k in range(1, 13)]
    done = {"f1": {"status": "skipped"}, "f2": {"status": "labelled"}}
    q = HL.todo(order, done, n_day=3, n_night=1)
    assert [r["name"] for r in q] == ["f3", "f4", "f5"]  # f1 skipped -> next day frames in order; night f4


# ------------------------------------------------------------------ scorer
def test_ground_depth_rows():
    d = PL.ground_depth(K, UP, CAM_H, (H, W))
    v = int(round(px_at(0, 10.0)[1]))
    assert d[v, 480] == pytest.approx(CAM_H * K[1, 1] / (v - K[1, 2]), rel=1e-6)
    assert np.isinf(d[100, 480])


def test_score_pools_frames_and_applies_gates():
    lg = {"min_cross_city_ego_iou": 0.5, "min_area_ratio": 0.5, "max_area_ratio": 2.0,
          "max_sky_positive_fraction": 0.01, "test_frames_day": 1, "test_frames_night": 1}
    fr = [{"inter": 60, "union": 100, "pred_px": 80, "hand_px": 80, "sky_pos": 0, "sky_px": 1000, "iou": 0.6},
          {"inter": 20, "union": 60, "pred_px": 30, "hand_px": 50, "sky_pos": 5, "sky_px": 1000, "iou": 0.33}]
    r = PL.score(fr, lg)
    assert r["ego_iou"] == pytest.approx(80 / 160)
    assert r["area_ratio"] == pytest.approx(110 / 130)
    assert r["sky_pos_frac"] == pytest.approx(5 / 2000)
    assert r["pass"]
    fr[0]["sky_pos"] = 50
    assert not PL.score(fr, lg)["checks"]["sky_positives"]
    assert not PL.score(fr[:1], lg)["checks"]["frame_count"]


def test_frame_masks_band_and_ignore():
    lg = {"eval_min_depth_m": 3.0, "eval_max_depth_m": 30.0}
    obst = np.zeros((H, W), bool)
    obst[320:340, 400:500] = True  # rows ~21 m ahead
    z = {"valid": np.ones((H, W), bool), "obstacle": obst, "hood": np.zeros((H, W), bool), "rows": np.array([0, 520]),
         "K": K, "n_up": UP, "h": CAM_H, "horizon": E.horizon_rows(UP, K, W)}
    band, sky = PL.frame_masks(z, lg)
    v30, v3 = px_at(0, 30.0)[1], px_at(0, 3.0)[1]
    rows = np.where(band[:, 200])[0]
    assert rows.min() == pytest.approx(v30, abs=1.5) and rows.max() <= min(v3, 519)
    assert not band[330, 450] and band[330, 300]
    assert sky[:272].all() and not sky[273:].any()


# ------------------------------------------------------------------ frame draw
def test_draw_order_quota_per_clip_and_determinism():
    rng = random.Random(1)
    cands = {f"c{k}": [(i, "night" if (k < 3 and i % 2) else "day") for i in range(10)] for k in range(12)}
    o1 = TF.draw_order(cands, n_day=5, n_night=2, per_clip=2, seed=3)
    o2 = TF.draw_order(cands, n_day=5, n_night=2, per_clip=2, seed=3)
    assert o1 == o2
    assert sum(c == "day" for _, _, c in o1) == 10 and sum(c == "night" for _, _, c in o1) == 4
    per = {}
    for c, _, _ in o1:
        per[c] = per.get(c, 0) + 1
    assert max(per.values()) <= 2
    assert len(set((c, i) for c, i, _ in o1)) == len(o1)
    _ = rng


# ------------------------------------------------------------------ Bengaluru chunks
def test_chunk_starts_and_csv_slice():
    assert BC.chunk_starts(185.0, 60.0) == [0.0, 60.0, 120.0]
    t0 = 1_652_937_972_000
    rows = [{"Timestamp": str(t0 + k * 50), "Latitude": "12.9" if k > 3 else "0.0", "Longitude": "77.6", "speed": "5"}
            for k in range(4000)][::-1]  # unsorted; the first 4 rows by time are invalid
    part = BC.slice_csv(rows, 60.0, 60.0)
    first_valid = t0 + 4 * 50
    assert (float(part[0]["Timestamp"]) - first_valid) / 1000.0 == pytest.approx(60.0, abs=0.05)
    assert (float(part[-1]["Timestamp"]) - first_valid) / 1000.0 <= 130.0 + 1e-9


def test_recording_of_chunk():
    assert E.recording_of("1652937970859_c03") == "1652937970859"
    assert E.recording_of("REC_2020_10_10_21_58_21_F") == "REC_2020_10_10_21_58_21_F"


# ------------------------------------------------------------------ training pieces
def test_boundary_split_and_augment_keep_label_values():
    import train_p1 as T
    lab = np.zeros((H, W), np.uint8)
    lab[300:500, 400:560] = 1
    lab[:50] = 255
    b = T.boundary_gt(lab)
    assert b[300, 480] == 1 and b[400, 480] == 0 and b[:50].sum() == 0
    img = np.full((H, W, 3), 120, np.uint8)
    _, la = T.augment(img, lab, random.Random(0))
    assert set(np.unique(la)) <= {0, 1, 255}
    rows = [{"name": f"n{k}", "clip": f"1652_c{k:02d}"} for k in range(10)] + [{"name": "m", "clip": "REC_X"}]
    tr, va = T.split_rows(rows, 5)
    assert {r["clip"] for r in va} == {"1652_c04", "1652_c09"} and len(tr) == 9


def _synthetic_set(root, n=6):
    os.makedirs(os.path.join(root, "images"))
    os.makedirs(os.path.join(root, "labels"))
    rows = []
    left = [np.array([-0.9, CAM_H, z]) for z in np.linspace(3, 30, 20)]
    right = [np.array([0.9, CAM_H, z]) for z in np.linspace(3, 30, 20)]
    m = E.strip_mask((H, W), K, np.array(left), np.array(right))
    for k in range(n):
        img = np.full((H, W, 3), 90, np.uint8)
        img[m] = (60, 60, 60)
        lab = np.zeros((H, W), np.uint8)
        lab[m] = 1
        lab[520:] = 255
        name = f"bengaluru_1652_c{k:02d}_{k:06d}"
        cv2.imwrite(os.path.join(root, "images", name + ".jpg"), img)
        cv2.imwrite(os.path.join(root, "labels", name + ".png"), lab)
        rows.append({"name": name, "dataset": "bengaluru", "clip": f"1652_c{k:02d}", "recording": "1652", "frame": k,
                     "t_s": k, "condition": "day", "height_m": CAM_H, "ego_px": int(m.sum()), "raw_px": int(m.sum()),
                     "raw_on_obstacle_frac": 0.0, "hor_row_left": 272.0, "hor_row_right": 272.0})
    with open(os.path.join(root, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return m


def test_train_and_score_smoke(tmp_path, monkeypatch):
    import torch
    import train_p1 as T
    from p1_model import build_model
    data, out, frames = str(tmp_path / "data"), str(tmp_path / "run"), str(tmp_path / "frames")
    m = _synthetic_set(data)
    fake = str(tmp_path / "imagenet.pth")
    torch.save({"state_dict": build_model().state_dict()}, fake)
    monkeypatch.setattr(sys, "argv", ["train_p1.py", "--data", data, "--pretrained", fake, "--out", out, "--epochs", "1",
                                      "--batch", "2", "--workers", "0", "--max-steps", "1", "--size", "384x224"])
    T.main()
    assert os.path.exists(os.path.join(out, "final.pt"))
    row = next(csv.DictReader(open(os.path.join(out, "metrics.csv"))))
    assert 0.0 <= float(row["val_iou"]) <= 1.0
    # scorer end to end on one synthetic test frame with a hand label equal to the auto strip
    os.makedirs(os.path.join(frames, "hand"))
    n = "001_REC_X_000010"
    cv2.imwrite(os.path.join(frames, n + ".jpg"), cv2.imread(os.path.join(data, "images", os.listdir(os.path.join(data, "images"))[0])))
    np.savez(os.path.join(frames, n + ".npz"), K=K, n_up=UP, h=np.float64(CAM_H), valid=np.ones((H, W), bool),
             obstacle=np.zeros((H, W), bool), hood=np.zeros((H, W), bool), rows=np.array([0, 520]),
             horizon=E.horizon_rows(UP, K, W))
    cv2.imwrite(os.path.join(frames, "hand", n + ".png"), m.astype(np.uint8))
    json.dump({n: {"status": "labelled", "condition": "day", "clicks": []}}, open(os.path.join(frames, "hand", "log.json"), "w"))
    with open(os.path.join(frames, "order.csv"), "w", newline="") as fh:
        fh.write("order,name,condition\n1," + n + ",day\n")
    monkeypatch.setattr(sys, "argv", ["p1_learnability.py", "--model", os.path.join(out, "final.pt"), "--frames", frames,
                                      "--out", str(tmp_path / "eval")])
    PL.main()
    res = json.load(open(tmp_path / "eval" / "result.json"))
    assert res["frames"] == 1 and not res["checks"]["frame_count"] and 0.0 <= res["ego_iou"] <= 1.0
    _ = math


def _fake_clip(tmp_path, name="bengaluru_1652_c00"):
    from test_ego_labels import drive
    poses, ts = drive(n=90, step=0.5)  # 15 fps, 0.5 VO units per frame
    vid = str(tmp_path / f"{name}.avi")
    vw = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
    for k in range(90):
        f = np.full((H, W, 3), 100, np.uint8)
        cv2.putText(f, str(k), (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        vw.write(f)
    vw.release()
    mx, my = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cam = str(tmp_path / f"{name}_camera.json")
    json.dump({"lens": None, "virtual_pitch_deg": 0.0}, open(cam, "w"))
    rep = str(tmp_path / f"{name}_report.json")
    json.dump({"height_unidepth_vs_vo_gps_rel_diff": 0.05}, open(rep, "w"))
    gps_t = np.arange(0, 7, 0.5)
    np.savez(str(tmp_path / f"{name}_geometry.npz"), poses=poses, ts_rel=ts, frame_idx=np.arange(90), K_virtual=K,
             n_mount=UP, cam_height_m=np.float64(1.0), gps_t=gps_t, gps_cum_m=gps_t * 15.0,  # 1 VO unit = 2 m
             usable_s=np.array([[0.0, 6.0]]), map_x=mx, map_y=my, valid_mask=np.ones((H, W), bool),
             rows=np.array([0, 520]), horizon_row=np.float64(272), camera_json=np.array(cam), report_json=np.array(rep),
             video=np.array(vid), meta=np.array(""), dataset=np.array("bengaluru"))
    return str(tmp_path / f"{name}_geometry.npz")


def test_build_writes_labels_with_detector_ignore_and_recording_height(tmp_path, monkeypatch):
    import argparse
    p0 = _fake_clip(tmp_path, "bengaluru_1652_c00")
    p1 = _fake_clip(tmp_path, "bengaluru_1652_c01")
    z = dict(np.load(p1))
    z["cam_height_m"] = np.float64(1.2)
    np.savez(p1, **z)
    monkeypatch.setattr(E, "accept_clip", lambda g, rep: (True, []))
    box = (440.0, 300.0, 520.0, 340.0)
    monkeypatch.setattr(E, "YoloRoadUsers", lambda w, c: (lambda frame: [("car", box)]))
    out = str(tmp_path / "set")
    E.cmd_build(argparse.Namespace(geometry=[p0, p1], out=out, stride=3, detector="x", det_conf=0.25, seed=0))
    rows = list(csv.DictReader(open(os.path.join(out, "manifest.csv"))))
    n_lab = len(E.ClipGeometry(p0).labellable(30.0, 10.0))  # 15 m/s: 30 m in 2 s
    assert n_lab > 40 and len(rows) == 2 * len(range(0, n_lab, 3))
    assert {r["height_m"] for r in rows} == {"1.1"}  # one recording -> median of 1.0 and 1.2
    lab = cv2.imread(os.path.join(out, "labels", rows[0]["name"] + ".png"), cv2.IMREAD_UNCHANGED)
    assert (lab[310:330, 450:510] == 255).all() and (lab == 1).sum() > 1000 and (lab[:272] != 1).all()
    img = cv2.imread(os.path.join(out, "images", rows[5]["name"] + ".jpg"))
    assert img.shape == (H, W, 3) and os.path.exists(os.path.join(out, "sheet.jpg"))
    assert float(rows[0]["hor_row_left"]) == pytest.approx(272.0)


def test_recording_rule_rejects_out_of_range_height_or_disagreeing_sources():
    assert E.recording_ok("bengaluru", [0.84, 0.87, 0.99], [0.04, None, 0.2])[0]
    assert E.recording_ok("bengaluru", [1.36, 1.42, 1.49], [0.14, 0.1, 0.18])[0]  # higher mount, drive 3
    assert not E.recording_ok("bengaluru", [2.1, 2.2], [0.05, 0.05])[0]
    assert not E.recording_ok("bengaluru", [1.0, 1.0], [0.3, 0.2])[0]
    assert not E.recording_ok("bengaluru", [1.0], [None])[0]  # no height-source evidence at all
    assert E.recording_ok("meteor", [5.0], [None])[0]  # METEOR is judged per clip by Plan C


def test_scorer_takes_first_labelled_per_condition_in_draw_order():
    order = [{"order": str(k), "name": f"f{k}", "condition": "day" if k % 3 else "night"} for k in range(1, 10)]
    log = {f"f{k}": {"status": "labelled"} for k in range(1, 10)}
    log["f1"] = {"status": "skipped"}
    assert PL.first_labelled(order, log, 2, 1) == ["f2", "f4", "f3"]


def _build_with_uphill(tmp_path, monkeypatch, uphill_every):
    import argparse
    p0 = _fake_clip(tmp_path, "bengaluru_1652_c00")
    monkeypatch.setattr(E, "accept_clip", lambda g, rep: (True, []))
    monkeypatch.setattr(E, "recording_ok", lambda d, h, x: (True, ""))
    monkeypatch.setattr(E, "YoloRoadUsers", lambda w, c: (lambda frame: []))
    real = E.ClipGeometry.label

    def label(self, i, *args, **kw):
        lab = real(self, i, *args, **kw)
        if lab is not None and i % uphill_every == 0:
            lab = dict(lab, above_horizon_px=12)  # path climbs above the local road plane
        return lab
    monkeypatch.setattr(E.ClipGeometry, "label", label)
    out = str(tmp_path / "set")
    E.cmd_build(argparse.Namespace(geometry=[p0], out=out, stride=3, detector="x", det_conf=0.25, seed=0))
    return list(csv.DictReader(open(os.path.join(out, "manifest.csv")))), p0


def test_build_skips_frames_whose_path_rises_above_the_horizon(tmp_path, monkeypatch):
    rows, p0 = _build_with_uphill(tmp_path, monkeypatch, 27)  # about 1 in 9 sampled frames
    idx = E.ClipGeometry(p0).labellable(30.0, 10.0)[::3]
    assert len(rows) == sum(i % 27 != 0 for i in idx) and len(rows) < len(idx)


def test_build_stops_when_path_above_horizon_is_too_common_to_be_hills(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="pose or plane bug"):
        _build_with_uphill(tmp_path, monkeypatch, 3)  # every sampled frame


def test_chunk_ok_rejects_empty_broken_and_short_videos(tmp_path):
    import subprocess
    import bengaluru_chunks as BC
    good, short = str(tmp_path / "g.mp4"), str(tmp_path / "s.mp4")
    for path, t in ((good, 3), (short, 1)):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10",
                        "-t", str(t), "-c:v", "libx264", path], check=True)
    empty, stub = tmp_path / "e.mp4", tmp_path / "b.mp4"
    empty.write_bytes(b"")
    stub.write_bytes(open(good, "rb").read()[:262])
    assert BC.chunk_ok(good, 3.0)
    assert not BC.chunk_ok(short, 3.0) and not BC.chunk_ok(str(empty), 3.0)
    assert not BC.chunk_ok(str(stub), 3.0) and not BC.chunk_ok(str(tmp_path / "missing.mp4"), 3.0)


def test_meteor_train_clips_never_share_a_session_with_test_clips():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
    import p1_meteor_train_clips as MT
    c = lambda d, hms: f"REC_2020_10_{d}_{hms}_F"  # noqa: E731
    # session A: 10:00-10:40 in steps of 10 min, holds a test clip; session B: 2 h later; C: next day
    a = [c("10", f"10_{m:02d}_00") for m in (0, 10, 20, 30, 40)]
    b = [c("10", f"12_{m:02d}_00") for m in (0, 5, 10)]
    cc = [c("11", f"09_{m:02d}_00") for m in (0, 20)]
    test = [c("10", "10_45_00")]  # within 30 min of A's last clip -> A is excluded
    picked, free, excluded = MT.pick(a + b + cc, test, 10, 2, 30.0, 0)
    assert set(picked) <= set(b + cc) and len(picked) == 4  # 2 per free session
    assert len(free) == 2 and len(excluded) == 1 and set(a) <= set(excluded[0])
    # a test clip in the gap between two groups joins them into one excluded session
    bridge = [c("10", "11_10_00"), c("10", "11_35_00")]
    _, _, ex2 = MT.pick(a + bridge + b, [c("10", "11_10_00")], 10, 2, 30.0, 0)
    assert set(bridge[1:]) <= set(ex2[0])
    assert MT.pick(a + b + cc, test, 10, 2, 30.0, 0)[0] == picked  # seeded


def _uv(p):
    q = K @ p
    return [float(q[0] / q[2]), float(q[1] / q[2])]


def test_tolerance_forgives_small_side_offsets_only():
    h = 1.6
    z = {"K": K, "n_up": UP, "h": np.float64(h), "valid": np.ones((H, W), np.uint8)}
    path = [np.array([0.0, h, d]) for d in (5.0, 12.0, 20.0, 28.0)]
    clicks = [_uv(p) for p in path]
    hand = HL.corridor_mask((H, W), K, UP, h, path, 1.8).astype(bool)
    band = PL.ground_depth(K, UP, h, (H, W)) <= 30.0
    tolb = PL.tolerance_band(z, clicks, 1.8, 0.3) & ~hand

    def ious(dx):
        pred = HL.corridor_mask((H, W), K, UP, h, [p + np.array([dx, 0, 0]) for p in path], 1.8).astype(bool)
        i = (pred & hand & band).sum()
        return i / ((pred | hand) & band & ~tolb).sum(), i / ((pred | hand) & band).sum()
    tol02, strict02 = ious(0.2)
    tol10, strict10 = ious(1.0)
    assert strict02 < 0.85 and tol02 > 0.85  # 0.2 m off: inside the 0.3 m band, nearly forgiven
    assert tol10 < 0.5 and tol10 - strict10 < 0.15  # 1 m off: still a fail
    assert not PL.tolerance_band(z, clicks, 1.8, 0.0).any()  # test3 rule: no tolerance
    lg = PL.load_gates()
    assert PL.set_rules(lg, "test3") == (15, 5, 0.0) and PL.set_rules(lg, "eval")[2] == 0.3



def test_night_topup_takes_clips_near_night_drives_only():
    import p1_eval_night_clips as NC
    c = lambda hms: f"REC_2020_09_08_{hms}_F"  # noqa: E731
    elig = [c("05_40_00"), c("05_55_00"), c("06_10_00"), c("07_30_00"), c("05_58_00")]
    out = NC.near_night(elig, [c("05_57_01")], have={c("05_58_00")}, banned={c("06_10_00")},
                        window_min=20, n=10, seed=0)
    assert out == [c("05_40_00"), c("05_55_00")]  # 07_30 too far, 05_58 has geometry, 06_10 trained on
    assert len(NC.near_night(elig, [c("05_57_01")], set(), set(), 200, 2, 0)) == 2


def test_scorer_combines_day_and_night_folders_in_order(tmp_path):
    for k, (d, cond) in enumerate((("day", "day"), ("night", "night"))):
        f = tmp_path / d
        (f / "hand").mkdir(parents=True)
        (f / "order.csv").write_text("order,name,clip,condition\n" + "".join(
            f"{i},{d}{i},c,{cond}\n" for i in (1, 2, 3)))
        (f / "hand" / "log.json").write_text(json.dumps({f"{d}{i}": {"status": "labelled", "condition": cond}
                                                          for i in (2, 3)}))
    order, log, where = PL.combine_sets([str(tmp_path / "day"), str(tmp_path / "night")])
    assert PL.first_labelled(order, log, 1, 2) == ["day2", "night2", "night3"]
    assert where["night3"] == str(tmp_path / "night")


def test_car_start_marker_is_straight_ahead_and_visible():
    u, v = HL.car_start_px(K, UP, 1.6, 500.0)
    assert abs(u - K[0, 2]) < 1 and v < 496
    p = HL.ground_point(K, UP, 1.6, (u, v))
    assert abs(p[0]) < 0.01 and 1.0 <= p[2] <= 15.0  # on the car's centre line, a few metres ahead
