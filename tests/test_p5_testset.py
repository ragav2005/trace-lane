"""P5: remote split-archive reads, batch extraction, held-out clips and session references."""
import http.server
import json
import os
import threading
import zipfile

import numpy as np
import pytest

from test_p1_test3 import _fake_clip  # noqa: I001  (sets up sys.path for labelling/)
import extract_meteor_split as X  # noqa: E402
import p5_testset as P  # noqa: E402


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Static files with single-range support (what the Hugging Face CDN answers)."""

    def log_message(self, *a):
        pass

    def send_head(self):
        path = self.translate_path(self.path)
        data = open(path, "rb").read()
        rng = self.headers.get("Range")
        if rng:
            a, b = rng.split("=")[1].split("-")
            a, b = int(a), min(int(b), len(data) - 1)
            self.send_response(206)
            body = data[a:b + 1]
        else:
            self.send_response(200)
            body = data
        self.send_header("Content-Length", str(len(body if self.command == "GET" else data)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)
        return None


def _split_archive(tmp_path, clips):
    srcs = {}
    with zipfile.ZipFile(tmp_path / "all.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for c in clips:
            srcs[c] = os.urandom(250_000)
            z.writestr(f"METEOR_Dataset/Raw Videos/{c}.MP4", srcs[c])
    data = (tmp_path / "all.zip").read_bytes()
    k = len(data) // 3 + 1
    for j in range(3):
        (tmp_path / f"chunk_a{'abc'[j]}").write_bytes(data[j * k:(j + 1) * k])
    return srcs


def test_remote_split_archive_extracts_by_range_reads(tmp_path):
    clips = ["REC_2020_10_10_23_00_00_F", "REC_2020_10_10_23_01_00_F"]
    srcs = _split_archive(tmp_path, clips)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), lambda *a, **k: _RangeHandler(*a, directory=str(tmp_path), **k))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}/"
        f = X.HttpRangeFile(base + "chunk_ab", block=1000)
        assert f.size == (tmp_path / "chunk_ab").stat().st_size
        f.seek(10)
        assert f.read(5000) == (tmp_path / "chunk_ab").read_bytes()[10:5010]
        raw = tmp_path / "raw"
        res = X.extract_clips([base + c for c in ("chunk_aa", "chunk_ab", "chunk_ac")],
                              clips + ["REC_1999_01_01_00_00_00_F"], str(raw), log=lambda m: None)
    finally:
        srv.shutdown()
    assert res == {clips[0]: "unpacked", clips[1]: "unpacked", "REC_1999_01_01_00_00_00_F": "not_in_archive"}
    assert all((raw / f"{c}.MP4").read_bytes() == srcs[c] for c in clips) and not list(raw.glob("*.part"))
    # already on disk: nothing is read again
    assert X.extract_clips(["/nonexistent"], clips, str(raw)) == {c: "on_disk" for c in clips}


def test_heldout_clips_need_video_and_annotations(tmp_path):
    inv = tmp_path / "inv.csv"
    inv.write_text("dataset,clip,holdout,error,xml_frames\n"
                   "meteor,REC_A,True,,1800\nmeteor,REC_B,True,moov atom not found,1800\n"
                   "meteor,REC_C,True,,\nmeteor,REC_D,False,,1800\nbengaluru,X,True,,1800\n")
    assert P.heldout_clips(str(inv)) == ["REC_A"]


def test_session_refs_use_the_accepted_clip_nearest_the_session_median(tmp_path, monkeypatch):
    geo = tmp_path / "geo"
    geo.mkdir()
    for c, h, ok in (("REC_2020_10_10_22_00_00_F", 1.50, True), ("REC_2020_10_10_22_10_00_F", 1.62, True),
                     ("REC_2020_10_10_22_20_00_F", 1.58, True), ("REC_2020_10_10_22_05_00_F", 1.10, False)):
        (geo / f"meteor_{c}_geometry.npz").write_bytes(b"")
        json.dump({"cam_height_m": h, "ok": ok}, open(geo / f"meteor_{c}_p1_geometry_report.json", "w"))
    monkeypatch.setattr("p3_geometry.accepted", lambda rep: (rep["ok"], []))
    held = ["REC_2020_10_10_22_15_00_F", "REC_2020_10_10_22_30_00_F", "REC_2020_10_12_08_00_00_F"]
    refs = P.session_refs(held, [str(geo / "*_geometry.npz")], 30.0)
    assert set(refs) == set(held[:2])                     # the last clip's session has no accepted geometry
    ref, h = refs[held[0]]
    assert h == pytest.approx(1.58) and ref.endswith("REC_2020_10_10_22_20_00_F_geometry.npz")


def test_session_view_renders_a_clip_through_the_reference_geometry(tmp_path):
    ref = _fake_clip(tmp_path, "meteor_REC_2020_10_10_22_00_00_F")
    raw = tmp_path / "raw"
    raw.mkdir()
    os.link(str(np.load(ref)["video"]), raw / "REC_2020_10_10_22_15_00_F.MP4")
    g = P.session_view("REC_2020_10_10_22_15_00_F", ref, 1.4, raw_dir=str(raw), xml_dir=str(tmp_path))
    assert g.clip == "REC_2020_10_10_22_15_00_F" and g.h == 1.4 and g.boxes is None
    assert len(g.frame_idx) == 90 and g.ts[30] == pytest.approx(1.0)
    assert g.read_frame(10).shape == (g.H, g.W, 3) and g.ref_clip == "REC_2020_10_10_22_00_00_F"


# --------------------------------------------------------------------------- #
# draw, labels, agreement, lockbox
# --------------------------------------------------------------------------- #
import csv  # noqa: E402
import random  # noqa: E402

import cv2  # noqa: E402

import hand_label_p5 as HL  # noqa: E402


def test_split_blocks_never_shares_a_clip_and_gives_small_conditions_a_val_clip():
    day = [f"REC_2020_10_10_22_{m:02d}_00_F" for m in range(50)]
    dusk = [f"REC_2020_10_11_18_{m:02d}_00_F" for m in range(5)]
    sp = P.split_blocks({"day": day, "dusk": dusk}, 5, 0.2, 0)
    assert set(sp) == set(day) | set(dusk)
    assert sum(sp[c] == "val" for c in day) == 10                      # 2 of 10 blocks of 5
    assert sum(sp[c] == "val" for c in dusk) == 1                      # blocks of 1 clip
    vals = sorted(c for c in day if sp[c] == "val")
    assert all(vals[k:k + 5] == day[day.index(vals[k]):day.index(vals[k]) + 5] for k in (0, 5))  # whole blocks
    assert sp == P.split_blocks({"day": day, "dusk": dusk}, 5, 0.2, 0)


def test_candidates_keep_away_from_earlier_frames_and_need_a_future_view():
    assert P.candidates(20.0, 5.0, 2.0, [], 10.0) == [1.0, 6.0, 11.0, 16.0]
    assert P.candidates(20.0, 5.0, 2.0, [8.0], 10.0) == []              # 1..16 are all within 10 s of 8
    assert P.candidates(60.0, 5.0, 2.0, [8.0], 10.0)[0] == 21.0


def test_order_stratum_takes_turns_caps_clips_and_mixes_oncoming():
    cands = {f"c{k}": [(float(t), t % 10 == 0) for t in range(0, 60, 5)] for k in range(20)}
    got = P.order_stratum(cands, 30, 2, 0.35, random.Random(0))
    assert len(got) == 30 and max(sum(c == x for c, _, _ in got) for x in cands) <= 2
    share = sum(f for _, _, f in got) / len(got)
    assert 0.3 <= share <= 0.4
    assert len(P.order_stratum({"a": [(1.0, False)]}, 5, 2, 0.35, random.Random(0))) == 1


def test_encode_decode_and_todo_quotas():
    road = np.zeros((4, 4), bool)
    road[2:] = True
    ego = np.zeros((4, 4), bool)
    ego[3, 1:3] = True
    d = HL.decode(HL.encode(road, ego, ~road))
    assert d["road"].all() and (d["ego"] == ego).all() and (d["opposite"] == ~road).all()  # opposite is road too
    order = [{"order": str(k), "name": f"f{k}", "condition": "night" if k % 3 == 0 else "day"} for k in range(1, 10)]
    done = {"f1": {"status": "skipped"}, "f2": {"status": "labelled"}}
    assert [r["name"] for r in HL.todo(order, done, {"day": 3, "night": 1})] == ["f3", "f4", "f5"]


def _frame(d, name, road, ego, opp):
    H, W = 40, 60
    z = dict(valid=np.ones((H, W), bool), obstacle=np.zeros((H, W), bool), hood=np.zeros((H, W), bool),
             rows=np.array([0, 36]))
    np.savez(os.path.join(d, name + ".npz"), **z)
    cv2.imwrite(os.path.join(d, name + ".jpg"), np.zeros((H, W, 3), np.uint8))
    return HL.encode(road, ego, opp)


def test_agreement_scores_each_layer_over_unignored_pixels(tmp_path):
    d = str(tmp_path / "test")
    for sub in ("hand", "hand_repeat"):
        os.makedirs(os.path.join(d, sub))
    H, W = 40, 60
    road = np.zeros((H, W), bool)
    road[20:] = True
    ego = np.zeros((H, W), bool)
    ego[25:, 25:35] = True
    road2 = road.copy()
    road2[20:22] = False                                                # repeat misses two rows
    logs = ({}, {})
    for k in range(3):
        n = f"test_{k:03d}_REC_X_000000"
        a = _frame(d, n, road, ego, np.zeros((H, W), bool))
        b = HL.encode(road2, ego, np.zeros((H, W), bool))
        cv2.imwrite(os.path.join(d, "hand", n + ".png"), a)
        cv2.imwrite(os.path.join(d, "hand_repeat", n + ".png"), b)
        for lg in logs:
            lg[n] = {"status": "labelled", "condition": "day", "oncoming": False}
    json.dump(logs[0], open(os.path.join(d, "hand", "log.json"), "w"))
    json.dump(logs[1], open(os.path.join(d, "hand_repeat", "log.json"), "w"))
    r = P.agreement(d)
    # rows 20..35 scored (36+ cropped): 16 rows vs 14 rows
    assert r["road"]["mean_iou"] == pytest.approx(14 / 16, abs=1e-3) and r["road"]["result"] == "PASS"
    assert r["ego"]["mean_iou"] == 1.0 and r["opposite"]["result"] == "NA" and r["result"] == "FAIL"


def test_lockbox_hashes_and_moves_only_a_complete_test_set(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "load_gates", lambda: {"p5_hand_labels": {"quotas": {"test": {"day": 1}}}})
    src = tmp_path / "p5_test"
    (src / "hand").mkdir(parents=True)
    (src / "a.jpg").write_bytes(b"img")
    (src / "order.csv").write_text("order,name,condition\n1,a,day\n2,b,day\n")   # b: not yet seen
    json.dump({"a": {"status": "skipped", "reason": "x", "condition": "day"}}, open(src / "hand" / "log.json", "w"))
    args = types_ns(prefix=str(tmp_path / "p5_"), lockbox=str(tmp_path / "lockbox"), hashes=str(tmp_path / "h.json"))
    with pytest.raises(SystemExit):
        P.cmd_lockbox(args)                                             # nothing labelled yet
    json.dump({"a": {"status": "labelled", "condition": "day", "oncoming": True}}, open(src / "hand" / "log.json", "w"))
    P.cmd_lockbox(args)
    h = json.load(open(tmp_path / "h.json"))
    assert not src.exists() and (tmp_path / "lockbox" / "p5_test" / "a.jpg").exists()
    assert h["files"] == 3 and set(h["sha256"]) == {"a.jpg", "order.csv", os.path.join("hand", "log.json")}


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def test_draw_end_to_end_on_a_fake_heldout_clip(tmp_path, monkeypatch):
    ref = _fake_clip(tmp_path, "meteor_REC_2020_10_10_22_00_00_F")
    json.dump({"cam_height_m": 1.4}, open(str(ref).replace("_geometry.npz", "_p1_geometry_report.json"), "w"))
    monkeypatch.setattr("p3_geometry.accepted", lambda rep: (True, []))
    raw = tmp_path / "raw"
    raw.mkdir()
    clips = [f"REC_2020_10_10_22_{m:02d}_00_F" for m in range(5, 15)]
    for c in clips:
        os.link(str(np.load(ref)["video"]), raw / f"{c}.MP4")           # 90 frames = 3 s each
    inv = tmp_path / "inv.csv"
    with open(inv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "clip", "holdout", "error", "xml_frames", "duration_s"])
        for c in clips:
            w.writerow(["meteor", c, "True", "", "90", "3.0"])
    cond = tmp_path / "cond.csv"
    with open(cond, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "dataset", "clip", "set", "brightness_tag", "condition"])
        for k, c in enumerate(clips):
            w.writerow([k, "meteor", c, "heldout", "day", "day"])
    cfg = {"quotas": {"val": {"day": 1}, "test": {"day": 2}}, "frame_step_s": 5.0, "future_s": 1.0,
           "exclude_gap_s": 10.0, "per_clip": 2, "val_block_clips": 5, "val_block_share": 0.2, "reserve": 2,
           "seed": 5, "oncoming_share_in_order": 0.35}
    real = P.load_gates()
    monkeypatch.setattr(P, "load_gates", lambda: {**real, "p5_hand_labels": cfg})
    a = types_ns(inventory=str(inv), conditions=str(cond), geometry=[str(ref)], raw_dir=str(raw),
                 xml_dir=str(tmp_path), exclude_order=[], out_prefix=str(tmp_path / "p5_"), workers=1)
    P.cmd_draw(a)
    val = list(csv.DictReader(open(tmp_path / "p5_val" / "order.csv")))
    test = list(csv.DictReader(open(tmp_path / "p5_test" / "order.csv")))
    assert len(val) == 2 and len(test) == 4                             # reserve x quota
    assert not {r["clip"] for r in val} & {r["clip"] for r in test}
    z = np.load(tmp_path / "p5_test" / (test[0]["name"] + ".npz"))
    assert float(z["h"]) == pytest.approx(1.4) and (tmp_path / "p5_test" / (test[0]["name"] + "_future.jpg")).exists()
    with pytest.raises(SystemExit):
        P.cmd_draw(a)                                                   # the draw is fixed once made


def test_label_status_counts_an_exhausted_condition_as_finished(tmp_path):
    d = tmp_path / "t"
    (d / "hand").mkdir(parents=True)
    rows = [{"order": k, "name": f"f{k}", "condition": c} for k, c in enumerate(["day", "day", "dusk", "dusk"], 1)]
    with open(d / "order.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["order", "name", "condition"])
        w.writeheader()
        w.writerows(rows)
    log = {"f1": {"status": "labelled", "condition": "day", "oncoming": True},
           "f3": {"status": "labelled", "condition": "dusk", "oncoming": False}}
    json.dump(log, open(d / "hand" / "log.json", "w"))
    st = P.label_status(str(d), {"day": 1, "dusk": 2})
    assert not st["complete"]                                           # f4 (dusk) still unseen
    log["f4"] = {"status": "skipped", "reason": "x", "condition": "dusk"}
    json.dump(log, open(d / "hand" / "log.json", "w"))
    st = P.label_status(str(d), {"day": 1, "dusk": 2})
    assert st["complete"] and st["exhausted"] == ["dusk"] and st["labelled"]["dusk"] == 1
