import csv
import json
import os
import sys
import types

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
import p2_inventory as P  # noqa: E402
from camera_norm import bengaluru_camera  # noqa: E402


def test_timing_clean_dup_and_gap():
    t = np.arange(60) / 30.0
    ok = P.timing(t, 30.0)
    assert ok["frames"] == 60 and ok["ts_ok"] and ok["ts_dup"] == 0 and ok["ts_gaps"] == 0
    assert abs(ok["duration_s"] - 2.0) < 1e-6
    assert P.timing(np.r_[t, t[10]], 30.0)["ts_dup"] == 1                 # repeated timestamp
    g = P.timing(np.delete(t, [20, 21]), 30.0)                            # two dropped frames
    assert g["ts_gaps"] == 1 and g["ts_max_gap_frames"] == 3.0 and not g["ts_ok"]
    assert P.timing(t[::-1], 30.0)["ts_ok"]                               # decode order does not matter


def test_condition():
    assert P.condition(70.0, 70.0) == "night" and P.condition(70.1, 70.0) == "day"
    assert P.condition(float("nan"), 70.0) == "unknown"


def test_gps_hz(tmp_path):
    p = tmp_path / "g.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Timestamp", "Latitude", "Longitude"])
        w.writerow([0, 0.0, 0.0])                                         # no fix yet: ignored
        for k in range(40):                                               # rows at 10 Hz, new fix every 2nd row
            w.writerow([1000 + 100 * k, 12.9 + (k // 2) * 1e-5, 77.6])
    assert P.gps_hz(str(p)) == 5.0


def test_holdout_window():
    ev = {"REC_2020_10_10_22_00_21_F"}
    clips = ["REC_2020_10_10_22_00_21_F", "REC_2020_10_10_22_19_00_F", "REC_2020_10_10_22_21_00_F",
             "REC_2020_10_10_21_39_30_F"]
    assert P.holdout(clips, ev, 20) == {"REC_2020_10_10_22_00_21_F", "REC_2020_10_10_22_19_00_F"}


def test_bengaluru_camera_effective_focal():
    K, d = bengaluru_camera(1480.0)
    assert K[0, 0] == 1480.0 and abs(K[1, 1] - 1254.8 * 1480.0 / 1250.6) < 1e-9 and K[0, 2] == 978.4
    assert bengaluru_camera()[0][0, 0] == 1250.6 and len(d) == 5


def test_straightness_lines_vs_curves():
    img = np.zeros((544, 960), np.uint8)
    for x in (200, 480, 760):
        cv2.line(img, (x, 40), (x + 60, 500), 255, 3)
    s_line, n = P.straightness(img, np.ones_like(img, bool), 831.38, (480, 272))
    cur = np.zeros_like(img)
    for r in (300, 380, 460):
        cv2.ellipse(cur, (480, 600), (r, r), 0, 200, 340, 255, 3)
    s_curve, m = P.straightness(cur, np.ones_like(cur, bool), 831.38, (480, 272))
    assert n > 0 and m > 0 and s_line < 0.005 < s_curve


def test_summarize_candidates(tmp_path, monkeypatch):
    rows = tmp_path / "rows.csv"
    base = {"sha256": "x", "bytes": 1, "width": 1920, "height": 1080, "fps": 30.0, "frames": 1800,
            "duration_s": 60.0, "ts_dup": 0, "ts_gaps": 0, "ts_max_gap_frames": 1.0, "ts_ok": True,
            "brightness": 100.0, "condition": "day", "gps_hz": "", "error": ""}
    clips = {"REC_2020_10_10_22_00_21_F": {}, "REC_2020_10_10_22_10_00_F": {},          # eval / held out
             "REC_2020_10_10_23_00_00_F": {}, "REC_2020_10_10_23_01_00_F": {"ts_ok": False, "ts_gaps": 1},
             "REC_2020_10_10_23_02_00_F": {"frames": 1799}, "REC_2020_10_10_23_03_00_F": {"condition": "night"}}
    with open(rows, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=P.FIELDS)
        w.writeheader()
        for c, o in clips.items():
            w.writerow({**base, "dataset": "meteor", "clip": c, **o})
        w.writerow({**base, "dataset": "bengaluru", "clip": "1652937970859", "gps_hz": 10.0, "duration_s": 1800})
    xml = tmp_path / "xml.csv"
    with open(xml, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "xml_frames", "gps_cadence"])
        for c in clips:
            w.writerow([c, 1800, 30])
    order = tmp_path / "order.csv"
    order.write_text("clip\nREC_2020_10_10_22_00_21_F\n")
    a = types.SimpleNamespace(rows=str(rows), xml_audit=str(xml), eval_orders=[str(order)],
                              out_csv=str(tmp_path / "inv.csv"), out_json=str(tmp_path / "s.json"),
                              out_list=str(tmp_path / "c.txt"))
    P.cmd_summarize(a)
    s = json.load(open(a.out_json))
    assert open(a.out_list).read().split() == ["REC_2020_10_10_23_00_00_F", "REC_2020_10_10_23_03_00_F"]
    assert s["meteor"]["candidates"] == 2 and s["meteor"]["holdout_hours"] == round(120 / 3600, 2)
    assert s["meteor"]["frames_match_xml"] == 5 and s["meteor"]["with_gaps"] == 1
    assert s["bengaluru"]["candidates"] == 1 and s["bengaluru"]["hours"] == 0.5


def test_repair_nul_tail(tmp_path):
    p = tmp_path / "w.csv"
    good = {f: "" for f in P.FIELDS}
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=P.FIELDS)
        w.writeheader()
        w.writerow({**good, "dataset": "meteor", "clip": "A"})
        w.writerow({**good, "dataset": "meteor", "clip": "B"})
    with open(p, "ab") as fh:
        fh.write(b"meteor,C,abc" + b"\0" * 300)                   # half a row, then NULs (hard stop)
    assert P.done_clips(str(p)) == {"A", "B"}
    assert b"\0" not in p.read_bytes() and P.repair(str(p)) == 0
    fh, w = P.open_out(str(p))                                      # appending after repair stays valid
    w.writerow({**good, "dataset": "meteor", "clip": "C"})
    fh.close()
    assert P.done_clips(str(p)) == {"A", "B", "C"}


def test_gap_list_and_chunks():
    t = np.delete(np.arange(3 * 60 * 30) / 30.0, [70 * 30, 70 * 30 + 1, 150 * 30])   # gaps at 70 s and 150 s
    g = P.timing(t, 30.0)["gap_list"]
    assert [round(x) for x, _ in g] == [70, 150] and [m for _, m in g] == [2.0, 1.0]
    c = P.chunk_gaps({"d": g}, {"d": 180.0})
    assert c["total"] == 3 and c["gap_free_list"] == ["d_c00"]
    assert c["per_chunk"]["d_c01"] == {"gaps": 1, "frames_missing": 2.0} and c["max_frames_missing_in_one_gap"] == 2.0


def test_read_rows_skips_garbled_line(tmp_path):
    p = tmp_path / "w.csv"
    good = {f: "" for f in P.FIELDS}
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=P.FIELDS)
        w.writeheader()
        w.writerow({**good, "dataset": "meteor", "clip": "A"})
    with open(p, "a") as fh:                                    # half a row run into the next one (hard stop)
        fh.write("meteor,B,abc,1,1920," + ",".join(["meteor", "C"] + [""] * 15) + "\n")
    assert set(P.read_rows([str(p)])) == {"A"}
