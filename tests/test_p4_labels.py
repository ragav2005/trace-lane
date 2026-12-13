"""P4 label set: sharded, resumable build with drop reasons; horizon check; audit draw; scoring."""
import argparse
import csv
import json
import os

import cv2
import numpy as np
import pytest

from test_p1_test3 import _fake_clip  # noqa: I001  (sets up sys.path for labelling/)
import ego_labels as E  # noqa: E402
import p4_labels as P  # noqa: E402

CFG = {"frames_day": 4, "frames_night": 2, "slope_frames": 2, "bump_frames": 2, "min_follows_road_fraction": 0.9}


def _patch(monkeypatch):
    monkeypatch.setattr(E, "accept_clip", lambda g, rep: (True, []))
    monkeypatch.setattr(E, "YoloRoadUsers", lambda w, c: (lambda frame: []))


def _build(out, geoms, shard=(0, 1)):
    E.cmd_build(argparse.Namespace(geometry=geoms, out=out, stride=3, detector="x", det_conf=0.25, seed=0,
                                   shard=list(shard)))


def test_path_check_gives_the_reason(tmp_path):
    g = E.ClipGeometry(_fake_clip(tmp_path))
    assert g.path_check(0, 30.0, 10.0)[1] == ""
    assert g.path_check(0, 30.0, 1.0) == (None, "too_slow")          # 30 m takes 2 s at 15 m/s
    assert g.path_check(85, 30.0, 10.0) == (None, "path_not_in_clip")
    g.usable = [(0.0, 1.0)]
    assert g.path_check(0, 30.0, 10.0) == (None, "outside_usable")
    assert g.pitch_rate(10) == pytest.approx(0.0, abs=1e-6)          # flat synthetic drive


def test_sharded_build_resumes_and_merges_with_drop_counts(tmp_path, monkeypatch):
    _patch(monkeypatch)
    p0, p1 = _fake_clip(tmp_path, "bengaluru_1652_c00"), _fake_clip(tmp_path, "bengaluru_1652_c01")
    out = str(tmp_path / "set")
    _build(out, [p0, p1], (0, 2))
    assert E.clip_done(out, "1652_c00") and not E.clip_done(out, "1652_c01")
    assert not os.path.exists(os.path.join(out, "manifest.csv"))     # waits for the other shard
    monkeypatch.setattr(E, "build_clip", lambda *a, **k: pytest.fail("a finished clip was redone"))
    _build(out, [p0], (0, 1))                                          # all done -> merge only
    monkeypatch.undo()
    _patch(monkeypatch)
    _build(out, [p0, p1], (1, 2))
    rows = list(csv.DictReader(open(os.path.join(out, "manifest.csv"))))
    st = json.load(open(os.path.join(out, "clips", "1652_c00.json")))
    assert st["frames_at_stride"] == 30
    assert st["written"] + sum(st[k] for k in P.FRAME_REASONS) == st["frames_at_stride"]
    assert st["path_not_in_clip"] > 0 and len(rows) == 2 * st["written"]
    assert {"path_rise_m", "pitch_rate_dps", "brightness"} <= set(rows[0])
    assert abs(float(rows[0]["path_rise_m"])) < 0.05                   # flat road


def test_report_flags_an_ego_pixel_above_the_horizon(tmp_path, monkeypatch):
    _patch(monkeypatch)
    p0 = _fake_clip(tmp_path)
    out = str(tmp_path / "set")
    _build(out, [p0])
    clips = str(tmp_path / "p3_clips.csv")
    with open(clips, "w", newline="") as fh:
        fh.write("dataset,clip,seconds,accepted,failed\nbengaluru,1652_c00,60,True,\nbengaluru,1652_c01,60,False,\""
                 "usable_seg_count,moving_gps_windows\"\nbengaluru,1652_c02,60,False,usable_seg_count\n")
    res = str(tmp_path / "p4.json")
    P.cmd_report(argparse.Namespace(out=out, clips_csv=clips, results=res))
    r = json.load(open(res))
    assert r["gate_no_label_above_horizon"]["result"] == "PASS"
    assert r["rejection_report"]["clip_level_from_p3"]["bengaluru"]["failing_share_by_check"] == \
        {"usable_seg_count": 0.667, "moving_gps_windows": 0.333}
    name = list(csv.DictReader(open(os.path.join(out, "manifest.csv"))))[0]["name"]
    lab = cv2.imread(os.path.join(out, "labels", name + ".png"), cv2.IMREAD_UNCHANGED)
    lab[100, 400] = 1                                                   # horizon is row 272
    cv2.imwrite(os.path.join(out, "labels", name + ".png"), lab)
    P.cmd_report(argparse.Namespace(out=out, clips_csv=clips, results=res))
    g = json.load(open(res))["gate_no_label_above_horizon"]
    assert g["result"] == "FAIL" and g["pixels"] == 1 and g["examples"] == [name]


def _rows():
    rows = []
    for c in range(6):
        for k in range(20):
            rows.append({"name": f"c{c}_{k}", "clip": f"c{c}", "t_s": str(0.2 * k), "condition": "night" if c >= 4 else "day",
                         "path_rise_m": str(0.1 * k if c == 1 else 0.0), "pitch_rate_dps": str(k if c == 2 else 0.5)})
    return rows


def test_audit_draw_is_stratified_spread_and_seeded():
    picks = P.draw_audit(_rows(), CFG, 0)
    main = [r for s, r in picks if s == "main"]
    assert sum(r["condition"] == "day" for r in main) == 4 and sum(r["condition"] == "night" for r in main) == 2
    assert len({r["clip"] for r in main if r["condition"] == "day"}) == 4      # clips take turns
    slope = [r for s, r in picks if s == "slope"]
    bump = [r for s, r in picks if s == "bump"]
    assert slope[0]["name"] == "c1_19" and len({r["clip"] for r in slope}) == 2  # one per clip
    assert bump[0]["name"] == "c2_19"
    names = [r["name"] for _, r in picks]
    assert len(names) == len(set(names)) and picks == P.draw_audit(_rows(), CFG, 0)


def _audit_rows(on_road, on_veh, follows):
    rows = [{"id": str(k), "set": "main", "condition": "day" if k % 4 else "night", "ego_px": "500",
             "on_road": str(int(k < on_road)), "on_vehicle": str(int(k < on_veh)), "follows_road": ""} for k in range(100)]
    rows += [{"id": str(100 + k), "set": "slope" if k < 10 else "bump", "condition": "day", "ego_px": "500",
              "on_road": "", "on_vehicle": "", "follows_road": str(int(k < follows))} for k in range(20)]
    return rows


def test_score_applies_the_gates():
    lg = {"min_ego_on_road_out_of_100": 90, "max_ego_on_obstacle_out_of_100": 3}
    r = P.score(_audit_rows(95, 2, 18), lg, CFG)
    assert r["gate_ego_on_road"]["result"] == "PASS" and r["gate_slope_and_bump"]["result"] == "PASS"
    assert r["gate_ego_on_road"]["by_condition"]["night"]["frames"] == 25
    assert P.score(_audit_rows(89, 0, 20), lg, CFG)["gate_ego_on_road"]["result"] == "FAIL"
    assert P.score(_audit_rows(100, 4, 20), lg, CFG)["gate_ego_on_road"]["result"] == "FAIL"
    assert P.score(_audit_rows(100, 0, 17), lg, CFG)["gate_slope_and_bump"]["result"] == "FAIL"
    empty = _audit_rows(100, 0, 20)
    empty[110]["ego_px"], empty[110]["follows_road"] = "0", ""        # no ego pixel: not scored
    e = P.score(empty, lg, CFG)["gate_slope_and_bump"]
    assert e["frames"] == 19 and e["not_scored_no_ego_px"] == ["110"]
    bad = _audit_rows(100, 0, 20)
    bad[3]["on_road"] = ""
    with pytest.raises(ValueError):
        P.score(bad, lg, CFG)


def test_audit_end_to_end_redraws_the_saved_label(tmp_path, monkeypatch, capsys):
    _patch(monkeypatch)
    p0 = _fake_clip(tmp_path)
    out = str(tmp_path / "set")
    _build(out, [p0])
    monkeypatch.setattr(P, "load_gates", lambda: {"p4_label_audit": dict(CFG, frames_night=0)})
    P.cmd_audit(argparse.Namespace(out=out, geometry=[p0], seed=0, detector="x", det_conf=0.25))
    rows = list(csv.DictReader(open(os.path.join(out, "audit", "audit.csv"))))
    assert [r["set"] for r in rows].count("main") == 4
    assert all(r["rebuilt_matches_saved"] == "True" for r in rows)
    assert os.path.exists(os.path.join(out, "audit", "sheet_01_main.jpg"))
