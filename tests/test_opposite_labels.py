"""P9 opposite-lane strips: one clip end to end, storage, the audit draw, the report and the score."""
import csv
import json
import os
import random
import sys
from argparse import Namespace
from collections import Counter

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "labelling")]
import opposite_labels as P  # noqa: E402
from ego_labels import load_gates  # noqa: E402
from test_oncoming_labels import synthetic_clip  # noqa: E402

GATES = load_gates()["p9_opposite"]


@pytest.fixture
def done(tmp_path, monkeypatch):
    """The synthetic clip processed and saved, with a manifest."""
    g = synthetic_clip(tmp_path)
    rows = [{"name": f"meteor_X_{2 * k:06d}", "dataset": "meteor", "clip": "X", "frame": str(2 * k)} for k in range(0, 45, 6)]
    names, strips, info = P.process_clip(g, rows, GATES)
    out = tmp_path / "p9"
    (out / "clips").mkdir(parents=True)
    P.save_clip(str(out), "X", names, strips, (g.H, g.W), info)
    monkeypatch.setattr(P, "meteor_clips", lambda _: ([g], {"X": rows}, set()))
    for path, data in (("manifest.csv", rows), ("clips.csv", [{"dataset": "meteor", "clip": "X", "condition": "day"}])):
        with open(tmp_path / path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    a = Namespace(out=str(out), labels=str(tmp_path), clips_csv=str(tmp_path / "clips.csv"), results=str(tmp_path / "p9.json"), seed=0)
    return a, rows, names, strips, info


def test_only_the_oncoming_car_makes_strips_and_they_survive_storage(done):
    a, rows, names, strips, info = done
    assert info["labelled"] == [1] and info["tracks"]["1"]["right_of_ego"]
    assert info["frames"] == len(rows) and 0 < len(names) <= len(rows)
    z = P.load_clip(a.out, "X", strips=True)
    assert z["names"] == names and np.array_equal(z["strips"], np.stack(strips))
    assert "strips" not in P.load_clip(a.out, "X")


def test_clip_without_oncoming_traffic_is_stored_and_a_damaged_file_is_not_done(tmp_path):
    (tmp_path / "clips").mkdir()
    P.save_clip(str(tmp_path), "none", [], [], (544, 960), {"labelled": []})
    z = P.load_clip(str(tmp_path), "none", strips=True)
    assert z["names"] == [] and z["strips"].shape == (0, 544, 960)
    path = P.clip_path(str(tmp_path), "none")
    data = open(path, "rb").read()
    for bad in (b"", data[: len(data) // 2]):
        with open(path, "wb") as fh:
            fh.write(bad)
        assert P.load_clip(str(tmp_path), "none") is None
    assert P.load_clip(str(tmp_path), "absent") is None


def test_report_counts_frames_by_group(done):
    a, rows, names, *_ = done
    P.cmd_report(a, GATES)
    r = json.load(open(a.results))["second_attempt"]
    assert r["total"]["frames"] == len(rows) and r["total"]["frames_with_strip"] == len(names)
    assert r["by_group"]["day"]["labelled_tracks"] == r["by_group"]["training clips"]["labelled_tracks"] == 1
    os.remove(P.clip_path(a.out, "X"))
    with pytest.raises(SystemExit, match="not done"):
        P.cmd_report(a, GATES)


def test_extra_clip_uses_its_own_frames_and_strips_stay_inside_the_scored_rows(tmp_path):
    g = synthetic_clip(tmp_path)
    names, strips, info = P.process_clip(g, None, GATES)
    assert info["extra"] and info["frames"] == 15 and names[0].startswith("meteor_X_")
    assert not np.stack(strips)[:, int(g.rows[1]):].any()


@pytest.mark.parametrize("rule", [{"min_box_growth": 100.0}, {"min_approach_mps": 12.0}, {"min_track_s": 5.0}])
def test_each_rule_can_reject_the_track(tmp_path, rule):
    g = synthetic_clip(tmp_path)
    assert P.OppositeTracks(g, GATES).labelled() == [1]
    assert P.OppositeTracks(g, {**GATES, **rule}).labelled() == []


def test_box_width_gives_about_the_true_approach_speed(tmp_path):
    ct = P.OppositeTracks(synthetic_clip(tmp_path), GATES)
    assert ct.tracks[1]["approach_mps"] == pytest.approx(8.0, abs=1.2)  # coarse: assumed width, lens distortion
    assert ct.approach({2})[2] == pytest.approx(-8.0, abs=0.5)          # leading car, same speed as ours


def test_extra_clip_list_is_outside_the_hold_out_and_the_training_set():
    root = os.path.join(HERE, "..", "results")
    inv = {r["clip"]: r for r in P.read_csv(os.path.join(root, "p2_inventory.csv"))}
    extra = [r["clip"] for r in P.read_csv(os.path.join(root, "p9_extra_clips.csv"))]
    accepted = {r["clip"] for r in P.read_csv(os.path.join(root, "p3_clips.csv")) if r["accepted"] == "True"}
    assert extra and all(inv[c]["holdout"] == "False" and inv[c]["candidate"] == "True" for c in extra)
    assert not accepted & set(extra)


def test_pick_is_repeatable_and_capped_per_clip():
    tracks = [("a", i) for i in range(50)] + [("b", i) for i in range(2)] + [("c", 0)]
    p = P.pick(tracks, 50, 3, random.Random(0))
    assert Counter(c for c, _ in p) == {"a": 3, "b": 2, "c": 1}
    assert p == P.pick(tracks, 50, 3, random.Random(0))
    assert len(P.pick(tracks, 4, 3, random.Random(0))) == 4


@pytest.mark.parametrize("good,n,result", [(45, 50, "PASS"), (44, 50, "FAIL"), (40, 40, "FAIL")])
def test_score_needs_enough_tracks_and_precision(tmp_path, good, n, result):
    (tmp_path / "audit").mkdir()
    rows = [{"id": i, "side": "right", "is_oncoming": int(i < good)} for i in range(n)]
    with open(tmp_path / "audit" / "tracks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "side", "is_oncoming"])
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "audit" / "summary.json").write_text(json.dumps({"labelled_tracks": 200, "left_tracks": 0}))
    a = Namespace(out=str(tmp_path), results=str(tmp_path / "r.json"))
    P.cmd_score(a, GATES)
    assert json.load(open(a.results))["second_attempt_audit"]["result"] == result


def test_audit_writes_a_card_per_track_and_never_overwrites_the_sheet(done):
    a, *_ = done
    P.cmd_audit(a, GATES)
    with open(os.path.join(a.out, "audit", "tracks.csv")) as fh:
        sheet = list(csv.DictReader(fh))
    assert [(r["side"], r["track"], r["is_oncoming"]) for r in sheet] == [("right", "1", "")]
    assert cv2.imread(os.path.join(a.out, "audit", "cards", "001.jpg")) is not None
    with pytest.raises(SystemExit, match="exists"):
        P.cmd_audit(a, GATES)
