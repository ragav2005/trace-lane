"""P9 clip tagging: frame choice, saving and resuming, going back."""
import csv
import os
import sys
from argparse import Namespace

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labelling"))
import tag_two_way as T  # noqa: E402


def setup(tmp_path, clips=3, frames=20):
    rows = [{"dataset": "meteor", "clip": f"c{c}", "frame": str(f), "name": f"c{c}_{f:03d}"} for c in range(clips) for f in range(frames)]
    with open(tmp_path / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(reversed(rows))
    for r in rows:
        cv2.imwrite(str(tmp_path / (r["name"] + ".jpg")), np.zeros((54, 96, 3), np.uint8))
    return rows, Namespace(labels=str(tmp_path), images=str(tmp_path), csv=str(tmp_path / "tags.csv"), tracks=str(tmp_path), frames=6)


def press(monkeypatch, keys):
    it = iter(keys)
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda _: ord(next(it)))


def test_frames_are_in_time_order_and_span_the_clip(tmp_path):
    rows, _ = setup(tmp_path)
    f = T.pick_frames(rows, 6)[("meteor", "c1")]
    assert len(f) == 6 and f == sorted(f) and (f[0], f[-1]) == ("c1_000", "c1_019")
    assert T.pick_frames(rows[:2], 6)[("meteor", "c0")] == ["c0_000", "c0_001"]


def test_tags_are_saved_resumed_and_can_be_corrected(tmp_path, monkeypatch):
    _, a = setup(tmp_path)
    press(monkeypatch, "txq")  # x is not a key: nothing happens
    T.cmd_tag(a)
    assert T.read_tags(a.csv) == {("meteor", "c0"): "two_way"}
    press(monkeypatch, "dbnm")  # c1 divided, back, c1 none, c2 mixed
    T.cmd_tag(a)
    assert T.read_tags(a.csv) == {("meteor", "c0"): "two_way", ("meteor", "c1"): "none", ("meteor", "c2"): "mixed"}
