"""tests for packing the label set and restoring it."""
import csv
import os

import numpy as np
import pytest

pytest.importorskip("pyarrow")
import cv2
from labelling import hub as H

COLS = ["name", "dataset", "clip", "recording", "frame", "t_s", "condition", "brightness", "height_m", "ego_px", "raw_px",
        "raw_on_obstacle_frac", "path_rise_m", "pitch_rate_dps", "hor_row_left", "hor_row_right"]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0])
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "SHARD", 3)
    r, rng = tmp_path / "repo", np.random.default_rng(0)
    names = [f"meteor_c{i % 2}_{i:06d}" for i in range(7)]
    write(r / H.MANIFEST, [dict(zip(COLS, [n, "meteor", n[7:9], "s1", i, i / 5, "day", 100.5, 1.6, 10, 12, 0.0, "" if i == 3 else 0.1, 0.2, 260.0, 261.0]))
                           for i, n in enumerate(names)])
    for folder, ext in H.FRAMES.values():
        (r / folder).mkdir(parents=True, exist_ok=True)
        for n in names:
            cv2.imwrite(str(r / folder / (n + ext)), rng.integers(0, 255, (12, 16), np.uint8))
    write(r / "results/p5_clip_conditions.csv", [{"dataset": "meteor", "clip": "c0", "condition": "night"}, {"dataset": "meteor", "clip": "c1", "condition": "day"}])
    write(r / "results/p9_clip_layout.csv", [{"dataset": "meteor", "clip": "c0", "layout": "two_way"}])
    write(r / "results/p6_ego_exclude.csv", [{"name": names[2], "reason": "x"}])
    for f in ("runs/p3_geometry_meteor/a.npz", "runs/p1_geometry_v2/b.json", "runs/mlflow.db", "runs/p2_inventory/tmp/x", "runs/labels_p6/sims/c0.npz", "weights/w.pt"):
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_bytes(f.encode())
    return r


def run(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["hub", *map(str, args)])
    H.main()


def files(top):
    return {os.path.relpath(os.path.join(d, f), top): open(os.path.join(d, f), "rb").read() for d, _, fs in os.walk(top) for f in fs}


def test_round_trip_is_exact(root, tmp_path, monkeypatch):
    out, back = tmp_path / "out", tmp_path / "back"
    run(monkeypatch, "pack", "--root", root, "--out", out)
    assert len(list((out / "labels/data").glob("*.parquet"))) == 3
    run(monkeypatch, "restore", "--labels", out / "labels", "--archive", out / "archive", "--root", back)
    want = {k: v for k, v in files(root).items() if not k.startswith(("results/", "runs/p2_inventory/tmp"))}
    assert files(back) == want


def test_rows_use_the_tags_given_by_eye(root):
    rows = H.table_rows(str(root), "results/p5_clip_conditions.csv", "results/p9_clip_layout.csv", "results/p6_ego_exclude.csv")
    assert [r["light"] for r in rows[:2]] == ["night", "day"] and [r["layout"] for r in rows[:2]] == ["two_way", None]
    assert [r["ego_usable"] for r in rows] == [True, True, False, True, True, True, True]
    assert rows[3]["path_rise_m"] is None and "condition" not in rows[0]


def test_missing_or_empty_label_stops_the_pack(root, tmp_path, monkeypatch):
    p = next((root / "runs/labels_p8c/road").iterdir())
    p.write_bytes(b"")
    with pytest.raises(SystemExit, match="empty file"):
        run(monkeypatch, "pack", "--root", root, "--out", tmp_path / "o")
    p.unlink()
    with pytest.raises(SystemExit, match="1 files missing"):
        run(monkeypatch, "pack", "--root", root, "--out", tmp_path / "o")


def test_incomplete_download_is_refused(root, tmp_path, monkeypatch):
    out = tmp_path / "out"
    run(monkeypatch, "pack", "--root", root, "--out", out)
    sorted((out / "labels/data").glob("*.parquet"))[-1].unlink()
    with pytest.raises(SystemExit, match="incomplete"):
        run(monkeypatch, "restore", "--labels", out / "labels", "--archive", out / "archive", "--root", tmp_path / "b")
