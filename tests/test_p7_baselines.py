"""P7: IDD label drawing and remap, the supervised training loop with restart and tracking, and the road scorer."""
import csv
import importlib.util
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("labelling", "training", "eval")]
torch = pytest.importorskip("torch")
import idd_prep as I  # noqa: E402
import road_eval as E  # noqa: E402


def ann(w, h, objs):
    return {"imgWidth": w, "imgHeight": h,
            "objects": [{"label": n, "polygon": p, "deleted": d} for n, p, d in objs]}


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_label_codes_cover_the_official_classes():
    assert [I.code(n) for n in ("road", "parking", "drivable fallback", "car", "cargroup", "license plate", "sky",
                                "polegroup", "ego vehicle")] == [1, 2, 2, 3, 3, 3, 0, 0, 255]
    with pytest.raises(ValueError):
        I.code("raod")


def test_draw_order_deleted_and_unlabelled():
    lab = I.draw_labels(ann(100, 60, [("road", box(0, 30, 99, 59), 0), ("car", box(10, 35, 20, 45), 0),
                                      ("sky", box(0, 0, 99, 59), 1)]))
    assert lab[50, 50] == 1 and lab[40, 15] == 3 and lab[5, 5] == 255  # deleted sky is not drawn


def test_remap_keeps_rays():
    """A source point lands where the same ray hits the virtual camera; outside the source is not valid."""
    mx, my, valid = I.maps_for((1920, 1080), 1662.76)     # 60 deg source: exactly twice the virtual camera
    assert valid[272, 480] and abs(mx[272, 480] - 960) < 1e-3 and abs(mx[272, 580] - 1160) < 0.05
    assert not valid[0].any() and valid[2:542, 1:959].all()  # 544 rows need 1088 source rows, 1080 exist
    assert not I.maps_for((1920, 1080), 2500.0)[2][:, 0].any()  # a narrower source leaves the sides empty


def test_pooled_focal_trusts_confident_images_and_fills_rare_sizes():
    per = {f"train/{i}/1920x1080": {"size": [1920, 1080], "focal_px": [1500.0, 1520.0, 3500.0],
                                    "uncertainty_px": [75.0, 76.0, 2800.0]} for i in range(6)}
    per["train/9/1900x1000"] = {"size": [1900, 1000], "focal_px": [4000.0], "uncertainty_px": [10.0]}
    s = I.pool_focals(per, 5, 50)
    assert 1490 < s["1920x1080"]["focal_px"] < 1530             # the uncertain 3500 does not count
    assert s["1900x1000"]["taken_from"] == "1920x1080"
    assert abs(s["1900x1000"]["hfov_deg"] - s["1920x1080"]["hfov_deg"]) < 0.01


def make_idd(root, n_train=4, n_val=2):
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("val", n_val)):
        for i in range(n):
            drive = {"train": "1", "val": "2"}[split]
            for d in ("gtFine", "leftImg8bit"):
                (root / d / split / drive).mkdir(parents=True, exist_ok=True)
            img = rng.integers(0, 60, (270, 480, 3), np.uint8)
            img[150:] += 150
            cv2.imwrite(str(root / "leftImg8bit" / split / drive / f"f{i}_leftImg8bit.png"), img)
            (root / "gtFine" / split / drive / f"f{i}_gtFine_polygons.json").write_text(json.dumps(
                ann(480, 270, [("sky", box(0, 0, 479, 149), 0), ("road", box(0, 150, 479, 269), 0)])))


@pytest.fixture(scope="module")
def idd(tmp_path_factory):
    d = tmp_path_factory.mktemp("idd")
    make_idd(d / "raw")
    out = d / "virtual"
    out.mkdir()
    (out / "calib.json").write_text(json.dumps({"sizes": {"480x270": {"focal_px": 415.7}}}))
    cmd = [sys.executable, os.path.join(ROOT, "labelling", "idd_prep.py"), "build", "--root", str(d / "raw"),
           "--out", str(out), "--workers", "1"]
    subprocess.run(cmd, check=True)
    return out, cmd


def test_build_outputs_and_guards(idd):
    out, cmd = idd
    rows = list(csv.DictReader(open(out / "manifest.csv")))
    assert [r["split"] for r in rows] == ["train"] * 4 + ["val"] * 2
    lab = cv2.imread(str(out / "labels" / (rows[0]["name"] + ".png")), -1)
    assert lab.shape == (544, 960) and set(np.unique(lab)) == {0, 1, 255}
    assert lab[200, 480] == 0 and lab[400, 480] == 1 and lab[0, 480] == 255
    raw = (out / "calib.json").read_text()
    (out / "calib.json").write_text(raw.replace("415.7", "400.0"))
    assert subprocess.run(cmd, capture_output=True).returncode != 0   # old images with a new focal: refused
    (out / "calib.json").write_text(raw)


def test_drives_shared_between_splits_stop_the_run(tmp_path):
    make_idd(tmp_path)
    os.rename(tmp_path / "gtFine" / "val" / "2", tmp_path / "gtFine" / "val" / "1")
    os.rename(tmp_path / "leftImg8bit" / "val" / "2", tmp_path / "leftImg8bit" / "val" / "1")
    with pytest.raises(SystemExit):
        I.checked_index(str(tmp_path))


@pytest.mark.skipif(importlib.util.find_spec("mlflow") is None, reason="mlflow not installed")
def test_training_restarts_and_is_tracked(idd, tmp_path):
    import mlflow
    from p1_model import build_model
    torch.manual_seed(0)
    torch.save({"state_dict": build_model(augment=True).state_dict()}, tmp_path / "init.pt")
    uri = "sqlite:///" + str(tmp_path / "ml.db")

    def train(out, *extra):
        return subprocess.run([sys.executable, os.path.join(ROOT, "training", "train_idd.py"), "--data", str(idd[0]),
                               "--pretrained", str(tmp_path / "init.pt"), "--out", str(out), "--batch", "2", "--workers",
                               "0", "--max-steps", "1", "--epochs", "2", "--tracking-uri", uri, *extra],
                              capture_output=True, text=True)
    a = train(tmp_path / "a")
    assert a.returncode == 0, a.stderr
    ck = torch.load(tmp_path / "a" / "last.pt", weights_only=True)
    assert ck["epoch"] == 1
    os.remove(tmp_path / "a" / "final.pt")
    b = train(tmp_path / "a")                                   # nothing left to train: writes final.pt again
    assert b.returncode == 0 and "resumed after epoch 1" in b.stdout and (tmp_path / "a" / "final.pt").exists()
    assert train(tmp_path / "a", "--epochs", "3").returncode != 0  # another schedule may not continue this run
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run((tmp_path / "a" / "mlflow_run_id").read_text())
    assert run.data.params["train_frames"] == "4" and "idd_val_road_iou" in run.data.metrics
    model, idx = E.load_model("road", str(tmp_path / "a" / "final.pt"))
    hs, cond = E.collect(E.idd_val(str(idd[0])), model, idx, (448, 768), "cpu")
    assert hs["headline"].shape == (2, 2, E.BINS) and len(cond) == 2


def test_scorer_counts_thresholds_and_rows():
    prob = np.array([[0.9, 0.5, 0.49, 0.1]])
    road = np.array([[True, False, True, False]])
    h = E.hist(prob, road, np.ones_like(road))[None]
    assert E.counts(h, 50).tolist() == [[1, 1, 1]]              # 0.5 itself counts as road
    assert E.counts(h, 40).tolist() == [[2, 1, 0]]
    assert 50 < E.best_threshold(np.array([E.hist(np.array([[0.9, 0.5]]), np.array([[True, False]]),
                                                  np.ones((1, 2), bool))])) <= 90
    r = E.row(h, 50, 50)
    assert r["iou"] == 0.3333 and r["precision"] == 0.5 and r["recall"] == 0.5
    rows = E.idd_rows(np.array([[0, 1, 2, 3, 255]], np.uint8))
    assert [int(rows[k][1].sum()) for k in ("headline", "sensitivity", "no_road_users")] == [4, 3, 2]


def test_gate():
    res = {n: {"threshold_fixed": {"idd": {"headline": {"iou": v}}}}
           for n, v in (("idd_supervised", 0.93), ("cityscapes_transfer", 0.91))}
    g = E.gate(res, {"min_idd_road_iou": 0.9, "min_gain_over_transfer": 0.03})
    assert g["idd_supervised_road_iou"]["result"] == "PASS" and g["gain_over_transfer"]["result"] == "FAIL"
