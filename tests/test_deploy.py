"""tests for the export, pipeline and demo."""
import os

import cv2
import numpy as np
import pytest
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
from deploy import benchmark as B
from deploy import export as X
from training.model import build_model
from deploy.pipeline import LanePipeline

HW = (64, 128)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    torch.manual_seed(0)
    net = build_model(augment=True).eval()
    torch.save({"model": net.state_dict()}, d / "m.pt")
    dep = X.deploy_model(str(d / "m.pt"))
    torch.onnx.export(dep, torch.zeros(1, 3, *HW), str(d / "m.onnx"), opset_version=17, dynamo=False, input_names=["image"], output_names=["prob"])
    return net, dep, d


def test_deploy_graph_equals_the_main_branch(checkpoint):
    net, dep, _ = checkpoint
    x = torch.rand(2, 3, *HW)
    with torch.no_grad():
        assert torch.allclose(dep(x), torch.sigmoid(net(x)[1]), atol=1e-6)


def test_a_checkpoint_with_missing_weights_is_refused(checkpoint, tmp_path):
    sd = checkpoint[0].state_dict()
    torch.save({"model": {k: v for k, v in sd.items() if not k.startswith("final_layer")}}, tmp_path / "bad.pt")
    with pytest.raises(SystemExit, match="missing"):
        X.deploy_model(str(tmp_path / "bad.pt"))


def test_pipeline_gives_the_training_input_and_the_model_masks(checkpoint):
    _, dep, d = checkpoint
    y, x = np.mgrid[:72, :136].astype(np.float32)
    frame = cv2.resize(np.random.default_rng(0).integers(0, 255, (18, 34, 3), np.uint8), (272, 144))
    p = LanePipeline(str(d / "m.onnx"), (x * 2, y * 2), (0.5, 0.5), 2)
    view, masks, ms = p(frame)
    want = X.prepare(view, HW)
    assert view.shape == (72, 136, 3) and np.abs(p.prepare(view) - want).max() < 1e-5
    with torch.no_grad():
        prob = X.full_size(dep(torch.from_numpy(want)).numpy()[0], view.shape[:2])
    assert len(ms) == len(p.stages) and all((m == (q >= 0.5)).mean() > 0.999 for m, q in zip(masks, prob))


def test_latency_summary_reports_the_slowdown():
    at = np.arange(1, 601, 1.0)
    ms = np.tile([1.0, 2.0, 40.0, 3.0], (600, 1))
    ms[at > 300, 2] = 60
    s = B.summary(ms, at, 66)
    assert s["frames"] == 600 and s["first_minute"]["p99_ms"] == 46 and s["last_minute"]["p99_ms"] == 66
    assert s["p99_rise"] == pytest.approx(66 / 46 - 1, abs=1e-3) and s["target_met"]
    assert "last_minute" not in B.summary(ms[:50], at[:50], 40) and not B.summary(ms, at, 40)["target_met"]


def test_demo_writes_every_frame_and_stops(checkpoint, tmp_path):
    from deploy import demo as D
    src = str(tmp_path / "v.mp4")
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 30, (480, 272))
    for k in range(40):
        w.write(np.full((272, 480, 3), 5 * k, np.uint8))
    w.release()
    y, x = np.mgrid[:272, :480].astype(np.float32)
    p = LanePipeline(str(checkpoint[2] / "m.onnx"), (x, y), (0.5, 0.5), 2)
    r = D.play(p, src, 15, "t", str(tmp_path / "o.mp4"), False, 0, 1.0)
    cap = cv2.VideoCapture(str(tmp_path / "o.mp4"))
    assert r["frames"] == 15 and r["fps"] == 15 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 15


def test_overlay_colours_only_the_masks():
    from deploy import demo as D
    view, ego, road = np.full((272, 480, 3), 100, np.uint8), np.zeros((272, 480), bool), np.zeros((272, 480), bool)
    ego[150:200, 100:150], road[150:200, 100:300] = True, True
    out = D.draw(view, ego, road, ["a"])
    assert (out[220:] == 100).all() and out[175, 125, 1] > 130 and out[175, 250, 0] > 130 and (view == 100).all()


def test_evaluate_counts_an_empty_prediction():
    from deploy import evaluate as V
    folder = os.path.join(ROOT, "data", "p5_val")
    if not any(n.endswith(".jpg") for n in os.listdir(folder)):
        pytest.skip("validation images not present")
    empty = [np.zeros((544, 960), bool)] * 2
    cond, c = V.score(lambda img: (img, empty, []), folder)
    assert len(cond) == 50 and c.shape == (50, 2, 3)
    assert (c[..., :2] == 0).all() and c[:, 1, 2].sum() > c[:, 0, 2].sum() > 0


def test_pipeline_without_lens_maps_keeps_the_frame(checkpoint):
    p = LanePipeline(str(checkpoint[2] / "m.onnx"), None, (0.5, 0.5), 2)
    frame = np.full((72, 136, 3), 90, np.uint8)
    view, masks, _ = p(frame)
    assert (view == frame).all() and masks[0].shape == (72, 136)
