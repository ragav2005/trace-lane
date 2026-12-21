"""P10: export the ego + road model to ONNX, make the INT8 version and check both on the validation frames.

  python deploy/export.py --size 768x448      # -> runs/p10/a_768x448_{fp32,int8}.onnx, results/p10.json

The exported graph holds the main branch only (no auxiliary or boundary head) and returns the ego and road probability at
1/8 of the input size. INT8: static, per channel, calibrated on training images from both datasets, day, dusk and night.
Limits are in configs/gates.yaml (p10_deploy).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import os
import random
import sys

import cv2
import numpy as np
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for d in ("eval", "labelling", "training"):
    sys.path.insert(0, os.path.join(ROOT, d))
import p8_eval as V  # noqa: E402
import p8_test as T  # noqa: E402
from p1_model import build_model, to_tensor  # noqa: E402

OUTPUTS = ("ego", "road")


class Deploy(torch.nn.Module):
    def __init__(self, net: torch.nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x))


def deploy_model(weights: str) -> Deploy:
    """Main branch of a training checkpoint; only the auxiliary heads may be left out."""
    sd = torch.load(weights, map_location="cpu", weights_only=True)["model"]
    net = build_model(augment=False)
    missing, extra = net.load_state_dict(sd, strict=False)
    if missing or any(not k.startswith("seghead_") for k in extra):
        raise SystemExit(f"{weights}: missing {missing[:3]}, unexpected {[k for k in extra if not k.startswith('seghead_')][:3]}")
    return Deploy(net).eval()


def prepare(bgr: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    return to_tensor(cv2.resize(bgr, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR))[None].numpy()


def calibration_images(folder: str, conditions: str, n: int, seed: int) -> list[str]:
    """``n`` training images, the same number from every dataset and condition as far as they go."""
    with open(conditions, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r["set"] == "train"]
    rng, groups = random.Random(seed), {}
    for r in rows:
        groups.setdefault((r["dataset"], r["condition"]), []).extend(sorted(glob.glob(os.path.join(folder, f"{r['dataset']}_{r['clip']}_*.jpg"))))
    for v in groups.values():
        rng.shuffle(v)
    out = []
    while len(out) < n and any(groups.values()):
        out += [v.pop() for _, v in sorted(groups.items()) if v]
    return out[:n]


class Reader(CalibrationDataReader):
    def __init__(self, paths: list[str], hw: tuple[int, int]) -> None:
        self.it = ({"image": prepare(cv2.imread(p), hw)} for p in paths)

    def get_next(self):
        return next(self.it, None)


def session(path: str, threads: int) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def full_size(p: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.stack([cv2.resize(x, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) for x in p])


def main() -> None:
    from p4_labels import update_results
    at = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="768x448")
    ap.add_argument("--images", default=at("runs", "p9_tag_images"))
    ap.add_argument("--conditions", default=at("results", "clip_conditions.csv"))
    ap.add_argument("--val", default=at("data", "p5_val"))
    ap.add_argument("--out", default=at("runs", "p10"))
    ap.add_argument("--results", default=at("results", "p10.json"))
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    with open(at("configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    c, m = g["p10_deploy"], g["p8_test"]["models"][g["p10_deploy"]["model"]]
    if T.sha256(at(m["weights"])) != m["sha256"]:
        raise SystemExit(f"{m['weights']} does not match its sha256 in configs/gates.yaml")
    w, h = (int(x) for x in a.size.split("x"))
    hw, base = (h, w), os.path.join(a.out, f"{c['model']}_{a.size}")
    os.makedirs(a.out, exist_ok=True)
    net = deploy_model(at(m["weights"]))
    torch.onnx.export(net, torch.zeros(1, 3, h, w), base + "_raw.onnx", opset_version=17, dynamo=False, do_constant_folding=True,
                      input_names=["image"], output_names=["prob"])
    quant_pre_process(base + "_raw.onnx", base + "_fp32.onnx")
    os.remove(base + "_raw.onnx")
    calib = calibration_images(a.images, a.conditions, c["calibration_images"], c["seed"])
    print(f"calibrating on {len(calib)} images", flush=True)
    quantize_static(base + "_fp32.onnx", base + "_int8.onnx", Reader(calib, hw), quant_format=QuantFormat.QOperator, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    s = {k: session(f"{base}_{k}.onnx", a.threads) for k in ("fp32", "int8")}

    worst = 0.0
    for p in calib[:c["parity_images"]]:
        x = prepare(cv2.imread(p), hw)
        with torch.no_grad():
            worst = max(worst, float(np.abs(net(torch.from_numpy(x)).numpy() - s["fp32"].run(None, {"image": x})[0]).max()))
    counts = {(k, o): [] for k in s for o in OUTPUTS}
    for _, _, img, ego, road, ok, _ in V.val_frames(a.val):
        for k, sess in s.items():
            prob = full_size(sess.run(None, {"image": prepare(img, hw)})[0][0], img.shape[:2])
            for q, gt, o in zip(prob, (ego, road), OUTPUTS):
                q = q >= m[o]
                counts[k, o].append([(q & gt & ok).sum(), (q & ~gt & ok).sum(), (~q & gt & ok).sum()])
    gain = {o: V.paired_gain(np.array(counts["fp32", o]), np.array(counts["int8", o]), g["p8_test"]["bootstrap"]) for o in OUTPUTS}
    checks = {"onnx_matches_pytorch": worst < c["max_parity_diff"],
              **{f"int8_{o}": gain[o]["gain_points"] >= -c["max_int8_loss_points"] for o in OUTPUTS}}
    res = {"model": c["model"], "weights_sha256": m["sha256"], "max_probability_difference": float(f"{worst:.2g}"),
           "int8_against_fp32_val": gain, "files": {}, "checks": {k: "PASS" if v else "FAIL" for k, v in checks.items()}}
    for k in s:
        with open(f"{base}_{k}.onnx", "rb") as fh:
            b = fh.read()
        res["files"][k] = {"mb": round(len(b) / 1e6, 1), "sha256": hashlib.sha256(b).hexdigest()}
    update_results(a.results, {f"export_{a.size}": res})
    print({"max_diff": worst, **{o: gain[o] for o in OUTPUTS}, **res["checks"]})


if __name__ == "__main__":
    main()
