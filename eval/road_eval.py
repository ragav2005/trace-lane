"""P7 road scorer: the same inputs, pixels and threshold rule for every model (the baselines now, ours in P8).

Frame sets
  p5_val  the 50 hand-labelled METEOR validation frames; scored pixels as in P5 / P6 (no road users, bonnet, crop)
  idd     IDD val on the virtual camera, three rows: headline (road vs everything else), sensitivity (drivable
          fallback and parking ignored), no_road_users (road users ignored as well, as in our own labels)
Thresholds: the fixed 0.5 (main result) and the one with the best pooled road IoU on p5_val, applied to both sets.
Intervals: 95% bootstrap over frames of the pooled IoU.

  python eval/road_eval.py --name cityscapes_transfer --kind cityscapes --weights weights/PIDNet_S_Cityscapes_val.pt
  python eval/road_eval.py --name idd_supervised --kind road --weights runs/p7/idd_supervised/final.pt
  python eval/road_eval.py --gate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, "training"), os.path.join(ROOT, "labelling")]
from p1_model import build_model, to_tensor  # noqa: E402
from pidnet import PIDNet  # noqa: E402

BINS = 100  # probability histogram; threshold k / BINS


def load_model(kind: str, path: str) -> tuple[torch.nn.Module, int]:
    """(model, index of its road class). ``cityscapes``: the PIDNet authors' 19-class weights, road = class 0."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "road":
        model, idx = build_model(augment=True), 1
        model.load_state_dict(ck["model"])
    else:
        model, idx = PIDNet(m=2, n=3, num_classes=19, planes=32, ppm_planes=96, head_planes=128, augment=True), 0
        sd = {k.removeprefix("model."): v for k, v in ck.get("state_dict", ck).items()}
        model.load_state_dict({k: v for k, v in sd.items() if not k.startswith(("sem_loss.", "sb_loss.", "bd_loss."))})
    return model.eval(), idx


@torch.no_grad()
def road_prob(model, idx: int, bgr: np.ndarray, hw: tuple[int, int], device: str) -> np.ndarray:
    x = to_tensor(cv2.resize(bgr, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR))[None].to(device)
    out = F.interpolate(model(x)[1], size=bgr.shape[:2], mode="bilinear", align_corners=False)
    return torch.softmax(out, 1)[0, idx].cpu().numpy()


def hist(prob: np.ndarray, road: np.ndarray, scored: np.ndarray) -> np.ndarray:
    """(2, BINS) counts of scored pixels by probability bin: row 0 not road, row 1 road."""
    b = np.minimum((prob * BINS + 1e-4).astype(int), BINS - 1)
    return np.stack([np.bincount(b[scored & ~road], minlength=BINS), np.bincount(b[scored & road], minlength=BINS)])


def counts(h: np.ndarray, k: int) -> np.ndarray:
    """(tp, fp, fn) at threshold k / BINS; leading axes of ``h`` are kept."""
    tp, fp = h[..., 1, k:].sum(-1), h[..., 0, k:].sum(-1)
    return np.stack([tp, fp, h[..., 1, :].sum(-1) - tp], -1)


def best_threshold(h: np.ndarray) -> int:
    c = np.array([counts(h.sum(0), k) for k in range(1, BINS)], float)
    return int(np.argmax(c[:, 0] / np.maximum(c.sum(1), 1))) + 1


def row(h: np.ndarray, k: int, n_boot: int) -> dict:
    c = counts(h, k).astype(float)
    tp, fp, fn = c.sum(0)
    draws = np.random.default_rng(0).integers(0, len(c), (n_boot, len(c)))
    b = c[draws].sum(1)
    lo, hi = np.percentile(b[:, 0] / np.maximum(b.sum(1), 1), [2.5, 97.5])
    return {"frames": len(c), "iou": round(tp / max(tp + fp + fn, 1), 4), "iou_ci95": [round(lo, 4), round(hi, 4)],
            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4)}


def p5_val(frames_dir: str):
    from hand_label_p5 import decode
    from p5_testset import scored_mask
    with open(os.path.join(frames_dir, "hand", "log.json"), encoding="utf-8") as fh:
        log = json.load(fh)
    for n, v in sorted(log.items()):
        if v["status"] == "labelled":
            img = cv2.imread(os.path.join(frames_dir, n + ".jpg"))
            hand = decode(cv2.imread(os.path.join(frames_dir, "hand", n + ".png"), cv2.IMREAD_UNCHANGED))["road"]
            yield n, v["condition"], img, {"road": (hand, scored_mask(np.load(os.path.join(frames_dir, n + ".npz"))))}


def idd_rows(lab: np.ndarray) -> dict:
    road, ok = lab == 1, lab != 255
    return {"headline": (road, ok), "sensitivity": (road, ok & (lab != 2)),
            "no_road_users": (road, ok & (lab != 2) & (lab != 3))}


def idd_val(root: str):
    with open(os.path.join(root, "manifest.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "val":
                lab = cv2.imread(os.path.join(root, "labels", r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
                yield r["name"], "all", cv2.imread(os.path.join(root, "images", r["name"] + ".jpg")), idd_rows(lab)


def collect(frames, model, idx, hw, device) -> tuple[dict, list]:
    hs, cond = {}, []
    for name, cnd, img, rows in frames:
        if img is None:
            raise SystemExit(f"{name}: image missing")
        prob = road_prob(model, idx, img, hw, device)
        cond.append(cnd)
        for k, (road, scored) in rows.items():
            hs.setdefault(k, []).append(hist(prob, road, scored))
    if not cond:
        raise SystemExit("no frames to score")
    return {k: np.array(v) for k, v in hs.items()}, cond


def gate(res: dict, c: dict) -> dict:
    sup, tra = (res[k]["threshold_fixed"]["idd"]["headline"]["iou"] for k in ("idd_supervised", "cityscapes_transfer"))
    return {"idd_supervised_road_iou": {"value": sup, "min": c["min_idd_road_iou"],
                                        "result": "PASS" if sup >= c["min_idd_road_iou"] else "FAIL"},
            "gain_over_transfer": {"value": round(sup - tra, 4), "min": c["min_gain_over_transfer"],
                                   "result": "PASS" if sup - tra >= c["min_gain_over_transfer"] else "FAIL"}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name")
    ap.add_argument("--kind", choices=["road", "cityscapes"])
    ap.add_argument("--weights")
    ap.add_argument("--gate", action="store_true", help="only compare the rows already in --results")
    ap.add_argument("--val", default=os.path.join(ROOT, "data", "p5_val"))
    ap.add_argument("--idd", default=os.path.join(ROOT, "data", "virtual", "idd"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "p7.json"))
    a = ap.parse_args()
    from p4_labels import update_results
    with open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        c = yaml.safe_load(fh)["p7_baselines"]
    if a.gate:
        with open(a.results, encoding="utf-8") as fh:
            g = gate(json.load(fh), c)
        update_results(a.results, {"gate": g})
        print(json.dumps(g, indent=1))
        return
    if not (a.name and a.kind and a.weights):
        ap.error("--name, --kind and --weights are needed")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, idx = load_model(a.kind, a.weights)
    model.to(device)
    hw = tuple(c["input_hw"])
    val, cond = collect(p5_val(a.val), model, idx, hw, device)
    sets = {"p5_val": val}
    if os.path.exists(os.path.join(a.idd, "manifest.csv")):
        sets["idd"], _ = collect(idd_val(a.idd), model, idx, hw, device)
    else:
        print(f"{a.idd}: no manifest, IDD not scored")
    k_best = best_threshold(val["road"])
    with open(a.weights, "rb") as fh:
        res = {"weights_sha256": hashlib.sha256(fh.read()).hexdigest(), "input_hw": list(hw)}
    for key, k in (("threshold_fixed", round(c["threshold"] * BINS)), ("threshold_from_p5_val", k_best)):
        res[key] = {"threshold": k / BINS,
                    **{s: {n: row(h, k, c["bootstrap"]) for n, h in hs.items()} for s, hs in sets.items()}}
        for cnd in sorted(set(cond)):
            m = np.array(cond) == cnd
            res[key]["p5_val"][cnd] = row(val["road"][m], k, c["bootstrap"])
    update_results(a.results, {a.name: res})
    print(json.dumps({a.name: res}, indent=1))


if __name__ == "__main__":
    main()
