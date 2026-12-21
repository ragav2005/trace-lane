"""P9: opposite-lane output on the 50 validation frames against its limits (configs/gates.yaml, p9_layout.model).

  python eval/p9_eval.py --weights runs/p9/opposite/final.pt --reference runs/p8/c/final.pt     # -> results/p9.json

Reference: version C, whose road labels this model shares. Rule without training: the reference's road right of its ego
lane, in every frame. Each output has the threshold with the best pooled IoU on these frames, the same for all models.
The frames with a hand-marked opposite lane are counted, because the IoU depends on how many there are.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p8_eval as V  # noqa: E402

E = V.E


def largest(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return mask if n < 2 else lab == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])


def right_line(mask: np.ndarray, step: int = 4, min_px: int = 8, tol_px: float = 5.0) -> tuple[float, float] | None:
    """Robust line x = a * y + b through the last mask pixel of each row."""
    m = mask[::step]
    y = np.flatnonzero(m.sum(1) >= min_px)
    if len(y) < 5:
        return None
    x = (mask.shape[1] - 1 - np.argmax(m[y][:, ::-1], axis=1)).astype(float)
    y, w = (y * step).astype(float), np.ones(len(y))
    for _ in range(10):
        a, b = np.polyfit(y, x, 1, w=w)
        w = 1 / np.maximum(np.abs(a * y + b - x), tol_px)
    return float(a), float(b)


def rule_prediction(ego: np.ndarray, road: np.ndarray) -> np.ndarray:
    """Road right of the ego lane."""
    road, line = largest(road), right_line(ego)
    if line is None:
        return np.zeros_like(road)
    h, w = road.shape
    return road & (np.arange(w)[None, :] > (line[0] * np.arange(h) + line[1])[:, None])


def tp_fp_fn(pred: np.ndarray, truth: np.ndarray, ok: np.ndarray) -> list[int]:
    return [int((pred & truth & ok).sum()), int((pred & ~truth & ok).sum()), int((~pred & truth & ok).sum())]


def verdict(opposite: dict, against_rule: dict, others: dict, sky: float, c: dict, max_sky: float) -> dict:
    checks = {"opposite_iou": opposite["iou"] >= c["min_iou"], "beats_rule": against_rule["prob_better"] >= c["min_prob_better"],
              **{f"{k}_not_worse": v["gain_ci95"][1] >= 0 for k, v in others.items()}, "sky": sky < max_sky}
    return {"checks": {k: "PASS" if v else "FAIL" for k, v in checks.items()}, "result": "PASS" if all(checks.values()) else "FAIL"}


def main() -> None:
    from p4_labels import update_results
    at = lambda *p: os.path.join(E.ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--reference", default=at("runs", "p8", "c", "final.pt"))
    ap.add_argument("--val", default=at("data", "p5_val"))
    ap.add_argument("--results", default=at("results", "p9.json"))
    a = ap.parse_args()
    with open(at("configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    c, hw, boot = g["p9_layout"], tuple(g["p7_baselines"]["input_hw"]), g["p7_baselines"]["bootstrap"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    new, ref = V.load(a.weights, device), V.load(a.reference, device)
    hists: dict[str, dict[str, list]] = {"new": {}, "ref": {}}
    kept, cond, has, sky_pos, sky_px = [], [], [], 0, 0
    for name, cnd, img, ego, road, ok, sky in V.val_frames(a.val):
        opp = V.hand_opposite(a.val, name)
        for key, model in (("new", new), ("ref", ref)):
            p = V.probs(model, img, hw, device)
            for q, gt, ch in zip(p, (ego, road, opp), V.CHANNELS):
                hists[key].setdefault(ch, []).append(E.hist(q, gt, ok))
            if key == "new":
                sky_pos, sky_px = sky_pos + (p >= 0.5)[:, sky].sum(1), sky_px + int(sky.sum())
            else:
                kept.append((p.astype(np.float16), opp, ok))
        cond.append(cnd)
        has.append(bool((opp & ok).any()))
    if "opposite" not in hists["new"]:
        raise SystemExit(f"{a.weights} has no opposite-lane output")
    h = {k: {ch: np.array(v) for ch, v in d.items()} for k, d in hists.items()}
    thr = {k: {ch: E.best_threshold(v) for ch, v in d.items()} for k, d in h.items()}
    rule = np.array([tp_fp_fn(rule_prediction(p[0] >= thr["ref"]["ego"] / E.BINS, p[1] >= thr["ref"]["road"] / E.BINS), o, ok)
                     for p, o, ok in kept])
    counts = {ch: E.counts(v, thr["new"][ch]) for ch, v in h["new"].items()}
    cond, has = np.array(cond), np.array(has)
    rows = {k: E.row(h["new"]["opposite"][m], thr["new"]["opposite"], boot)
            for k, m in {"all": np.ones(len(has), bool), "with_opposite_lane": has, **{x: cond == x for x in sorted(set(cond))}}.items() if m.any()}
    against = V.paired_gain(rule, counts["opposite"], boot)
    others = {ch: V.paired_gain(E.counts(h["ref"][ch], thr["ref"][ch]), counts[ch], boot) for ch in ("ego", "road")}
    sky = float(np.max(sky_pos) / max(sky_px, 1))
    with open(a.weights, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    res = {"weights_sha256": sha, "frames": len(has), "frames_with_opposite_lane": int(has.sum()),
           "threshold": {ch: v / E.BINS for ch, v in thr["new"].items()}, "opposite": rows,
           "against_rule_without_training": against, "against_version_c": others, "sky_positive": round(sky, 5),
           **verdict(rows["all"], against, others, sky, c["model"], g["training_alarms"]["max_sky_positive_fraction"])}
    update_results(a.results, {"model": res})
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
