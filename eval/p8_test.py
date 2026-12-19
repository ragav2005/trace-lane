"""Evaluate the P8 ego + road models and the road baselines on the hand-labelled METEOR frames.

  python eval/p8_test.py --split val      # 50 validation frames -> runs/p8/eval_val/results.json
  python eval/p8_test.py --split test     # 197 test frames      -> results/p8_test.json

Models, thresholds and comparisons are read from configs/gates.yaml (p8_test) and described in PREREGISTRATION.md.
Reports IoU, precision and recall with bootstrap intervals, paired model comparisons, collapse checks and a gallery of
the main model's weakest frames.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p8_eval as V  # noqa: E402
import road_eval as E  # noqa: E402
from track import revision  # noqa: E402


def sha256(path: str) -> str:
    from p5_testset import sha256 as f
    return f(path)


def changed_files(folder: str, hashes: dict[str, str]) -> list[str]:
    """Files that are missing, added or different from their recorded SHA-256."""
    have = {os.path.relpath(os.path.join(d, f), folder) for d, _, fs in os.walk(folder) for f in fs}
    return sorted((have ^ set(hashes)) | {f for f in have & set(hashes) if sha256(os.path.join(folder, f)) != hashes[f]})


def load(m: dict):
    path = os.path.join(E.ROOT, m["weights"])
    if sha256(path) != m["sha256"]:
        raise SystemExit(f"{path} does not match its sha256 in configs/gates.yaml")
    if m["kind"] == "ego_road":
        model = V.build_model(augment=True)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        return model.eval(), 1
    return E.load_model(m["kind"], path)


def ious(c: np.ndarray) -> np.ndarray:
    return c[..., 0] / np.maximum(c.sum(-1), 1)


def compare(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int) -> dict:
    """Second minus first in IoU points, from (frames, 3) counts, resampling in pairs: single frames (this decides the
    verdict) and whole recording days (reported beside it)."""
    def boot(units: list[np.ndarray]) -> tuple[list, float]:
        sa, sb = (np.array([x[u].sum(0) for u in units]) for x in (a, b))
        d = np.random.default_rng(0).integers(0, len(units), (n_boot, len(units)))
        g = 100 * (ious(sb[d].sum(1)) - ious(sa[d].sum(1)))
        return [round(float(x), 2) for x in np.percentile(g, [2.5, 97.5])], round(float((g > 0).mean()), 3)
    ci, p = boot([np.array([i]) for i in range(len(a))])
    day, _ = boot([np.where(groups == g)[0] for g in np.unique(groups)])
    ia, ib = float(ious(a.sum(0))), float(ious(b.sum(0)))
    return {"first": round(ia, 4), "second": round(ib, 4), "gain_points": round(100 * (ib - ia), 2), "ci95": ci,
            "prob_second_better": p, "ci95_by_recording_day": day,
            "verdict": "second better" if ci[0] > 0 else "first better" if ci[1] < 0 else "not decided"}


def run(frames_dir: str, c: dict, hw: tuple[int, int], fixed: float, out_dir: str) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {}
    for k, m in c["models"].items():
        net, idx = load(m)
        models[k] = (net.to(device), idx, m)
    H: dict[tuple[str, str], list] = {}
    sky, sky_px, names, cond, seen = {k: np.zeros(2) for k in models}, 0, [], [], []
    for n, cnd, img, ego, road, ok, up in V.val_frames(frames_dir):
        for k, (net, idx, m) in models.items():
            if m["kind"] == "ego_road":
                p = V.probs(net, img, hw, device)
                H.setdefault((k, "ego"), []).append(E.hist(p[0], ego, ok))
                H.setdefault((k, "road"), []).append(E.hist(p[1], road, ok))
                sky[k] += [(p[i][up] >= m[o]).sum() for i, o in enumerate(("ego", "road"))]
                if k == "a":
                    seen.append(p.astype(np.float16))
            else:
                H.setdefault((k, "road"), []).append(E.hist(E.road_prob(net, idx, img, hw, device), road, ok))
        sky_px += int(up.sum())
        names.append(n)
        cond.append(cnd)
    if not names:
        raise SystemExit("no labelled frames")
    hs, cond = {k: np.array(v) for k, v in H.items()}, np.array(cond)
    day = np.array([re.search(r"REC_\d+_\d+_\d+", n)[0] for n in names])
    sel = {"all": np.ones(len(names), bool), **{x: cond == x for x in sorted(set(cond))}}
    bins = {(k, o): round(c["models"][k][o] * E.BINS) for k, o in hs}
    res = {"frames": {x: int(m.sum()) for x, m in sel.items()}, "models": {}, "comparisons": {}}
    for (k, o), h in hs.items():
        res["models"].setdefault(k, {})[o] = {
            "threshold": bins[k, o] / E.BINS, "main": {x: E.row(h[m], bins[k, o], c["bootstrap"]) for x, m in sel.items()},
            "at_0.5": {x: E.row(h[m], round(fixed * E.BINS), c["bootstrap"]) for x, m in sel.items()}}
    for k, m in c["models"].items():
        if m["kind"] == "ego_road":
            e = E.counts(hs[k, "ego"].sum(0), bins[k, "ego"])
            res["models"][k].update(ego_area_ratio=round(float((e[0] + e[1]) / max(e[0] + e[2], 1)), 3),
                                    sky_positive={o: round(float(sky[k][i] / max(sky_px, 1)), 5) for i, o in enumerate(("ego", "road"))})
    for name, o, a, b in c["comparisons"]:
        res["comparisons"][name] = {"output": o, "models": [a, b],
                                    **compare(*(E.counts(hs[k, o], bins[k, o]).astype(float) for k in (a, b)), day, c["bootstrap"])}
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "histograms.npz"), names=np.array(names), condition=cond,
                        **{f"{k}_{o}": h for (k, o), h in hs.items()})
    worst = {o: np.argsort(ious(E.counts(hs["a", o], bins["a", o]).astype(float)), kind="stable")[:c["gallery_per_output"]].tolist()
             for o in ("road", "ego")}
    res["gallery"] = {o: [names[i] for i in w] for o, w in worst.items()}
    for i, (n, _, img, ego, road, ok, _) in enumerate(V.val_frames(frames_dir)):
        for o, w in worst.items():
            if i in w:
                p, gt, pic = seen[i][0 if o == "ego" else 1] >= c["models"]["a"][o], ego if o == "ego" else road, img.copy()
                for m, col in ((p & gt, (0, 170, 0)), (p & ~gt, (0, 0, 255)), (~p & gt, (255, 80, 0))):
                    m = m & ok
                    pic[m] = (0.55 * pic[m] + 0.45 * np.array(col)).astype(np.uint8)
                cv2.imwrite(os.path.join(out_dir, f"{o}_{w.index(i) + 1:02d}_{n}.jpg"), pic)
    return res


def test_folder() -> str:
    """Path of the test set, after checking its files against results/p5_lockbox.json."""
    with open(os.path.join(E.ROOT, "results", "p5_lockbox.json"), encoding="utf-8") as fh:
        lock = json.load(fh)
    folder = os.path.join(E.ROOT, lock["folder"])
    bad = changed_files(folder, lock["sha256"])
    if bad:
        raise SystemExit(f"{len(bad)} test files do not match their checksums: {bad[:3]}")
    return folder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    split = ap.parse_args().split
    out_dir = os.path.join(E.ROOT, "runs", "p8", f"eval_{split}")
    dst = os.path.join(E.ROOT, "results", "p8_test.json") if split == "test" else os.path.join(out_dir, "results.json")
    if split == "test" and os.path.exists(dst):
        raise SystemExit(f"{dst} already exists")
    with open(os.path.join(E.ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    folder = test_folder() if split == "test" else os.path.join(E.ROOT, "data", "p5_val")
    res = run(folder, g["p8_test"], tuple(g["p7_baselines"]["input_hw"]), g["p7_baselines"]["threshold"], out_dir)
    res["revision"] = revision()
    with open(dst, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
