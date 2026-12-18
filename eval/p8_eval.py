"""P8 scorer for our ego + road model: the P7 road rows plus ego lane, collapse checks and calibration.

  python eval/p8_eval.py score --name a --weights runs/p8/a/final.pt      # -> results/p8.json
  python eval/p8_eval.py compare --first a --second b                     # is B kept? rule in configs/gates.yaml

Road: exactly road_eval.py (frames, pixels, threshold rules, intervals), so the rows compare with results/p7.json.
Ego: IoU on the 50 validation frames over the same scored pixels. Thresholds: 0.5, and the best pooled IoU on the
validation frames for each channel. Temperature: fitted on the road channel of the validation frames.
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
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import road_eval as E  # noqa: E402
from p1_model import build_model, to_tensor  # noqa: E402


@torch.no_grad()
def probs(model, bgr: np.ndarray, hw: tuple[int, int], device: str) -> np.ndarray:
    """(2, H, W): ego and road probability at the image's resolution."""
    x = to_tensor(cv2.resize(bgr, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR))[None].to(device)
    z = F.interpolate(model(x)[1], size=bgr.shape[:2], mode="bilinear", align_corners=False)
    return torch.sigmoid(z)[0].cpu().numpy()


def val_frames(frames_dir: str):
    """name, condition, image, ego, road, scored pixels, valid pixels above the horizon."""
    from hand_label_p5 import decode
    for name, cond, img, rows in E.p5_val(frames_dir):
        road, scored = rows["road"]
        ego = decode(cv2.imread(os.path.join(frames_dir, "hand", name + ".png"), cv2.IMREAD_UNCHANGED))["ego"]
        z = np.load(os.path.join(frames_dir, name + ".npz"))
        sky = z["valid"].astype(bool) & (np.arange(road.shape[0])[:, None] < z["horizon"][None, :])
        yield name, cond, img, ego, road, scored, sky


def quick_scores(model, frames_dir: str, hw: tuple[int, int], device: str) -> dict:
    """Per-epoch log: IoU of both channels at 0.5, log loss, ego area ratio, worst share of sky predicted positive."""
    n = {k: np.zeros(3) for k in ("ego", "road")}
    nll = px = 0.0
    sky_pos, sky_px = np.zeros(2), 0
    for _, _, img, ego, road, scored, sky in val_frames(frames_dir):
        p = probs(model, img, hw, device)
        for q, gt, k in ((p[0], ego, "ego"), (p[1], road, "road")):
            pred = q >= 0.5
            n[k] += [(pred & gt & scored).sum(), (pred & scored).sum(), (gt & scored).sum()]
            nll -= np.log(np.clip(np.where(gt, q, 1 - q), 1e-6, 1))[scored].sum()
            px += scored.sum()
        sky_pos += (p >= 0.5)[:, sky].sum(1)
        sky_px += sky.sum()
    iou = {f"{k}_iou": v[0] / max(v[1] + v[2] - v[0], 1) for k, v in n.items()}
    return {**iou, "log_loss": nll / px, "ego_area_ratio": n["ego"][1] / max(n["ego"][2], 1),
            "sky_positive": float(sky_pos.max() / max(sky_px, 1))}


def temperature(h: np.ndarray) -> dict:
    """Temperature with the lowest log loss, from pooled (2, BINS) counts; calibration error before and after."""
    mid = (np.arange(E.BINS) + 0.5) / E.BINS
    z = np.log(mid / (1 - mid))

    def q(t):
        return 1 / (1 + np.exp(-z / t))

    def nll(t):
        return -(h[1] * np.log(q(t)) + h[0] * np.log(1 - q(t))).sum() / h.sum()

    def ece(p):
        b = np.minimum((p * 10).astype(int), 9)
        n = h.sum(0)
        return sum(abs((n * p)[b == k].sum() - h[1][b == k].sum()) for k in range(10)) / n.sum()
    ts = np.round(np.arange(0.5, 5.01, 0.05), 2)
    t = float(ts[np.argmin([nll(x) for x in ts])])
    return {"temperature": t, "ece_before": round(float(ece(mid)), 4), "ece_after": round(float(ece(q(t))), 4)}


def collect(model, val_dir: str, idd_dir: str, hw, device) -> tuple[dict, dict, list, np.ndarray, int]:
    val, cond = {"ego": [], "road": []}, []
    sky_pos, sky_px = np.zeros(2), 0
    for _, cnd, img, ego, road, scored, sky in val_frames(val_dir):
        p = probs(model, img, hw, device)
        val["ego"].append(E.hist(p[0], ego, scored))
        val["road"].append(E.hist(p[1], road, scored))
        cond.append(cnd)
        sky_pos += (p >= 0.5)[:, sky].sum(1)
        sky_px += int(sky.sum())
    idd: dict[str, list] = {}
    if os.path.exists(os.path.join(idd_dir, "manifest.csv")):
        for _, _, img, rows in E.idd_val(idd_dir):
            p = probs(model, img, hw, device)[1]
            for k, (gt, ok) in rows.items():
                idd.setdefault(k, []).append(E.hist(p, gt, ok))
    else:
        print(f"{idd_dir}: no manifest, IDD not scored")
    return ({k: np.array(v) for k, v in val.items()}, {k: np.array(v) for k, v in idd.items()}, cond,
            sky_pos / max(sky_px, 1), len(cond))


def cmd_score(a, g: dict) -> None:
    from p4_labels import update_results
    c = g["p7_baselines"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(augment=True)
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True)["model"])
    model.to(device).eval()
    val, idd, cond, sky, n = collect(model, a.val, a.idd, tuple(c["input_hw"]), device)
    if n == 0:
        raise SystemExit("no validation frames")
    best = {k: E.best_threshold(h) for k, h in val.items()}
    fixed = round(c["threshold"] * E.BINS)
    with open(a.weights, "rb") as fh:
        res = {"weights_sha256": hashlib.sha256(fh.read()).hexdigest(), "input_hw": c["input_hw"]}
    for key, ks in (("threshold_fixed", {"ego": fixed, "road": fixed}), ("threshold_from_p5_val", best)):
        out = {"threshold": {k: v / E.BINS for k, v in ks.items()}}
        for ch, h in val.items():
            groups = {"all": np.ones(n, bool), **{x: np.array(cond) == x for x in sorted(set(cond))}}
            out[f"p5_val_{ch}"] = {x: E.row(h[m], ks[ch], c["bootstrap"]) for x, m in groups.items()}
        if idd:
            out["idd"] = {k: E.row(h, ks["road"], c["bootstrap"]) for k, h in idd.items()}
            if os.path.exists(a.p7):
                with open(a.p7, encoding="utf-8") as fh:
                    sup = json.load(fh)["idd_supervised"][key]["idd"]
                out["idd_percent_of_supervised"] = {k: round(100 * v["iou"] / sup[k]["iou"], 1) for k, v in out["idd"].items()}
        res[key] = out
    ec = E.counts(val["ego"].sum(0), fixed)
    ratio, al = float((ec[0] + ec[1]) / max(ec[0] + ec[2], 1)), g["training_alarms"]
    res["collapse"] = {"ego_area_ratio": round(ratio, 3), "sky_positive": {"ego": round(float(sky[0]), 5), "road": round(float(sky[1]), 5)},
                       "result": "PASS" if ratio <= al["max_pred_to_label_area_ratio"]
                       and sky.max() < al["max_sky_positive_fraction"] else "FAIL"}
    res["calibration_road"] = temperature(val["road"].sum(0))
    os.makedirs(a.per_frame, exist_ok=True)
    np.savez_compressed(os.path.join(a.per_frame, a.name + ".npz"), ego=val["ego"], road=val["road"], condition=np.array(cond))
    update_results(a.results, {a.name: res})
    print(json.dumps({a.name: res}, indent=1))


def keep_second(a: dict, b: dict, rule: dict, n_boot: int) -> dict:
    """Both models at their own validation threshold (same rule for each). Frames are resampled in pairs."""
    def pooled(h, k):
        c = E.counts(h, k).astype(float)
        return c, c.sum(0)[0] / c.sum()
    res = {}
    for ch in ("road", "ego"):
        (ca, ia), (cb, ib) = (pooled(x[ch], E.best_threshold(x[ch])) for x in (a, b))
        d = np.random.default_rng(0).integers(0, len(ca), (n_boot, len(ca)))
        sa, sb = ca[d].sum(1), cb[d].sum(1)
        gain = 100 * (sb[:, 0] / sb.sum(1) - sa[:, 0] / sa.sum(1))
        res[ch] = {"first": round(ia, 4), "second": round(ib, 4), "gain_points": round(100 * (ib - ia), 2),
                   "gain_ci95": [round(x, 2) for x in np.percentile(gain, [2.5, 97.5])], "prob_better": round(float((gain > 0).mean()), 3)}
    r, e = res["road"], res["ego"]
    res["keep_second"] = bool(r["gain_points"] >= rule["min_gain_points"] and r["prob_better"] >= rule["min_prob_better"]
                              and e["gain_points"] >= -rule["max_ego_loss_points"])
    return res


def cmd_compare(a, g: dict) -> None:
    from p4_labels import update_results
    x, y = (dict(np.load(os.path.join(a.per_frame, n + ".npz"))) for n in (a.first, a.second))
    res = keep_second(x, y, g["p8_ego_road"]["second_round"], g["p7_baselines"]["bootstrap"])
    update_results(a.results, {f"compare_{a.first}_{a.second}": res})
    print(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["score", "compare"])
    ap.add_argument("--name")
    ap.add_argument("--weights")
    ap.add_argument("--first", default="a")
    ap.add_argument("--second", default="b")
    ap.add_argument("--val", default=os.path.join(E.ROOT, "data", "p5_val"))
    ap.add_argument("--idd", default=os.path.join(E.ROOT, "data", "virtual", "idd"))
    ap.add_argument("--results", default=os.path.join(E.ROOT, "results", "p8.json"))
    ap.add_argument("--p7", default=os.path.join(E.ROOT, "results", "p7.json"))
    ap.add_argument("--per-frame", default=os.path.join(E.ROOT, "runs", "p8", "per_frame"))
    a = ap.parse_args()
    if a.cmd == "score" and not (a.name and a.weights):
        ap.error("score needs --name and --weights")
    with open(os.path.join(E.ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    (cmd_score if a.cmd == "score" else cmd_compare)(a, g)


if __name__ == "__main__":
    main()
