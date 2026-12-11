"""P1 Test 3 (learnability) scorer: the Bengaluru-trained model against hand-labelled METEOR ego lanes.

Scored pixels, per frame (fixed in configs/gates.yaml before any prediction is looked at):
  * band: pixels whose ray meets the road plane between eval_min_depth_m and eval_max_depth_m (the clip's
    ground normal and camera height); everything else is out of the IoU / area terms;
  * minus METEOR's annotated road users and the ego bonnet (ignore in training too), pixels outside the
    source image and the cropped bottom band.
Metrics, pooled over all labelled frames (per-frame values are reported too):
  * ego IoU = sum(pred & hand) / sum(pred | hand) over scored pixels           (>= min_cross_city_ego_iou)
  * area ratio = sum(pred) / sum(hand) over scored pixels               (min_area_ratio..max_area_ratio)
  * sky positives = share of valid pixels above the ground horizon predicted ego (< max_sky_positive_fraction)
    ("sky" is taken as everything above the ground plane's horizon line: none of it can be ego lane).

With ``--set eval`` (the learnability evaluation set, hand-labelled as the driven path) the quotas are
eval_frames_day / eval_frames_night, and the IoU check uses a tolerance: pixels within eval_tolerance_m to
either side of the hand corridor (the same clicks, widened) are left out of the union, so a prediction that
drifts sideways by less than the tolerance is not counted wrong. Strict IoU is always reported as well.
``--set test3`` (default) is the original Test 3 rule, without tolerance.

  python eval/p1_learnability.py --model runs/p1_train/bengaluru_ego/final.pt --frames data/p1_test3 \
      --out runs/p1_test3
  python eval/p1_learnability.py --set eval --model runs/p1_train/mixed_ego/final.pt --frames data/p1_eval data/p1_eval_night \
      --out runs/p1_eval/mixed
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "training"))
from p1_model import build_model, predict_prob  # noqa: E402


def load_gates() -> dict:
    with open(os.path.join(HERE, "..", "configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    return {**g["p1_kill_switches"]["learnability"], "size": (g["deployment"]["input_width"], g["deployment"]["input_height"])}


def ground_depth(K: np.ndarray, n_up: np.ndarray, h: float, shape: tuple[int, int]) -> np.ndarray:
    """Forward distance (camera z, m) where each pixel's ray meets the road plane; inf above the horizon."""
    H, W = shape
    n = np.asarray(n_up, dtype=float) / np.linalg.norm(n_up)
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d < -1e-6, -h / d, np.inf)
    return t  # rays have z = 1, so t is the forward depth


def frame_masks(z: dict, lg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(scored band, above-horizon valid pixels)."""
    valid = z["valid"].astype(bool) & ~z["obstacle"].astype(bool) & ~z["hood"].astype(bool)
    valid[int(z["rows"][1]):] = False
    H, W = valid.shape
    depth = ground_depth(z["K"], z["n_up"], float(z["h"]), (H, W))
    band = valid & (depth >= lg["eval_min_depth_m"]) & (depth <= lg["eval_max_depth_m"])
    sky = z["valid"].astype(bool) & (np.arange(H)[:, None] < np.asarray(z["horizon"])[None, :])
    return band, sky


def set_rules(lg: dict, which: str) -> tuple[int, int, float]:
    """(day quota, night quota, tolerance m) of a frame set."""
    if which == "eval":
        return lg["eval_frames_day"], lg["eval_frames_night"], float(lg["eval_tolerance_m"])
    return lg["test_frames_day"], lg["test_frames_night"], 0.0


def tolerance_band(z: dict, clicks: list, width_m: float, tol_m: float) -> np.ndarray:
    """Pixels within ``tol_m`` either side of the hand corridor: the same clicked path, widened."""
    shape = z["valid"].shape
    if tol_m <= 0 or not clicks:
        return np.zeros(shape, bool)
    import hand_label_ego as HL  # lazy: hand_label_ego imports this module
    K, n_up, h = z["K"], z["n_up"], float(z["h"])
    pts = [p for p in (HL.ground_point(K, n_up, h, tuple(c)) for c in clicks) if p is not None]
    return HL.corridor_mask(shape, K, n_up, h, pts, width_m + 2 * tol_m).astype(bool)


def combine_sets(dirs: list[str]) -> tuple[list[dict], dict, dict]:
    """(order rows, hand log, name -> folder) over one or more frame folders; folder k's draw order comes
    after folder k-1's, so the first labelled frames of a condition are taken folder by folder."""
    order, log, where = [], {}, {}
    for k, d in enumerate(dirs):
        lp = os.path.join(d, "hand", "log.json")
        part = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
        with open(os.path.join(d, "order.csv"), encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if r["name"] in where:
                    raise SystemExit(f"frame {r['name']} is in two folders")
                where[r["name"]] = d
                order.append(dict(r, order=str(k * 1_000_000 + int(r["order"]))))
        log.update(part)
    return order, log, where


def first_labelled(order: list[dict], log: dict, n_day: int, n_night: int) -> list[str]:
    """The test set: the first n_day day and n_night night frames labelled (and scorable), in draw order."""
    out = []
    for cond, n in (("day", n_day), ("night", n_night)):
        out += [r["name"] for r in sorted(order, key=lambda r: int(r["order"]))
                if r["condition"] == cond and log.get(r["name"], {}).get("status") == "labelled"][:n]
    return out


def score(per_frame: list[dict], lg: dict) -> dict:
    I = sum(f["inter"] for f in per_frame)
    U = sum(f["union"] for f in per_frame)
    P = sum(f["pred_px"] for f in per_frame)
    L = sum(f["hand_px"] for f in per_frame)
    S = sum(f["sky_pos"] for f in per_frame)
    N = sum(f["sky_px"] for f in per_frame)
    res = {"frames": len(per_frame), "ego_iou": I / max(U, 1), "area_ratio": P / max(L, 1), "sky_pos_frac": S / max(N, 1),
           "frame_iou_median": float(np.median([f["iou"] for f in per_frame])) if per_frame else None}
    if all("union_strict" in f for f in per_frame):  # tolerance used: report strict IoU too
        res["ego_iou_strict"] = I / max(sum(f["union_strict"] for f in per_frame), 1)
    res["checks"] = {
        "ego_iou": res["ego_iou"] >= lg["min_cross_city_ego_iou"],
        "area_ratio": lg["min_area_ratio"] <= res["area_ratio"] <= lg["max_area_ratio"],
        "sky_positives": res["sky_pos_frac"] < lg["max_sky_positive_fraction"],
        "frame_count": len(per_frame) >= lg.get("_quota", lg["test_frames_day"] + lg["test_frames_night"]),
    }
    res["pass"] = all(res["checks"].values())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--frames", nargs="+", required=True,
                    help="p1_test3_frames.py folder(s) with hand/ labels; several folders count as one set, in the given order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5, help="ego probability threshold (fixed, not tuned)")
    ap.add_argument("--set", choices=["test3", "eval"], default="test3", help="which frame set's rules apply")
    a = ap.parse_args()
    lg = load_gates()
    n_day, n_night, tol = set_rules(lg, a.set)
    lg["_quota"] = n_day + n_night
    sys.path.insert(0, os.path.join(HERE, "..", "labelling"))
    from ego_labels import load_label_gates
    width = load_label_gates()["ego_width_m"]
    order, log, where = combine_sets(a.frames)
    names = first_labelled(order, log, n_day, n_night)
    skipped = {k: v.get("reason") for k, v in log.items() if v["status"] == "skipped"}
    model = build_model(augment=True)
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    per = []
    for n in names:
        img = cv2.imread(os.path.join(where[n], n + ".jpg"))
        hand = cv2.imread(os.path.join(where[n], "hand", n + ".png"), cv2.IMREAD_UNCHANGED) == 1
        z = dict(np.load(os.path.join(where[n], n + ".npz")))
        band, sky = frame_masks(z, lg)
        prob = predict_prob(model, img, lg["size"])
        pred = prob >= a.threshold
        tolb = tolerance_band(z, log[n].get("clicks", []), width, tol) & ~hand
        f = {"name": n, "condition": log[n]["condition"],
             "inter": int((pred & hand & band).sum()), "union": int(((pred | hand) & band & ~tolb).sum()),
             "pred_px": int((pred & band).sum()), "hand_px": int((hand & band).sum()),
             "sky_pos": int((pred & sky).sum()), "sky_px": int(sky.sum())}
        if tol > 0:
            f["union_strict"] = int(((pred | hand) & band).sum())
        f["iou"] = f["inter"] / max(f["union"], 1)
        f["area_ratio"] = f["pred_px"] / max(f["hand_px"], 1)
        per.append(f)
        ov = img.copy()
        ov[~band] = (ov[~band] * 0.5).astype(np.uint8)
        ov[hand & band] = (0.5 * ov[hand & band] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        e = cv2.morphologyEx(pred.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        ov[e] = (255, 0, 255)
        cv2.putText(ov, f"{n} IoU {f['iou']:.2f} area x{f['area_ratio']:.2f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, "overlays", n + ".jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
    res = score(per, lg)
    res["skipped"] = skipped
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0].keys()))
        w.writeheader()
        w.writerows(per)
    with open(os.path.join(a.out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    for cond in ("day", "night"):
        sub = [f for f in per if f["condition"] == cond]
        if sub:
            s = score(sub, lg)
            print(f"  {cond}: {len(sub)} frames, IoU {s['ego_iou']:.3f}"
                  + (f" (strict {s['ego_iou_strict']:.3f})" if "ego_iou_strict" in s else "")
                  + f", area ratio {s['area_ratio']:.2f}, sky {s['sky_pos_frac']:.4f}")
    if "ego_iou_strict" in res:
        print(f"tolerance {tol} m each side; strict IoU {res['ego_iou_strict']:.3f} (reported, not the check)")
    print(f"ego IoU {res['ego_iou']:.3f} (>= {lg['min_cross_city_ego_iou']}), area ratio {res['area_ratio']:.2f} "
          f"({lg['min_area_ratio']}-{lg['max_area_ratio']}), sky positives {res['sky_pos_frac']:.4f} "
          f"(< {lg['max_sky_positive_fraction']}), frames {res['frames']} (skipped {len(skipped)}): "
          f"{'PASS' if res['pass'] else 'FAIL'}")
    print(f"overlays (green = hand, magenta = model outline, dark = not scored) -> {a.out}/overlays")


if __name__ == "__main__":
    main()
