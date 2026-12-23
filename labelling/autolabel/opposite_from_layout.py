"""opposite lane labels from a clip's road layout tag, ego strip and road."""
from __future__ import annotations

import argparse
import json
import os
import random

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
from labelling.autolabel.ego_lane import IGNORE, load_gates, load_label_gates


def strip_edges(ego: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H, W = ego.shape
    on = ego == 1
    rows = np.flatnonzero(on.any(1))
    left, right = np.full(H, -1.0), np.full(H, -1.0)
    if len(rows):
        span = np.arange(rows[0], rows[-1] + 1)
        left[span] = np.interp(span, rows, np.argmax(on[rows], axis=1))
        right[span] = np.interp(span, rows, W - 1 - np.argmax(on[rows, ::-1], axis=1))
    return left, right


# 0 not opposite, 1 opposite, 255 ignore
def opposite_label(ego: np.ndarray, road: np.ndarray, above: np.ndarray, positive: bool, undecided: bool = False,
                   margin: float = 0.0) -> np.ndarray:
    out = np.full(ego.shape, IGNORE, np.uint8)
    left, edge = strip_edges(ego)
    if not (edge >= 0).any() or not (road == 1).any():
        return out
    x = np.arange(ego.shape[1])[None, :]
    known = edge[:, None] >= 0
    right = known & (x > edge[:, None])
    if positive:
        out[road == 0] = 0
        lane = right & (road == 1)
        last = np.where(lane.any(1), ego.shape[1] - 1 - np.argmax(lane[:, ::-1], axis=1), -1)[:, None]
        lane |= right & (x < last) & (road == IGNORE) & (ego != IGNORE)
        out[lane] = np.where(x > (edge + margin * (edge - left + 1))[:, None], 1, IGNORE)[lane]
    elif not undecided:
        own = np.cumsum(right & (road != 1), axis=1) == 0
        out[right & own] = 0
    out[known & ~right & (road != IGNORE)] = 0
    out[ego == 1] = 0
    out[above] = 0
    return out


def lane_margin(c: dict) -> float:
    w = load_label_gates()["ego_width_m"]
    return (c["lane_width_m"] - w) / 2 / w


def layout_flags(layout: str, condition: str, c: dict) -> tuple[bool, bool] | None:
    if layout in c["positive_layouts"]:
        return True, False
    return (False, condition in c["undecided_conditions"]) if layout in c["negative_layouts"] else None


def label_quality(pairs: list[tuple[np.ndarray, np.ndarray, np.ndarray]], c: dict) -> dict:
    tp = pos = hand_px = wrong = 0
    for lab, hand, ok in pairs:
        tp += (hand & ok & (lab == 1)).sum()
        pos += (ok & (lab == 1)).sum()
        wrong += (hand & ok & (lab == 0)).sum()
        hand_px += (hand & ok).sum()
    r = {"frames": len(pairs), "precision": round(float(tp / max(pos, 1)), 4), "recall": round(float(tp / max(hand_px, 1)), 4),
         "opposite_marked_not": round(float(wrong / max(hand_px, 1)), 4)}
    ok = (r["precision"] >= c["min_precision"] and r["recall"] >= c["min_recall"]
          and r["opposite_marked_not"] <= c["max_opposite_marked_not"])
    return {**r, "result": "PASS" if ok else "FAIL"}


def cmd_check(a, g: dict) -> None:
    import torch
    from evaluation import score_model as V
    from labelling.autolabel import road as L
    from labelling.handlabel.frame_tool import decode
    from labelling.autolabel.label_report import update_results
    from labelling.autolabel.road_classifier import fill, score_map
    c, p6, vc = g["p9_layout"], L.cfg(), g["p8_ego_road"]["version_c"]
    w, dino, width = np.load(a.probe)["w"], L.Dino(p6["model"], p6["input_hw"]), load_label_gates()["ego_width_m"]
    pairs, cond = [], []
    for n, cnd, img, _, _, ok, _ in V.val_frames(a.val):
        hand = decode(cv2.imread(os.path.join(a.val, "hand", n + ".png"), cv2.IMREAD_UNCHANGED))["opposite"]
        if n in c["val_across_median"] or not (hand & ok).any():
            continue
        z = np.load(os.path.join(a.val, n + ".npz"))
        geo, (H, W) = (z["K"], z["n_up"], float(z["h"])), hand.shape
        ground, dist, f = L.below_horizon(z["horizon"], H), L.ground_distance(z["K"], z["n_up"], float(z["h"]), H, W), dino([img])
        foot = L.straight_corridor(*geo, H, W, width) & ok
        seed = L.seed_mask(foot, dist, p6["seed_range_m"], p6["seed_central_fraction"])
        sd, gp = (torch.from_numpy(L.patch_fraction(m, dino.grid).ravel() >= 0.5)[None].to(f.device) for m in (seed, ground & ok))
        sim, info = L.clip_similarity(f, sd, gp, {**p6, "min_seed_patches": 1})
        road = (np.where(foot, 1, IGNORE).astype(np.uint8) if sim is None else
                L.road_label(sim.reshape(dino.grid), info["t_hi"], info["t_lo"], img, ground, ~ok, p6))
        road = fill(road, ok & ground, score_map(f[0].cpu().numpy(), w, dino.grid, (H, W)), vc["road_min_score"], vc["not_road_max_score"])
        ego = np.where(ok, foot & (dist <= load_label_gates()["ego_path_m"]), IGNORE).astype(np.uint8)
        ego, road, _ = L.demote(ego, road)
        pairs.append((opposite_label(ego, road, ~ground, True, margin=lane_margin(c)), hand, ok & ground))
        cond.append(cnd)
    res = {**label_quality(pairs, c["label_check"]),
           "by_condition": {k: label_quality([p for p, x in zip(pairs, cond) if x == k], c["label_check"]) for k in sorted(set(cond))}}
    for v in res["by_condition"].values():
        v.pop("result")
    update_results(a.results, {"layout_label_check": res})
    print(json.dumps(res, indent=1))
    if res["result"] != "PASS":
        raise SystemExit("the opposite-lane labels fail their check: do not train")


def cmd_sheet(a, g: dict) -> None:
    from training.dataset import EgoRoad, frame_list
    rows = frame_list(a.manifest, a.conditions, a.ego_exclude, a.layout, g["p9_layout"])
    data, rng = EgoRoad(a.images, a.ego, a.road, rows, (768, 448), 0), random.Random(a.seed)
    groups: dict[str, dict[str, list[dict]]] = {}
    for r in rows:
        groups.setdefault(f"{r['layout']} {r['group']}", {}).setdefault(r["clip"], []).append(r)
    lines = []
    for key in sorted(groups):
        tiles = []
        for clip in rng.sample(sorted(groups[key]), min(6, len(groups[key]))):
            r = rng.choice(groups[key][clip])
            img, lab = cv2.imread(os.path.join(a.images, r["name"] + ".jpg")), data.labels(r)[2]
            for v, col in ((0, (255, 80, 0)), (1, (0, 0, 255)), (IGNORE, (128, 128, 128))):
                img[lab == v] = (0.65 * img[lab == v] + 0.35 * np.array(col)).astype(np.uint8)
            cv2.putText(img, key, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (400, 227), interpolation=cv2.INTER_AREA))
        lines.append(np.hstack(tiles + [np.zeros_like(tiles[0])] * (6 - len(tiles))))
    os.makedirs(os.path.dirname(a.sheet), exist_ok=True)
    cv2.imwrite(a.sheet, np.vstack(lines))
    print(f"{len(lines)} groups -> {a.sheet}")


def main() -> None:
    at = lambda *p: os.path.join(ROOT, *p)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "sheet"])
    ap.add_argument("--val", default=at("data", "p5_val"))
    ap.add_argument("--probe", default=at("runs", "labels_p8c", "probe.npz"))
    ap.add_argument("--images", default=at("runs", "labels_p4", "images"))
    ap.add_argument("--ego", default=at("runs", "labels_p6", "ego"))
    ap.add_argument("--road", default=at("runs", "labels_p8c", "road"))
    ap.add_argument("--manifest", default=at("runs", "labels_p4", "manifest.csv"))
    ap.add_argument("--conditions", default=at("results", "p5_clip_conditions.csv"))
    ap.add_argument("--ego-exclude", default=at("results", "p6_ego_exclude.csv"))
    ap.add_argument("--layout", default=at("results", "p9_clip_layout.csv"))
    ap.add_argument("--sheet", default=at("runs", "p9", "label_sheet.jpg"))
    ap.add_argument("--results", default=at("results", "p9_opposite_lane.json"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"check": cmd_check, "sheet": cmd_sheet}[a.cmd](a, load_gates())


if __name__ == "__main__":
    main()
