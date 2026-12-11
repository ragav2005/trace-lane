"""P1 Test 3 (learnability): draw the METEOR test frames and save what the hand-label tool and the scorer need.

Frames come from METEOR clips whose geometry passed Plan C acceptance (so the clip's camera height and
ground normal, which the hand-label tool uses to give the corridor its width, are trusted). The model is
trained on Bengaluru only, so any METEOR clip is unseen by it.

The draw is fixed in advance: a seeded, ordered list of 2 x n candidates, at most ``--per-clip`` per clip,
day and night quotas filled in order. The labeller works down the list; a frame skipped as unlabellable is
replaced by the next one of the same condition, never by choice. Per frame this writes:

  <name>.jpg          virtual-camera image (960 x 544)
  <name>_future.jpg   the same view 2 s later (to see where the car actually went), half size
  <name>.npz          K, ground normal, camera height, valid mask, road-user / bonnet masks, crop rows
  order.csv           draw order, clip, frame, condition, brightness

  python labelling/p1_test3_frames.py --geometry "runs/p1_geometry_labels/*_geometry.npz" --out data/p1_test3
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random

import cv2
import numpy as np

from ego_labels import ClipGeometry, accept_clip, brightness, horizon_rows, load_label_gates


def draw_order(cands: dict[str, list[tuple[int, str]]], n_day: int, n_night: int, per_clip: int, seed: int,
               reserve: int = 2) -> list[tuple[str, int, str]]:
    """Ordered (clip, frame index, condition) list: ``reserve`` x the quota of each condition, clips take
    turns, at most ``per_clip`` frames of a clip in the list."""
    rng = random.Random(seed)
    out: list[tuple[str, int, str]] = []
    for cond, quota in (("day", n_day), ("night", n_night)):
        pools = {c: [f for f, k in v if k == cond] for c, v in sorted(cands.items())}
        for p in pools.values():
            rng.shuffle(p)
        clips = [c for c in sorted(pools) if pools[c]]
        rng.shuffle(clips)
        used = {c: sum(1 for x in out if x[0] == c) for c in clips}
        picked = 0
        while picked < reserve * quota and any(pools[c] and used[c] < per_clip for c in clips):
            for c in clips:
                if picked >= reserve * quota:
                    break
                if pools[c] and used[c] < per_clip:
                    out.append((c, pools[c].pop(), cond))
                    used[c] += 1
                    picked += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geometry", nargs="+", required=True, help="METEOR *_geometry.npz (globs allowed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-day", type=int, default=15)
    ap.add_argument("--n-night", type=int, default=5)
    ap.add_argument("--per-clip", type=int, default=2)
    ap.add_argument("--min-gap-s", type=float, default=2.0, help="candidate frames this far apart in a clip")
    ap.add_argument("--future-s", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--exclude-order", nargs="*", default=[],
                    help="order.csv files of earlier frame sets: their frames (and --exclude-gap-s around them) are not drawn")
    ap.add_argument("--exclude-gap-s", type=float, default=10.0)
    ap.add_argument("--exclude-clips", default=None,
                    help="text file of clip names never to draw from (e.g. training clips)")
    a = ap.parse_args()
    taken: dict[str, list[float]] = {}
    for p in a.exclude_order:
        with open(p, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                taken.setdefault(r["clip"], []).append(float(r["t_s"]))
    banned = set(open(a.exclude_clips, encoding="utf-8").read().split()) if a.exclude_clips else set()
    night = load_label_gates()["night_brightness_max"]
    geoms: dict[str, ClipGeometry] = {}
    for p in sorted(set(sum((glob.glob(x) for x in a.geometry), []))):
        g = ClipGeometry(p)
        if g.dataset != "meteor" or g.clip in geoms or g.clip in banned:
            continue
        with open(g.report_json, encoding="utf-8") as fh:
            ok, failed = accept_clip(g, json.load(fh))
        if ok and g.ok():
            geoms[g.clip] = g
        else:
            print(f"{g.clip}: not accepted ({','.join(failed)}); not a test clip")
    if not geoms:
        raise SystemExit("no accepted METEOR clip")
    # candidates: poses >= min_gap apart with a future frame inside the clip; day/night from brightness
    cands: dict[str, list[tuple[int, str]]] = {}
    for c, g in geoms.items():
        idx, last_t = [], -1e9
        for i, t in enumerate(g.ts):
            near = any(abs(t - u) < a.exclude_gap_s for u in taken.get(c, []))
            if t - last_t >= a.min_gap_s and t + a.future_s <= g.ts[-1] and not near:
                idx.append(i)
                last_t = t
        cands[c] = []
        for i, frame in g.iter_frames(idx):
            cands[c].append((i, "night" if brightness(frame, g.valid) <= night else "day"))
    order = draw_order(cands, a.n_day, a.n_night, a.per_clip, a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for k, (c, i, cond) in enumerate(order, 1):
        g = geoms[c]
        j = int(np.searchsorted(g.ts, g.ts[i] + a.future_s))
        got = dict(g.iter_frames(sorted({i, j})))
        frame, fut = got.get(i), got.get(j)
        if frame is None or fut is None:
            continue
        name = f"{k:03d}_{c}_{int(g.frame_idx[i]):06d}"
        obst, hood, _ = g.obstacle_mask(i)
        cv2.imwrite(os.path.join(a.out, name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(a.out, name + "_future.jpg"), cv2.resize(fut, (g.W // 2, g.H // 2)),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
        np.savez_compressed(os.path.join(a.out, name + ".npz"), K=g.K, n_up=g.n_up, h=np.float64(g.h),
                            valid=g.valid, obstacle=obst, hood=hood, rows=g.rows,
                            horizon=horizon_rows(g.n_up, g.K, g.W))
        rows.append({"order": k, "name": name, "clip": c, "frame": int(g.frame_idx[i]), "t_s": round(float(g.ts[i]), 2),
                     "condition": cond, "brightness": round(brightness(frame, g.valid), 1), "height_m": round(g.h, 3)})
    with open(os.path.join(a.out, "order.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_day = sum(r["condition"] == "day" for r in rows)
    print(f"{len(rows)} ordered candidates ({n_day} day / {len(rows) - n_day} night) from {len(geoms)} clips -> {a.out}")
    print(f"label in order until {a.n_day} day and {a.n_night} night frames are done (hand_label_ego.py)")


if __name__ == "__main__":
    main()
