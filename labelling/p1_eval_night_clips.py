"""Extra night clips for the learnability evaluation set, chosen by a fixed rule (no hand picking).

METEOR has no day/night tag, and the evaluation draw found night frames in only 4 clips. Night clips come in
night drives, so the rule is: every usable-GPS clip whose start lies within ``--window-min`` minutes of a clip
that gave a night candidate (``--night-order``: an order.csv), that has no geometry yet (``--have``: geometry
files) and that no model trained on (``--exclude-clips``). If more than ``--n`` qualify, ``--n`` are drawn
with a fixed seed.

  python labelling/p1_eval_night_clips.py --eligible runs/plan_c/eligible_clips.txt \
      --night-order data/p1_eval/order.csv --have "runs/p1_geometry_labels/*_geometry.npz" ... \
      --exclude-clips runs/p1_test3/meteor_train_clips.txt --n 24 --out runs/p1_test3/eval_night_clips.txt
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import re

from p1_meteor_train_clips import clip_time


def near_night(eligible: list[str], night_clips: list[str], have: set[str], banned: set[str],
               window_min: float, n: int, seed: int) -> list[str]:
    anchors = [clip_time(c) for c in night_clips]
    out = [c for c in eligible if c not in have and c not in banned
           and any(abs((clip_time(c) - t).total_seconds()) <= window_min * 60 for t in anchors)]
    out = sorted(out, key=clip_time)
    if len(out) > n:
        out = sorted(random.Random(seed).sample(out, n), key=clip_time)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eligible", required=True)
    ap.add_argument("--night-order", required=True)
    ap.add_argument("--have", nargs="*", default=[], help="geometry files already made (globs)")
    ap.add_argument("--exclude-clips", default=None)
    ap.add_argument("--window-min", type=float, default=20.0)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eligible = open(a.eligible, encoding="utf-8").read().split()
    with open(a.night_order, encoding="utf-8-sig") as fh:
        night = sorted({r["clip"] for r in csv.DictReader(fh) if r["condition"] == "night"})
    have = {m.group(1) for p in a.have for f in glob.glob(p) if (m := re.search(r"meteor_(.+?)_geometry\.npz$", f))}
    banned = set(open(a.exclude_clips, encoding="utf-8").read().split()) if a.exclude_clips else set()
    picked = near_night(eligible, night, have, banned, a.window_min, a.n, a.seed)
    print(f"night anchor clips: {' '.join(night)}")
    print(f"{len(picked)} clips within {a.window_min:.0f} min of them, without geometry, never trained on")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(picked) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
