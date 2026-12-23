"""pick extra night clips for evaluation by a fixed rule."""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import re

from labelling.ingest.training_clips import clip_time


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
