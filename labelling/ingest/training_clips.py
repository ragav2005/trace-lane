"""training clips from drives that share nothing with the test frames."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import random


def clip_time(clip: str) -> dt.datetime:
    return dt.datetime.strptime(clip[4:23], "%Y_%m_%d_%H_%M_%S")


def sessions(clips: list[str], gap_min: float) -> list[list[str]]:
    order = sorted(set(clips), key=clip_time)
    out: list[list[str]] = []
    for c in order:
        if out and (clip_time(c) - clip_time(out[-1][-1])).total_seconds() <= gap_min * 60:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def pick(eligible: list[str], test_clips: list[str], n: int, per_session: int, gap_min: float,
         seed: int) -> tuple[list[str], list[list[str]], list[list[str]]]:
    test = set(test_clips)
    allsess = sessions(list(eligible) + list(test), gap_min)
    excluded = [s for s in allsess if test & set(s)]
    free = [[c for c in s if c in set(eligible)] for s in allsess if not test & set(s)]
    rng = random.Random(seed)
    pools = [rng.sample(s, min(per_session, len(s))) for s in free]
    rng.shuffle(pools)
    picked: list[str] = []
    while len(picked) < n and any(pools):
        for p in pools:
            if p and len(picked) < n:
                picked.append(p.pop(0))
    return sorted(picked, key=clip_time), free, excluded


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eligible", required=True, help="usable-GPS METEOR clips, one per line or space separated")
    ap.add_argument("--test-order", required=True, help="Test 3 order.csv (column 'clip')")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--per-session", type=int, default=4)
    ap.add_argument("--gap-min", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eligible = open(a.eligible, encoding="utf-8").read().split()
    with open(a.test_order, encoding="utf-8-sig") as fh:
        test = sorted({r["clip"] for r in csv.DictReader(fh)})
    picked, free, excluded = pick(eligible, test, a.n, a.per_session, a.gap_min, a.seed)
    print(f"{len(eligible)} eligible clips; {len(free) + len(excluded)} sessions (gap > {a.gap_min:.0f} min)")
    print(f"excluded: {len(excluded)} sessions holding the {len(test)} Test 3 candidate clips "
          f"({sum(len(s) for s in excluded)} clips)")
    print(f"free: {len(free)} sessions, {sum(len(s) for s in free)} clips -> picked {len(picked)} "
          f"(<= {a.per_session} per session, seed {a.seed})")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(picked) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
