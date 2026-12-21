"""P9: tag each training clip by its road layout. The tags decide where automatic opposite-lane labels are made.

  python labelling/tag_two_way.py list             # image names to copy, six per clip
  python labelling/tag_two_way.py tag              # keys below; saved after every clip, can be stopped and resumed
  python labelling/tag_two_way.py check            # counts, and a comparison with the clips that have oncoming tracks

Keys:  t  two-way road without a divider (oncoming traffic uses the same carriageway)
       d  divider or median, and the far carriageway can be seen
       n  no opposite lane in view: one-way road, or the far side is hidden
       m  mixed (the layout changes within the clip) or unsure
       b  back one clip        q  save and quit
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_labels import read_manifest  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEYS = {"t": "two_way", "d": "divided", "n": "none", "m": "mixed"}
COLS = ["dataset", "clip", "layout"]
TILE = (560, 317)


def pick_frames(rows: list[dict], n: int) -> dict[tuple[str, str], list[str]]:
    """(dataset, clip) -> ``n`` image names spread evenly over the clip's training frames, in time order."""
    clips: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        clips.setdefault((r["dataset"], r["clip"]), []).append(r)
    out = {}
    for k, v in sorted(clips.items()):
        v.sort(key=lambda r: int(r["frame"]))
        idx = np.unique(np.linspace(0, len(v) - 1, n).round().astype(int))
        out[k] = [v[i]["name"] for i in idx]
    return out


def read_tags(path: str) -> dict[tuple[str, str], str]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        return {(r["dataset"], r["clip"]): r["layout"] for r in csv.DictReader(fh)}


def write_tags(path: str, tags: dict[tuple[str, str], str]) -> None:
    with open(path + ".part", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLS)
        w.writerows([*k, v] for k, v in sorted(tags.items()))
    os.replace(path + ".part", path)


def page(folder: str, names: list[str], head: str) -> np.ndarray:
    tiles = []
    for n in names:
        img = cv2.imread(os.path.join(folder, n + ".jpg"))
        if img is None:
            raise SystemExit(f"missing image {n}.jpg in {folder}")
        tiles.append(cv2.resize(img, TILE, interpolation=cv2.INTER_AREA))
    while len(tiles) % 3:
        tiles.append(np.zeros((TILE[1], TILE[0], 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    bar = np.zeros((64, grid.shape[1], 3), np.uint8)
    for y, text in ((24, head), (52, "t two-way, no divider | d divider, far side visible | n no opposite lane in view | m mixed or unsure | b back | q quit")):
        cv2.putText(bar, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, grid])


def cmd_list(a) -> None:
    for names in pick_frames(read_manifest(a.labels), a.frames).values():
        print("\n".join(names))


def cmd_tag(a) -> None:
    frames = pick_frames(read_manifest(a.labels), a.frames)
    tags, clips = read_tags(a.csv), list(frames)
    i = next((j for j, k in enumerate(clips) if k not in tags), len(clips))
    win = "road layout"
    while i < len(clips):
        k = clips[i]
        cv2.imshow(win, page(a.images, frames[k], f"{i + 1}/{len(clips)}  {k[1]}  tag: {tags.get(k, '-')}"))
        key = chr(cv2.waitKey(0) & 0xFF)
        if key == "q":
            break
        if key == "b":
            i = max(i - 1, 0)
        elif key in KEYS:
            tags[k] = KEYS[key]
            write_tags(a.csv, tags)
            i += 1
    cv2.destroyAllWindows()
    print(f"{sum(k in tags for k in clips)} of {len(clips)} clips tagged -> {a.csv}")


def cmd_check(a) -> None:
    clips = set(pick_frames(read_manifest(a.labels), a.frames))
    tags = read_tags(a.csv)
    bad = sorted(k for k, v in tags.items() if k not in clips or v not in KEYS.values())
    print(f"{len(clips & set(tags))} of {len(clips)} tagged; unknown rows: {bad[:5]}")
    print("layouts:", dict(Counter(tags.values())))
    seen = Counter()
    for (_, clip), v in tags.items():
        path = os.path.join(a.tracks, clip + ".npz")
        if os.path.exists(path):
            with np.load(path) as z:
                n = len(json.loads(str(z["info"]))["labelled"])
            if n:
                seen[v] += 1
                if v == "none":
                    print(f"  look again: {clip} is tagged none but has {n} oncoming tracks on the right")
    print("clips with oncoming tracks on the right, by layout:", dict(seen))


def main() -> None:
    at = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "tag", "check"])
    ap.add_argument("--labels", default=at("runs", "labels_p4"), help="folder with the training manifest")
    ap.add_argument("--images", default=at("runs", "p9_tag_images"))
    ap.add_argument("--csv", default=at("results", "clip_layout.csv"))
    ap.add_argument("--tracks", default=at("runs", "labels_p9b", "clips"))
    ap.add_argument("--frames", type=int, default=6)
    a = ap.parse_args()
    {"list": cmd_list, "tag": cmd_tag, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
