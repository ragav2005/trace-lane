"""Rank METEOR clips by likely oncoming traffic, from the annotation boxes and GPS only (no video, no VO).

A coarse screen to choose which clips get the full geometry + label pipeline for the oncoming audit:
depth from box width (typical vehicle widths, pinhole f near the image centre), closing speed from the
depth trend, object speed toward the camera = closing speed - GPS ego speed. A track counts when it
comes toward the car at >= 2 m/s, within 40 m, right of the car, for >= 1.5 s. The full pipeline
(oncoming_labels.py) decides what is labelled; this only finds clips worth running.

  python labelling/meteor_oncoming_screen.py --xml-dir ".../Frame XML Annotations" --clips-file runs/plan_c/eligible_clips.txt --top 40
"""
from __future__ import annotations

import argparse
import os
import sys
import zipfile
from functools import partial
from multiprocessing import Pool

import numpy as np

from meteor_find_turn_clips import clip_gps
from oncoming_labels import parse_objects
from ego_labels import _FRAME

WIDTH_M = {"Car": 1.75, "Truck": 2.5, "Bus": 2.6, "Van": 1.9, "MotorizedTricycle": 1.4, "MotorBike": 0.75,
           "Scooter": 0.75, "Bicycle": 0.6, "Motorcycle": 0.75, "Auto": 1.4, "Tractor": 2.0}
F_PX, CX = 1000.0, 959.5


def oncoming_tracks(zip_path: str, stride: int = 3, fps: float = 30.0, min_dur: float = 1.5, max_z: float = 40.0,
                    min_toward: float = 2.0) -> list[tuple[float, float, float]] | None:
    """Tracks coming toward the car: (first s, last s, median lateral offset m, + = right). None if the
    clip's GPS cannot be read."""
    r = _screen(zip_path, stride, fps, min_dur, max_z, min_toward)
    return None if r is None else r[0]


def _screen(zip_path, stride, fps, min_dur, max_z, min_toward):
    """(oncoming tracks, number of vehicle tracks within max_z) or None."""
    try:
        t_gps, xyz = clip_gps(zip_path)
    except Exception:  # noqa: BLE001 -- one unreadable clip must not stop the screen
        return None
    if len(t_gps) < 5:
        return [], 0
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    zf = zipfile.ZipFile(zip_path)
    by_idx = sorted((int(m.group(1)), n) for n in zf.namelist() if (m := _FRAME.search(n)))
    tracks: dict[int, list] = {}
    for idx, name in by_idx[::stride]:
        for o in parse_objects(zf.read(name)):
            wm = WIDTH_M.get(o["name"])
            x0, y0, x1, y1 = o["box"]
            if wm is None or x1 - x0 < 4:
                continue
            z = F_PX * wm / (x1 - x0)
            if z > max_z:
                continue
            tracks.setdefault(o["track"], []).append((idx / fps, z, ((x0 + x1) / 2 - CX) * z / F_PX))
    out = []
    for pts in tracks.values():
        a = np.array(pts)
        if len(a) < 4 or a[-1, 0] - a[0, 0] < min_dur:
            continue
        closing = -np.polyfit(a[:, 0], a[:, 1], 1)[0]
        t0, t1 = a[0, 0], a[-1, 0]
        v_ego = (np.interp(t1, t_gps, cum) - np.interp(t0, t_gps, cum)) / (t1 - t0)
        if closing - v_ego < min_toward:
            continue
        out.append((float(t0), float(t1), float(np.median(a[:, 2]))))
    return out, len(tracks)


def screen_clip(zip_path: str, stride: int = 3, fps: float = 30.0, min_dur: float = 1.5, max_z: float = 40.0,
                min_toward: float = 2.0, min_right_m: float = 0.9) -> dict:
    clip = os.path.basename(zip_path)[:-4]
    r = _screen(zip_path, stride, fps, min_dur, max_z, min_toward)
    if r is None:
        return {"clip": clip, "error": "unreadable GPS"}
    tr, n_tracks = r
    if not n_tracks and not tr:
        return {"clip": clip, "oncoming_right": 0, "oncoming_left": 0, "tracks": 0}
    return {"clip": clip, "oncoming_right": sum(x > min_right_m for _, _, x in tr),
            "oncoming_left": sum(x < -min_right_m for _, _, x in tr), "tracks": n_tracks}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml-dir", required=True)
    ap.add_argument("--clips-file", required=True, help="one clip per line (e.g. runs/plan_c/eligible_clips.txt)")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="runs/labels_p1/oncoming_screen.csv")
    ap.add_argument("--names-only", action="store_true")
    a = ap.parse_args()
    with open(a.clips_file, encoding="utf-8") as fh:
        clips = [c.strip() for c in fh if c.strip() and c.strip() not in set(a.exclude)]
    paths = [os.path.join(a.xml_dir, c + ".zip") for c in clips if os.path.exists(os.path.join(a.xml_dir, c + ".zip"))]
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(partial(screen_clip), paths), 1):
            rows.append(r)
            if k % 100 == 0:
                print(f"screened {k}/{len(paths)}", file=sys.stderr, flush=True)
    rows = [r for r in rows if "error" not in r]
    rows.sort(key=lambda r: (-r["oncoming_right"], r["clip"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("clip,oncoming_right,oncoming_left,tracks\n")
        for r in rows:
            fh.write(f"{r['clip']},{r['oncoming_right']},{r['oncoming_left']},{r['tracks']}\n")
    top = rows[: a.top]
    if a.names_only:
        print(" ".join(r["clip"] for r in top))
        return
    tot = sum(r["oncoming_right"] for r in rows)
    print(f"{len(rows)} clips screened; candidate right-side oncoming tracks {tot} "
          f"(clips with >= 1: {sum(r['oncoming_right'] > 0 for r in rows)}); top {len(top)} hold "
          f"{sum(r['oncoming_right'] for r in top)} -> {a.out}")


if __name__ == "__main__":
    main()
