"""P9: opposite-lane strips for the METEOR training frames, from the tracks of annotated oncoming vehicles.

The track rules are those of oncoming_labels.py with shorter tracks, plus a second test: the vehicle's box must grow and
its width must show the same approach as its ground position. A strip is the ground that labelled oncoming vehicles covered
within a few seconds of the frame. Pixels outside a strip are not negatives: a frame without a strip says nothing.

Clips that failed the geometry checks of the ego labels can still give opposite-lane strips: a strip needs a few good
seconds, not a whole clip. They take the median camera height of their session and give no ego or road labels.

  python labelling/opposite_labels.py screen               # extra clips with oncoming traffic -> results/p9_extra_clips.csv
  python labelling/opposite_labels.py tracks               # runs/labels_p9b/clips/<clip>.npz (finished clips are skipped)
  python labelling/opposite_labels.py report               # counts and consistency checks -> results/p9.json
  python labelling/opposite_labels.py audit                # track cards for the hand check -> runs/labels_p9b/audit
  python labelling/opposite_labels.py score                # precision and side from the filled tracks.csv -> results/p9.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter
from functools import partial
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ego_labels import ClipGeometry, label_set, load_gates, load_label_gates, recordings  # noqa: E402
from meteor_oncoming_screen import WIDTH_M, oncoming_tracks  # noqa: E402
from oncoming_labels import ClipTracks, load_quality_gates, parse_objects, side_and_precision, track_card  # noqa: E402
from p4_labels import read_manifest, update_results  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TRACK_KEYS = ("name", "cls", "dur_s", "dist_m", "speed_mps", "angle_to_ego_deg", "right_frac", "right_of_ego",
              "box_growth", "approach_mps")
FRAME_STEP = 3   # poses between frames of an extra clip (0.2 s, as in the training set)
IMAGE_EDGE = 5   # source px: a box this close to the image side is cut off, so its width is not used


class OppositeTracks(ClipTracks):
    """ClipTracks with the P9 rules; an oncoming track that fails the second test gets the class "unconfirmed"."""
    oncoming_sides_only = True

    def __init__(self, g, c: dict):
        self.c = c
        super().__init__(g, load_label_gates(), {**load_quality_gates(), "min_track_duration_sec": c["min_track_s"]})

    def classify(self) -> None:
        super().classify()
        for tr in self.tracks.values():
            if tr["cls"] != "oncoming":
                continue
            h = [b[3] - b[1] for b in tr["box"]]
            tr["box_growth"] = round(h[-1] / h[0], 2)
        onc = {t for t, tr in self.tracks.items() if tr["cls"] == "oncoming"}
        for t, v in self.approach(onc).items():
            tr = self.tracks[t]
            tr["approach_mps"] = None if v is None else round(v, 2)
            if v is None or v < self.c["min_approach_mps"] or tr["box_growth"] < self.c["min_box_growth"]:
                tr["cls"] = "unconfirmed"

    def approach(self, tids: set[int]) -> dict[int, float | None]:
        """Speed toward the car (m/s) from the trend of the box-width depth, minus the car's own GPS speed."""
        g, seen = self.g, {t: [] for t in tids}
        for i, t in enumerate(g.ts if tids else []):
            xml = g.boxes.xml(int(g.frame_idx[i]))
            for o in parse_objects(xml) if xml else []:
                x0, _, x1, _ = o["box"]
                if o["track"] in seen and x0 >= IMAGE_EDGE and x1 <= 2 * g.lens["cx"] - IMAGE_EDGE and x1 - x0 > 3:
                    seen[o["track"]].append((float(t), g.lens["f"] * WIDTH_M.get(o["name"], 1.5) / (x1 - x0)))
        out = {}
        for tid, pts in seen.items():
            a = np.array(pts).reshape(-1, 2)
            out[tid] = None
            if len(a) and a[-1, 0] - a[0, 0] >= 0.5:
                near = a[a[:, 1] <= self.c["approach_range_m"]]
                if len(near) >= 5:
                    d = np.diff(np.interp(a[[0, -1], 0], g.gps_t, g.gps_cum))[0]
                    out[tid] = float(-np.polyfit(near[:, 0], near[:, 1], 1)[0] - d / (a[-1, 0] - a[0, 0]))
        return out


def clip_path(out: str, clip: str) -> str:
    return os.path.join(out, "clips", clip + ".npz")


def load_clip(out: str, clip: str, strips: bool = False) -> dict | None:
    """Tracks (and strips) of a finished clip; None if the file is missing or damaged."""
    try:
        with np.load(clip_path(out, clip), allow_pickle=False) as z:
            res = {"names": [str(n) for n in z["names"]], **json.loads(str(z["info"]))}
            if strips:
                res["strips"] = np.unpackbits(z["strips"], axis=-1, count=int(z["shape"][1])).astype(bool)
            return res
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def save_clip(out: str, clip: str, names: list[str], strips: list[np.ndarray], shape: tuple[int, int], info: dict) -> None:
    path = clip_path(out, clip)
    packed = np.packbits(np.stack(strips), axis=-1) if strips else np.zeros((0, shape[0], (shape[1] + 7) // 8), np.uint8)
    with open(path + ".part", "wb") as fh:
        np.savez_compressed(fh, names=np.array(names, dtype=str), strips=packed, shape=np.array(shape), info=json.dumps(info))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path + ".part", path)


def training_rows(labels: str) -> dict[str, list[dict]]:
    """METEOR training frames by clip."""
    rows: dict[str, list[dict]] = {}
    for r in read_manifest(labels):
        if r["dataset"] == "meteor":
            rows.setdefault(r["clip"], []).append(r)
    return rows


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def cmd_screen(a, c: dict) -> None:
    """Clips outside the hold-out and the training set whose boxes and GPS show an oncoming vehicle on the right."""
    train = training_rows(a.labels)
    clips = sorted(r["clip"] for r in read_csv(a.inventory)
                   if r["dataset"] == "meteor" and r["candidate"] == "True" and r["clip"] not in train)
    with Pool(os.cpu_count()) as pool:
        found = pool.map(partial(count_right, a.xml_dir, c["min_track_s"]), clips, chunksize=4)
    with open(a.extra, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["clip", "oncoming_right"])
        w.writerows((k, n) for k, n in zip(clips, found) if n)
    print(f"{sum(n > 0 for n in found)} of {len(clips)} clips -> {a.extra}")


def count_right(xml_dir: str, min_s: float, clip: str) -> int:
    tr = oncoming_tracks(os.path.join(xml_dir, clip + ".zip"), min_dur=min_s)
    return sum(x > 0.5 * load_label_gates()["ego_width_m"] for _, _, x in tr or [])


def meteor_clips(a) -> tuple[list, dict[str, list[dict]], set[str]]:
    """(clip geometries, training frames by clip, names of the extra clips). An extra clip needs a ground plane, usable
    seconds and an accepted clip in its session, whose median height it takes."""
    rows = training_rows(a.labels)
    geoms, _, heights = label_set(a.geometry)
    geoms = [g for g in geoms if g.clip in rows]
    missing = set(rows) - {g.clip for g in geoms}
    if missing:
        raise SystemExit(f"{len(missing)} training clips have no accepted geometry: {sorted(missing)[:3]}")
    held = {r["clip"] for r in read_csv(a.inventory) if r["holdout"] == "True"}
    names = {r["clip"] for r in read_csv(a.extra)} - set(rows)
    if names & held:
        raise SystemExit(f"held-out clips in {a.extra}: {sorted(names & held)[:3]}")
    paths = {os.path.basename(p)[len("meteor_"):-len("_geometry.npz")]: p for x in a.geometry for p in glob.glob(x)}
    rec = recordings(sorted(names | set(rows)), load_gates()["data_selection"]["meteor_recording_gap_min"])
    height = {rec[g.clip]: g.h for g in geoms}
    extra = set()
    for k in sorted(names & set(paths)):
        g = ClipGeometry(paths[k])
        if g.ok() and g.usable and g.lens is not None and g.boxes is not None and rec[k] in height:
            g.h = height[rec[k]]
            geoms.append(g)
            extra.add(k)
    for g in geoms:
        g.map_x = g.map_y = None  # 4 MB per clip, needed only to read frames
    print(f"{len(rows)} training clips, {len(extra)} of {len(names)} extra clips")
    return sorted(geoms, key=lambda g: g.clip), rows, extra


def process_clip(g, rows: list[dict] | None, c: dict) -> tuple[list[str], list[np.ndarray], dict]:
    """Strips on the training frames of a clip, or on frames 0.2 s apart when it has none (``rows`` is None)."""
    ct = OppositeTracks(g, c)
    tids = ct.labelled()
    if rows is None:
        frames = [(f"meteor_{g.clip}_{int(g.frame_idx[i]):06d}", i) for i in range(0, len(g.ts), FRAME_STEP)]
    else:
        pose = {int(f): i for i, f in enumerate(g.frame_idx)}
        frames = [(r["name"], pose[int(r["frame"])]) for r in rows]
    names, strips = [], []
    for name, i in frames if tids else []:
        m = ct.footprint_mask(i, tids, c["strip_window_s"]) & g.valid
        m[int(g.rows[1]):] = False
        if m.any():
            names.append(name)
            strips.append(m)
    onc = {str(t): {k: tr.get(k) for k in TRACK_KEYS} for t, tr in ct.tracks.items() if tr["cls"] in ("oncoming", "unconfirmed")}
    return names, strips, {"extra": rows is None, "frames": len(frames), "labelled": tids, "tracks": onc,
                           "classes": dict(Counter(tr["cls"] for tr in ct.tracks.values()))}


def open_clip(path: str, height: float) -> ClipGeometry:
    g = ClipGeometry(path)
    g.h = height
    return g


def build_clip(out: str, c: dict, job: tuple[str, float, list[dict] | None]) -> str:
    path, height, rows = job
    g = open_clip(path, height)
    names, strips, info = process_clip(g, rows, c)
    save_clip(out, g.clip, names, strips, (g.H, g.W), info)
    return f"{g.clip}: {len(info['labelled'])} labelled oncoming tracks, strips on {len(names)} of {info['frames']} frames"


def cmd_tracks(a, c: dict) -> None:
    geoms, rows, _ = meteor_clips(a)
    jobs = [(g.path, g.h, rows.get(g.clip)) for g in geoms if load_clip(a.out, g.clip) is None]
    os.makedirs(os.path.join(a.out, "clips"), exist_ok=True)
    print(f"{len(jobs)} of {len(geoms)} clips to do", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for k, line in enumerate(pool.imap_unordered(partial(build_clip, a.out, c), jobs), 1):
            print(f"[{k}/{len(jobs)}] {line}; {(time.time() - t0) / k:.1f} s per clip", flush=True)


def cmd_report(a, c: dict) -> None:
    cond = {r["clip"]: r["condition"] for r in read_csv(a.clips_csv) if r["dataset"] == "meteor"}
    clips = [g.clip for g in meteor_clips(a)[0]]
    missing = [k for k in clips if load_clip(a.out, k) is None]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(clips)} clips are not done: {sorted(missing)[:3]}")
    by: dict[str, Counter] = {}
    share, classes = [], Counter()
    for k in clips:
        z = load_clip(a.out, k, strips=True)
        t = Counter(clips=1, clips_with_labels=bool(z["labelled"]), labelled_tracks=len(z["labelled"]),
                    frames=z["frames"], frames_with_strip=len(z["names"]))
        for key in ("extra clips" if z["extra"] else "training clips", cond[k]):
            by.setdefault(key, Counter()).update(t)
        classes.update(z["classes"])
        share += [float(m.mean()) for m in z["strips"]]
    total = by.get("extra clips", Counter()) + by.get("training clips", Counter())
    res = {"rules": {k: c[k] for k in ("min_track_s", "min_box_growth", "min_approach_mps")}, "total": dict(total),
           "by_group": {k: dict(v) for k, v in sorted(by.items())}, "track_classes": dict(classes),
           "median_strip_share_of_image": round(float(np.median(share)), 4) if share else None}
    update_results(a.results, {"second_attempt": res})
    print(json.dumps(res, indent=1))


def pick(tracks: list[tuple[str, int]], n: int, cap: int, rng: random.Random) -> list[tuple[str, int]]:
    """``n`` random tracks, at most ``cap`` from one clip."""
    used, out = Counter(), []
    for clip, t in rng.sample(tracks, len(tracks)):
        if len(out) < n and used[clip] < cap:
            used[clip] += 1
            out.append((clip, t))
    return out


def cmd_audit(a, c: dict) -> None:
    geoms, *_ = meteor_clips(a)
    done = {g.clip: load_clip(a.out, g.clip) for g in geoms}
    if None in done.values():
        raise SystemExit("some clips are not done: run `tracks` first")
    csv_path = os.path.join(a.out, "audit", "tracks.csv")
    if os.path.exists(csv_path):
        raise SystemExit(f"{csv_path} exists")
    right = [(k, t) for k, z in done.items() for t in z["labelled"]]
    left = [(k, int(t)) for k, z in done.items() for t, tr in z["tracks"].items()
            if tr["cls"] == "oncoming" and int(t) not in z["labelled"]]
    rng = random.Random(a.seed)
    sel = ([("right", x) for x in pick(right, c["audit_right_tracks"], c["audit_max_per_clip"], rng)]
           + [("left", x) for x in pick(left, c["audit_left_tracks"], c["audit_max_per_clip"], rng)])
    if not sel:
        raise SystemExit("no oncoming track")
    cards = os.path.join(a.out, "audit", "cards")
    os.makedirs(cards, exist_ok=True)
    by_clip = {g.clip: g for g in geoms}
    rows = [{"id": i, "side": s, "clip": k, "track": t, **{x: done[k]["tracks"][str(t)][x] for x in TRACK_KEYS if x not in ("cls", "right_of_ego")},
             "is_oncoming": "", "note": ""} for i, (s, (k, t)) in enumerate(sel, 1)]
    for clip in sorted({r["clip"] for r in rows}):
        ct = OppositeTracks(open_clip(by_clip[clip].path, by_clip[clip].h), c)
        for r in rows:
            if r["clip"] == clip:
                cv2.imwrite(os.path.join(cards, f"{r['id']:03d}.jpg"), track_card(ct, r["track"], r["id"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(a.out, "audit", "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"labelled_tracks": len(right), "left_tracks": len(left)}, fh)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} cards from {len({r['clip'] for r in rows})} clips -> {cards}")


def cmd_score(a, c: dict) -> None:
    folder = os.path.join(a.out, "audit")
    with open(os.path.join(folder, "tracks.csv"), encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    empty = [r["id"] for r in rows if r["is_oncoming"].strip() not in ("0", "1")]
    if empty:
        raise SystemExit(f"is_oncoming must be 0 or 1 in every row; missing: {empty[:10]}")
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as fh:
        n = json.load(fh)
    r = side_and_precision(rows, n["labelled_tracks"], n["left_tracks"])
    ok = (r["n_right_cards"] >= c["audit_right_tracks"] and r["precision"] >= c["min_precision"]
          and (r["true_oncoming_right_share"] or 0) >= c["min_right_share"])
    r["result"] = "PASS" if ok else "FAIL"
    update_results(a.results, {"second_attempt_audit": r})
    print(json.dumps(r, indent=1))


def main() -> None:
    at = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["screen", "tracks", "report", "audit", "score"])
    ap.add_argument("--geometry", nargs="+", default=[at("runs", "p3_geometry_meteor", "*_geometry.npz")])
    ap.add_argument("--labels", default=at("runs", "labels_p4"), help="folder with the training manifest")
    ap.add_argument("--clips-csv", default=at("results", "p3_clips.csv"))
    ap.add_argument("--inventory", default=at("results", "p2_inventory.csv"))
    ap.add_argument("--extra", default=at("results", "p9_extra_clips.csv"))
    ap.add_argument("--xml-dir", default=at("data", "raw", "meteor", "extracted", "METEOR_Dataset", "Frame XML Annotations"))
    ap.add_argument("--out", default=at("runs", "labels_p9b"))
    ap.add_argument("--results", default=at("results", "p9.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"screen": cmd_screen, "tracks": cmd_tracks, "report": cmd_report, "audit": cmd_audit, "score": cmd_score}[a.cmd](a, load_gates()["p9_opposite"])


if __name__ == "__main__":
    main()
