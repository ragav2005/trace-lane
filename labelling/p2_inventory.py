"""P2 ingest: inventory every source video, check frame timestamps, tag day/night, pick training candidates.

  meteor      one row per METEOR clip, read straight from the split archive (one clip on disk at a time)
  bengaluru   one row per Bengaluru drive video on disk (+ GPS rate from its CSV)
  straight    straight-line check after undistortion on seeded random frames (+ contact sheet to inspect)
  summarize   merge rows + XML audit -> results/p2_inventory.csv and results/p2.json, candidate clip list

Condition is day/night only: brightness of the virtual-camera view (median of 5 frames) against
learnability.night_brightness_max. Neither dataset tags rain, so rain is not inventoried.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_norm import bengaluru_camera, build_pinhole_remap, build_virtual_K  # noqa: E402
from lens_model import build_lens_remap, edge_chains  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIELDS = ["dataset", "clip", "sha256", "bytes", "width", "height", "fps", "frames", "duration_s",
          "ts_dup", "ts_gaps", "ts_max_gap_frames", "ts_ok", "brightness", "condition", "gps_hz", "error"]
OVERLAY_BOTTOM_FRAC = 0.045          # METEOR burned-in bar (as p1_geometry_check --overlay-bottom-frac)


def load_gates() -> dict:
    with open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------- #
# Per-video measurements
# --------------------------------------------------------------------------- #
def timing(pts, fps: float) -> dict:
    """Frame timestamps in display order (sorted: decode order may differ). A duplicate is a repeated
    timestamp; a gap is a step longer than 1.5 frame intervals (a dropped frame)."""
    t = np.sort(np.asarray(pts, dtype=np.float64))
    if len(t) < 2 or fps <= 0:
        return {"frames": len(t), "duration_s": 0.0, "ts_dup": 0, "ts_gaps": 0, "ts_max_gap_frames": 0.0,
                "ts_ok": False}
    d, step = np.diff(t), 1.0 / fps
    dup, gaps = int((d <= 1e-6).sum()), int((d > 1.5 * step).sum())
    at = np.nonzero(d > 1.5 * step)[0]
    return {"frames": len(t), "duration_s": round(float(t[-1] - t[0] + step), 3), "ts_dup": dup, "ts_gaps": gaps,
            "ts_max_gap_frames": round(float(d.max() / step), 2), "ts_ok": dup == 0 and gaps == 0,
            "gap_list": [[round(float(t[i] - t[0]), 3), round(float(d[i] / step) - 1, 2)] for i in at]}


def probe(path: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate", "-of", "json", path],
                         capture_output=True, text=True, check=True).stdout
    st = json.loads(out)["streams"][0]
    num, den = (float(x) for x in st["avg_frame_rate"].split("/"))
    fps = num / den if den else 0.0
    pk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                         "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout
    pts = [float(x.strip(",")) for x in pk.split() if x.strip(",") not in ("", "N/A")]
    return {"width": int(st["width"]), "height": int(st["height"]), "fps": round(fps, 3), **timing(pts, fps)}


def brightness(path: str, maps, n: int = 5) -> float:
    """Median over n evenly spread frames of the mean grey level of the valid virtual-camera pixels."""
    map_x, map_y = maps
    valid = map_x >= 0
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vals = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / n))
        ok, fr = cap.read()
        if ok:
            v = cv2.remap(fr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            vals.append(float(cv2.cvtColor(v, cv2.COLOR_BGR2GRAY)[valid].mean()))
    cap.release()
    return round(float(np.median(vals)), 1) if vals else float("nan")


def meteor_maps(gates: dict, src_size=(1920, 1080), pitch_deg: float = 0.0):
    vc = gates["virtual_camera"]
    with open(os.path.join(ROOT, "runs", "meteor_lens", "lens_f1000.json"), encoding="utf-8") as fh:
        lens = json.load(fh)
    K = build_virtual_K(vc["width"], vc["height"], vc["hfov_deg"])
    return build_lens_remap(K, (vc["width"], vc["height"]), lens, src_size, pitch_deg=pitch_deg,
                            src_max_row=src_size[1] * (1.0 - OVERLAY_BOTTOM_FRAC))


def bengaluru_maps(gates: dict):
    vc = gates["virtual_camera"]
    K_src, dist = bengaluru_camera(gates["cameras"]["bengaluru"]["effective_focal_px"])
    K = build_virtual_K(vc["width"], vc["height"], vc["hfov_deg"])
    mx, my = build_pinhole_remap(K_src, dist, K, out_size=(vc["width"], vc["height"]))
    bad = (mx < 0) | (mx > 1919) | (my < 0) | (my > 1079)
    mx[bad], my[bad] = -1.0, -1.0
    return mx, my


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def gps_hz(csv_path: str) -> float | None:
    """Rate of distinct non-zero position fixes in a Bengaluru GPS CSV (Timestamp in ms)."""
    t, last = [], None
    with open(csv_path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = (r["Latitude"], r["Longitude"])
            if float(p[0]) == 0.0 and float(p[1]) == 0.0:
                continue
            if p != last:
                t.append(int(r["Timestamp"]) / 1000.0)
                last = p
    if len(t) < 3:
        return None
    return round(1.0 / float(np.median(np.diff(t))), 2)


def condition(b: float, night_max: float) -> str:
    return "unknown" if b != b else ("night" if b <= night_max else "day")


def repair(path: str) -> int:
    """After a hard stop the tail of a row file can be NUL bytes or half a row: keep the header and every
    complete row, drop the rest (those clips are redone). Returns the number of rows dropped."""
    if not os.path.exists(path):
        return 0
    with open(path, "rb") as fh:
        raw = fh.read()
    lines = raw.replace(b"\0", b"").decode("utf-8", "replace").split("\n")
    keep, dropped = [], 0
    for k, line in enumerate(lines[:-1]):                     # the last piece has no newline: incomplete
        cells = next(csv.reader([line]), [])
        if (k == 0 and cells == FIELDS) or (k > 0 and len(cells) == len(FIELDS)):
            keep.append(line)
        elif line.strip():
            dropped += 1
    dropped += bool(lines[-1].strip())
    if not keep:
        keep = [",".join(FIELDS)]
    text = "\n".join(keep) + "\n"
    if text.encode() != raw:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        os.replace(tmp, path)
        print(f"{path}: repaired after an interrupted write ({dropped} damaged row(s) dropped; redone)", flush=True)
    return dropped


def done_clips(path: str) -> set[str]:
    repair(path)
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as fh:
        return {r["clip"] for r in csv.DictReader(fh) if not r["error"]}


def open_out(path: str):
    """Append rows; rows with an error are retried on the next run (the last row per clip wins)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    fh = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    if new:
        w.writeheader()
    return fh, w


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_meteor(a) -> None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from extract_meteor_split import SplitArchiveReader
    gates = load_gates()
    night = gates["p1_kill_switches"]["labels"]["night_brightness_max"]
    maps = meteor_maps(gates)
    out = a.out or f"runs/p2_inventory/meteor_w{a.worker}.csv"
    have = done_clips(out)
    fh, w = open_out(out)
    stream = SplitArchiveReader(sorted(glob.glob(a.chunk_glob)))
    with zipfile.ZipFile(stream) as zf, tempfile.TemporaryDirectory(dir=a.tmp_dir) as tmp:
        mp4s = sorted((i for i in zf.infolist() if i.filename.lower().endswith(".mp4")), key=lambda i: i.filename)
        mine = [m for k, m in enumerate(mp4s) if k % a.workers == a.worker]
        todo = [m for m in mine if os.path.splitext(os.path.basename(m.filename))[0] not in have]
        print(f"worker {a.worker}/{a.workers}: {len(mine)} clips, {len(mine) - len(todo)} done, {len(todo)} to go",
              flush=True)
        for n, m in enumerate(todo, 1):
            clip = os.path.splitext(os.path.basename(m.filename))[0]
            row = {"dataset": "meteor", "clip": clip, "bytes": m.file_size, "error": ""}
            path = os.path.join(tmp, "clip.mp4")
            try:
                h = hashlib.sha256()
                with zf.open(m) as src, open(path, "wb") as dst:
                    for b in iter(lambda: src.read(1 << 22), b""):
                        h.update(b)
                        dst.write(b)
                row["sha256"] = h.hexdigest()
                row.update(probe(path))
                row["brightness"] = brightness(path, maps)
                row["condition"] = condition(row["brightness"], night)
            except Exception as e:  # noqa: BLE001  (recorded per clip; retried on the next run)
                row["error"] = f"{type(e).__name__}: {e}"[:200]
            finally:
                if os.path.exists(path):
                    os.remove(path)
            w.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())                              # a stop now loses at most the next row
            print(f"[{n}/{len(todo)}] {clip} frames={row.get('frames')} ts_ok={row.get('ts_ok')} "
                  f"{row.get('condition', '')} {row['error']}", flush=True)
    stream.close()
    fh.close()


def cmd_bengaluru(a) -> None:
    gates = load_gates()
    night = gates["p1_kill_switches"]["labels"]["night_brightness_max"]
    maps = bengaluru_maps(gates)
    have = done_clips(a.out)
    fh, w = open_out(a.out)
    gaps_path = os.path.splitext(a.out)[0] + "_gaps.json"
    gaps = json.load(open(gaps_path, encoding="utf-8")) if os.path.exists(gaps_path) else {}
    for v in sorted(glob.glob(os.path.join(a.root, "*", "*.mp4"))):
        drive = os.path.basename(os.path.dirname(v))
        if drive == "calibration" or (drive in have and drive in gaps):
            continue
        row = {"dataset": "bengaluru", "clip": drive, "bytes": os.path.getsize(v), "error": ""}
        try:
            row["sha256"] = sha256_file(v)
            row.update(probe(v))
            row["brightness"] = brightness(v, maps)
            row["condition"] = condition(row["brightness"], night)
            g = os.path.join(os.path.dirname(v), drive + ".csv")
            row["gps_hz"] = gps_hz(g) if os.path.exists(g) else None
            gaps[drive] = row.pop("gap_list")                   # [seconds from start, frames missing]
            with open(gaps_path, "w", encoding="utf-8") as gf:
                json.dump(gaps, gf)
        except Exception as e:  # noqa: BLE001
            row["error"] = f"{type(e).__name__}: {e}"[:200]
        w.writerow(row)
        fh.flush()
        print(f"{drive} frames={row.get('frames')} ts_ok={row.get('ts_ok')} gaps={row.get('ts_gaps')} "
              f"{row.get('condition', '')} gps_hz={row.get('gps_hz')} {row['error']}", flush=True)
    fh.close()


def pinhole_chain_errors(chains: np.ndarray, f: float, c) -> np.ndarray:
    """Per-chain out-of-plane RMS / angular extent of the chain's rays under a pinhole camera: a straight 3D
    line is a great circle of rays, so 0 means straight. (lens_model.chain_errors with k1 = 0 is the
    equidistant fisheye, not a pinhole.)"""
    C, m, _ = chains.shape
    xy = (chains.reshape(-1, 2) - np.asarray(c, dtype=np.float64)) / f
    B = np.concatenate([xy, np.ones((len(xy), 1))], axis=1)
    B = (B / np.linalg.norm(B, axis=1, keepdims=True)).reshape(C, m, 3)
    s = np.linalg.svd(B, compute_uv=False)[:, 2] / np.sqrt(m)
    ext = np.arccos(np.clip(np.einsum("ij,ij->i", B[:, 0], B[:, -1]), -1.0, 1.0))
    return s / np.maximum(ext, 1e-6)


def straightness(gray: np.ndarray, valid: np.ndarray, f: float, c, min_chains: int = 5) -> tuple[float, int]:
    """Median over edge chains of the pinhole straightness error (0 = straight); NaN below min_chains
    (dark night frames have too few edges to judge)."""
    ch = edge_chains(gray, valid)
    if len(ch) < min_chains:
        return float("nan"), len(ch)
    return float(np.median(pinhole_chain_errors(ch, f, c))), len(ch)


def cmd_straight(a) -> None:
    """Seeded frames: straightness of edges in the source (read as pinhole, i.e. not undistorted) and in the
    virtual view. Straight structures stay straight only if the lens model is right; the sheet is for the eye."""
    gates = load_gates()
    vc = gates["virtual_camera"]
    K = build_virtual_K(vc["width"], vc["height"], vc["hfov_deg"])
    with open(os.path.join(ROOT, "runs", "meteor_lens", "lens_f1000.json"), encoding="utf-8") as fh:
        lens = json.load(fh)
    videos = sorted(glob.glob(os.path.join(a.meteor_dir, "*.mp4")) + glob.glob(os.path.join(a.meteor_dir, "*.MP4")))
    rng = random.Random(a.seed)
    picks = rng.sample(videos, min(a.n, len(videos)))
    maps = {"meteor": meteor_maps(gates), "bengaluru": bengaluru_maps(gates)}
    beng = sorted(glob.glob(os.path.join(a.bengaluru_dir, "*.mp4")))
    picks += rng.sample(beng, min(a.n_bengaluru, len(beng)))
    rows, tiles = [], []
    for v in picks:
        ds = "bengaluru" if v in beng else "meteor"
        cap = cv2.VideoCapture(v)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = rng.randrange(max(total, 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            continue
        mx, my = maps[ds]
        virt = cv2.remap(fr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        g_src = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        f_src = lens["f"] if ds == "meteor" else gates["cameras"]["bengaluru"]["effective_focal_px"]
        src_valid = np.ones(g_src.shape, bool)
        src_valid[int(g_src.shape[0] * (1 - OVERLAY_BOTTOM_FRAC)):] = False
        s_src, n_src = straightness(g_src, src_valid, f_src, ((g_src.shape[1] - 1) / 2, (g_src.shape[0] - 1) / 2))
        s_vir, n_vir = straightness(cv2.cvtColor(virt, cv2.COLOR_BGR2GRAY), mx >= 0, K[0, 0], (K[0, 2], K[1, 2]))
        rows.append({"dataset": ds, "video": os.path.basename(v), "frame": idx, "src_err": round(s_src, 5),
                     "src_chains": n_src, "virtual_err": round(s_vir, 5), "virtual_chains": n_vir})
        src_small = cv2.resize(fr, (virt.shape[1], int(fr.shape[0] * virt.shape[1] / fr.shape[1])))
        tile = np.vstack([src_small, virt])
        cv2.putText(tile, f"{ds} {os.path.basename(v)} f{idx}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    os.makedirs(a.out_dir, exist_ok=True)
    for k in range(0, len(tiles), 4):
        group = tiles[k:k + 4]
        while len(group) < 4:
            group.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(group[:2]), np.hstack(group[2:])])
        cv2.imwrite(os.path.join(a.out_dir, f"sheet_{k // 4:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(a.out_dir, "straight.json"), "w", encoding="utf-8") as fh:
        json.dump({"seed": a.seed, "frames": rows,
                   "improved": sum(r["virtual_err"] < r["src_err"] for r in rows), "n": len(rows)}, fh, indent=1)
    for r in rows:
        print(f"{r['dataset']:9s} {r['video']:32s} f{r['frame']:5d} source {r['src_err']:.4f} -> virtual "
              f"{r['virtual_err']:.4f}")
    print(f"virtual straighter than source on {sum(r['virtual_err'] < r['src_err'] for r in rows)}/{len(rows)}; "
          f"sheets in {a.out_dir}")


def read_rows(paths: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            rd = csv.reader(fh)
            head = next(rd, None)
            for r in rd:
                if len(r) == len(head):                  # a line garbled by a hard stop is skipped
                    rows[r[head.index("clip")]] = dict(zip(head, r))   # the last row per clip wins
    return rows


def holdout(clips: list[str], eval_clips: set[str], window_min: float) -> set[str]:
    """Clips that start within window_min minutes of an evaluation clip's start (and the eval clips)."""
    from p1_meteor_train_clips import clip_time
    T = [clip_time(c) for c in eval_clips]
    return {c for c in clips if c in eval_clips
            or any(abs((clip_time(c) - t).total_seconds()) <= window_min * 60 for t in T)}


def chunk_gaps(gaps: dict, durations: dict, chunk_s: float = 60.0) -> dict:
    """Dropped frames per Bengaluru 60 s chunk (chunks cut as labelling/bengaluru_chunks.py cuts them)."""
    from bengaluru_chunks import chunk_starts
    per, missing = {}, []
    for drive, dur in durations.items():
        for k, s0 in enumerate(chunk_starts(dur, chunk_s)):
            g = [m for t, m in gaps.get(drive, []) if s0 <= t < s0 + chunk_s]
            per[f"{drive}_c{k:02d}"] = {"gaps": len(g), "frames_missing": round(sum(g), 1)}
            missing += g
    clean = [c for c, v in per.items() if v["gaps"] == 0]
    return {"total": len(per), "gap_free": len(clean), "gap_free_list": clean,
            "max_frames_missing_in_one_gap": max(missing, default=0),
            "frames_missing_total": round(sum(missing), 1), "per_chunk": per}


def cmd_summarize(a) -> None:
    gates = load_gates()
    sel = gates["data_selection"]
    cad = gates["p1_kill_switches"]["geometry"]["plan_c"]["eligible_gps_cadence_frames"]
    rows = read_rows(sorted(glob.glob(a.rows)))
    with open(a.xml_audit, encoding="utf-8") as fh:
        xml = {r["clip"]: r for r in csv.DictReader(fh)}
    eval_clips: set[str] = set()
    for p in a.eval_orders:
        with open(p, encoding="utf-8") as fh:
            eval_clips |= {r["clip"] for r in csv.DictReader(fh)}
    met = sorted(c for c, r in rows.items() if r["dataset"] == "meteor")
    held = holdout(met, eval_clips, sel["holdout_window_min"])
    out_rows = []
    for c in sorted(rows):
        r = dict(rows[c])
        x = xml.get(c, {})
        r["xml_frames"] = x.get("xml_frames", "")
        r["gps_cadence_frames"] = x.get("gps_cadence", "")
        if r["dataset"] == "meteor" and r["gps_cadence_frames"]:
            r["gps_hz"] = round(30.0 / float(r["gps_cadence_frames"]), 3)
        frames_match = (r["dataset"] != "meteor") or (r["xml_frames"] != "" and r["frames"] == r["xml_frames"])
        gps_ok = (r["dataset"] == "bengaluru" and r.get("gps_hz") not in ("", None)) or (
            r["dataset"] == "meteor" and r["gps_cadence_frames"] != "" and cad[0] <= float(r["gps_cadence_frames"]) <= cad[1])
        r["frames_match_xml"] = frames_match
        r["holdout"] = c in held
        ts_ok = r["ts_ok"] == "True" or r["dataset"] == "bengaluru"   # Bengaluru: judged per 60 s chunk below
        r["candidate"] = (not r["error"]) and ts_ok and frames_match and gps_ok and c not in held
        out_rows.append(r)
    os.makedirs(os.path.dirname(a.out_csv), exist_ok=True)
    cols = FIELDS[:-1] + ["xml_frames", "gps_cadence_frames", "frames_match_xml", "holdout", "candidate", "error"]
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)

    def hours(rs) -> float:
        return round(sum(float(r["duration_s"] or 0) for r in rs) / 3600, 2)

    summ: dict = {"holdout_window_min": sel["holdout_window_min"], "eval_clips": len(eval_clips)}
    for ds in ("meteor", "bengaluru"):
        R = [r for r in out_rows if r["dataset"] == ds]
        C = [r for r in R if r["candidate"]]
        summ[ds] = {
            "videos": len(R), "hours": hours(R), "errors": sum(bool(r["error"]) for r in R),
            "resolutions": sorted({f"{r['width']}x{r['height']}" for r in R if r["width"]}),
            "fps": sorted({r["fps"] for r in R if r["fps"]}),
            "timestamps_ok": sum(r["ts_ok"] == "True" for r in R),
            "with_dup_ts": sum(int(r["ts_dup"] or 0) > 0 for r in R),
            "with_gaps": sum(int(r["ts_gaps"] or 0) > 0 for r in R),
            "frames_match_xml": sum(r["frames_match_xml"] is True for r in R) if ds == "meteor" else None,
            "condition_hours": {k: hours([r for r in R if r["condition"] == k]) for k in ("day", "night", "unknown")},
            "holdout_hours": hours([r for r in R if r["holdout"]]),
            "candidates": len(C), "candidate_hours": hours(C),
            "candidate_condition_hours": {k: hours([r for r in C if r["condition"] == k]) for k in ("day", "night")},
        }
    gaps_path = os.path.join(os.path.dirname(sorted(glob.glob(a.rows))[0]), "bengaluru_gaps.json")
    if os.path.exists(gaps_path):
        with open(gaps_path, encoding="utf-8") as fh:
            summ["bengaluru"]["chunks"] = chunk_gaps(json.load(fh), {r["clip"]: float(r["duration_s"]) for r in out_rows
                                                                     if r["dataset"] == "bengaluru"})
    with open(a.out_json, "w", encoding="utf-8") as fh:
        json.dump(summ, fh, indent=1)
    with open(a.out_list, "w", encoding="utf-8") as fh:
        fh.write("\n".join(r["clip"] for r in out_rows if r["candidate"] and r["dataset"] == "meteor") + "\n")
    print(json.dumps(summ, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("meteor")
    m.add_argument("--chunk-glob", default="data/raw/meteor/chunk_*")
    m.add_argument("--worker", type=int, default=0)
    m.add_argument("--workers", type=int, default=1)
    m.add_argument("--tmp-dir", default=None, help="Where the one extracted clip lives (default: system temp).")
    m.add_argument("--out", default="")
    b = sub.add_parser("bengaluru")
    b.add_argument("--root", default="data/raw/bengaluru/dataset/android")
    b.add_argument("--out", default="runs/p2_inventory/bengaluru.csv")
    s = sub.add_parser("straight")
    s.add_argument("--meteor-dir", default="data/raw/meteor/extracted/METEOR_Dataset/Raw Videos")
    s.add_argument("--bengaluru-dir", default="data/virtual/bengaluru_chunks")
    s.add_argument("--n", type=int, default=16, help="METEOR frames")
    s.add_argument("--n-bengaluru", type=int, default=4)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out-dir", default="runs/p2_straight")
    z = sub.add_parser("summarize")
    z.add_argument("--rows", default="runs/p2_inventory/*.csv")
    z.add_argument("--xml-audit", default="runs/meteor_audit/xml_all.csv")
    z.add_argument("--eval-orders", nargs="+",
                   default=["data/p1_test3/order.csv", "data/p1_eval/order.csv", "data/p1_eval_night/order.csv"])
    z.add_argument("--out-csv", default="results/p2_inventory.csv")
    z.add_argument("--out-json", default="runs/p2_inventory/summary.json")
    z.add_argument("--out-list", default="runs/p2_inventory/meteor_candidates.txt")
    a = ap.parse_args()
    {"meteor": cmd_meteor, "bengaluru": cmd_bengaluru, "straight": cmd_straight, "summarize": cmd_summarize}[a.cmd](a)


if __name__ == "__main__":
    main()
