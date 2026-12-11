"""Rank METEOR clips for the P1 geometry test by GPS turning and speed variation.

The focal check (yaw slope) needs >= 30 deg of course change, and the GPS time-offset check
needs speed variation; a straight constant-speed highway clip can test neither. Ranks every
clip with usable GPS (whether or not its video is extracted) so you know what to extract.

python labelling/meteor_find_turn_clips.py --xml-dir "<METEOR>/Frame XML Annotations" --video-dir "<METEOR>/Raw Videos"
python labelling/meteor_find_turn_clips.py ... --names-only 5     # top-5 clip names, one per line
"""
import argparse
import glob
import os
import re
import zipfile

import numpy as np
from functools import partial
from multiprocessing import Pool
import sys

from p1_metrics import MAX_PLAUSIBLE_SPEED_MPS, drop_gps_glitches, ecef_course_fn, gps_fix_arrivals, wrap_deg


_TAG = {a: re.compile(rb"<" + a.encode() + rb">\s*([-+0-9.eE]+)\s*</" + a.encode() + rb">") for a in ("x-axis", "y-axis", "z-axis")}


def read_xml_gps(zip_path: str, stride: int = 1) -> tuple[int, np.ndarray, np.ndarray]:
    """(n_xml, frame numbers, ECEF xyz) for every frame with a valid fix; median of the frame's position tags.

    Regex instead of a full XML parse: ~1,250 clips x 1,800 frames must scan in minutes.
    """
    frames, xyz = [], []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".xml")}
        idxs = sorted(int(k[6:12]) for k in names if k.startswith("frame_") and k[6:12].isdigit())
        for idx in idxs:
            if idx % stride:
                continue
            raw = zf.read(names[f"frame_{idx:06d}.xml"])
            vals = [[float(v) for v in _TAG[a].findall(raw)] for a in ("x-axis", "y-axis", "z-axis")]
            if all(vals):
                p = np.array([np.median(v) for v in vals])
                if np.linalg.norm(p) > 1e6:  # rejects 0,0,0 cold-boot fixes
                    frames.append(idx)
                    xyz.append(p)
    return len(names), np.array(frames, dtype=int), np.array(xyz)


def clip_gps(zip_path: str, fps: float = 30.0, stride: int = 1):
    """GPS fixes at their arrival frames (gps_fix_arrivals), times in s; stride > 1 only thins the XML read."""
    _, frames, xyz = read_xml_gps(zip_path, stride)
    if len(frames) == 0:
        return np.zeros(0), np.zeros((0, 3))
    fr, xyz, _ = gps_fix_arrivals(frames, xyz)
    return fr / fps, xyz


def drop_glitches(t: np.ndarray, xyz: np.ndarray, max_speed: float = MAX_PLAUSIBLE_SPEED_MPS):
    """Keep fixes reachable at a plausible speed (shared rule: p1_metrics.drop_gps_glitches)."""
    if len(t) == 0:
        return t, xyz, 0.0
    keep = drop_gps_glitches(t, xyz, max_speed)
    return t[keep], xyz[keep], len(keep) / len(t)


def summarise(t: np.ndarray, xyz: np.ndarray, max_sec: float, win: float = 10.0, span: float = 2.0) -> dict | None:
    sel = t <= t[0] + max_sec if len(t) else np.zeros(0, bool)
    t, xyz, kept = drop_glitches(t[sel], xyz[sel])
    if len(t) < 10:
        return None
    t = t - t[0]
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.maximum(np.diff(t), 1e-6)
    course = ecef_course_fn(t, xyz, min_disp_m=8.0)  # needs >= 4 m/s over the 2 s span
    starts = np.arange(0.0, t[-1] - span + 1e-9, span)
    cs = [course(a, a + span) for a in starts]
    k = int(round(win / span))
    win_turns = [abs(wrap_deg(cs[i + k] - cs[i])) for i in range(0, len(cs) - k, k)
                 if cs[i] is not None and cs[i + k] is not None]
    slide = [abs(wrap_deg(cs[i + k] - cs[i])) for i in range(len(cs) - k) if cs[i] is not None and cs[i + k] is not None]
    return {
        "dur_s": round(float(t[-1]), 1),
        "gps_kept": round(kept, 2),
        "turns_ge20": int(sum(d >= 20.0 for d in win_turns)),
        "max_10s_turn_deg": round(max(slide) if slide else 0.0, 1),
        "net_turn_deg": round(float(sum(win_turns)), 1),
        "speed_mean_mps": round(float(np.mean(speed)), 1),
        "speed_std_mps": round(float(np.std(speed)), 2),
        "moving_frac": round(float(np.mean(speed >= 3.0)), 2),
    }


def rank_key(s: dict):
    usable = s["gps_kept"] >= 0.9 and s["moving_frac"] >= 0.8 and s["dur_s"] >= 40.0
    return (usable, s["turns_ge20"] > 0, min(s["net_turn_deg"], 180.0), s["speed_std_mps"])


def _scan_one(z: str, max_sec: float):
    try:
        return z, summarise(*clip_gps(z), max_sec), None
    except Exception as e:  # noqa: BLE001 - report and continue
        return z, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml-dir", required=True)
    ap.add_argument("--video-dir", default="")
    ap.add_argument("--max-sec", type=float, default=60.0)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--names-only", type=int, default=0, help="Print only the top-N clip names.")
    ap.add_argument("--sample", type=int, default=0,
                    help="Print N clip names drawn at random (seeded) from all usable-GPS clips: an unbiased "
                         "set for the pooled usable-segment yield, unlike the turn-ranked list.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    rows = []
    zips = [z for z in sorted(glob.glob(os.path.join(args.xml_dir, "*.zip")))
            if not os.path.basename(z).startswith("REC_1970")]  # dashcam cold boot: no valid clock / GPS
    with Pool(args.workers) as pool:
        for k, (z, s, err) in enumerate(pool.imap(partial(_scan_one, max_sec=args.max_sec), zips, chunksize=4), 1):
            name = os.path.splitext(os.path.basename(z))[0]
            if k % 100 == 0:
                print(f"scanned {k}/{len(zips)}", file=sys.stderr, flush=True)
            if err:
                print(f"skip {name}: {err}", file=sys.stderr)
                continue
            if s is None:
                continue
            has_video = bool(args.video_dir) and os.path.exists(os.path.join(args.video_dir, name + ".MP4"))
            rows.append((name, has_video, s))
    rows.sort(key=lambda r: rank_key(r[2]), reverse=True)
    if args.sample:
        pool = sorted(name for name, _, s in rows if rank_key(s)[0])
        rng = np.random.default_rng(args.seed)
        for name in sorted(rng.choice(pool, size=min(args.sample, len(pool)), replace=False).tolist()):
            print(name)
        return
    if args.names_only:
        for name, _, s in rows[: args.names_only]:
            print(name)
        return
    n_ok = sum(rank_key(s)[0] for _, _, s in rows)
    print(f"{len(rows)} clips with GPS, {n_ok} usable (GPS kept >= 0.9, moving >= 0.8, >= 40 s). "
          f"Want: turns_ge20 >= 1, net_turn >= 30, speed_std >= 1")
    print(f"{'clip':32s} video  dur  gpsKept  turns20  max10s  netTurn  v_mean  v_std  moving")
    for name, vid, s in rows[: args.top]:
        print(f"{name:32s} {'yes' if vid else 'no ':5s} {s['dur_s']:4.0f} {s['gps_kept']:8.2f} {s['turns_ge20']:8d} "
              f"{s['max_10s_turn_deg']:7.1f} {s['net_turn_deg']:8.1f} {s['speed_mean_mps']:7.1f} {s['speed_std_mps']:6.2f} {s['moving_frac']:7.2f}")


if __name__ == "__main__":
    main()
