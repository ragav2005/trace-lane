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
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from p1_metrics import ecef_course_fn, wrap_deg

MAX_PLAUSIBLE_SPEED_MPS = 45.0


def clip_gps(zip_path: str, fps: float = 30.0, stride: int = 30):
    t, xyz = [], []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".xml")}
        idxs = sorted(int(k[6:12]) for k in names if k.startswith("frame_") and k[6:12].isdigit())
        for idx in idxs:
            if idx % stride:
                continue
            root = ET.fromstring(zf.read(names[f"frame_{idx:06d}.xml"]))
            vals = [[float(e.text) for e in root.findall(f".//{a}") if e.text] for a in ("x-axis", "y-axis", "z-axis")]
            if all(vals):
                p = np.array([np.median(v) for v in vals])
                if np.linalg.norm(p) > 1e6:
                    t.append(idx / fps)
                    xyz.append(p)
    return np.array(t), np.array(xyz)


def drop_glitches(t: np.ndarray, xyz: np.ndarray, max_speed: float = MAX_PLAUSIBLE_SPEED_MPS):
    """Keep fixes reachable from the previous kept fix at a plausible speed."""
    if len(t) == 0:
        return t, xyz, 0.0
    keep = [0]
    for i in range(1, len(t)):
        j = keep[-1]
        dt = t[i] - t[j]
        if dt > 0 and np.linalg.norm(xyz[i] - xyz[j]) / dt <= max_speed:
            keep.append(i)
    keep = np.array(keep)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml-dir", required=True)
    ap.add_argument("--video-dir", default="")
    ap.add_argument("--max-sec", type=float, default=60.0)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--names-only", type=int, default=0, help="Print only the top-N clip names.")
    args = ap.parse_args()
    rows = []
    for z in sorted(glob.glob(os.path.join(args.xml_dir, "*.zip"))):
        name = os.path.splitext(os.path.basename(z))[0]
        if name.startswith("REC_1970"):  # dashcam cold boot: no valid clock / GPS
            continue
        try:
            s = summarise(*clip_gps(z), args.max_sec)
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"skip {name}: {e}")
            continue
        if s is None:
            continue
        has_video = bool(args.video_dir) and os.path.exists(os.path.join(args.video_dir, name + ".MP4"))
        rows.append((name, has_video, s))
    rows.sort(key=lambda r: rank_key(r[2]), reverse=True)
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
