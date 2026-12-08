"""Rank METEOR clips for the P1 geometry test by GPS turning and speed variation.

The focal check (yaw slope) needs >= 30 deg of course change, and the GPS time-offset check
needs speed variation; a straight constant-speed highway clip can test neither.

python labelling/meteor_find_turn_clips.py --xml-dir "<METEOR>/Frame XML Annotations" --video-dir "<METEOR>/Raw Videos"
"""
import argparse
import glob
import math
import os
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from p1_metrics import ecef_course_fn, wrap_deg


def clip_gps(zip_path: str, fps: float = 30.0, stride: int = 30):
    t, xyz = [], []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".xml")}
        idxs = sorted(int(k[6:12]) for k in names if k.startswith("frame_") and k[6:12].isdigit())
        for idx in idxs[::1]:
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


def summarise(t: np.ndarray, xyz: np.ndarray, max_sec: float, win: float = 10.0) -> dict | None:
    keep = t <= max_sec
    t, xyz = t[keep], xyz[keep]
    if len(t) < 10:
        return None
    t = t - t[0]
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    speed = steps / np.maximum(np.diff(t), 1e-6)
    course = ecef_course_fn(t, xyz)
    span = 2.0
    cs = [course(a, a + span) for a in np.arange(0.0, t[-1] - span + 1e-9, span)]
    total_turn = sum(abs(wrap_deg(b - a)) for a, b in zip(cs[:-1], cs[1:]) if a is not None and b is not None)
    k = int(round(win / span))
    max_win_turn = max([abs(wrap_deg(cs[i + k] - cs[i])) for i in range(len(cs) - k)
                        if cs[i] is not None and cs[i + k] is not None] or [0.0])
    return {
        "dur_s": round(float(t[-1]), 1),
        "turn_sum_deg": round(total_turn, 1),
        "max_10s_turn_deg": round(max_win_turn, 1),
        "speed_mean_mps": round(float(np.mean(speed)), 1),
        "speed_std_mps": round(float(np.std(speed)), 2),
        "moving_frac": round(float(np.mean(speed >= 3.0)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml-dir", required=True)
    ap.add_argument("--video-dir", default="")
    ap.add_argument("--max-sec", type=float, default=60.0)
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    rows = []
    for z in sorted(glob.glob(os.path.join(args.xml_dir, "*.zip"))):
        name = os.path.splitext(os.path.basename(z))[0]
        try:
            s = summarise(*clip_gps(z), args.max_sec)
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"skip {name}: {e}")
            continue
        if s is None:
            continue
        has_video = bool(args.video_dir) and os.path.exists(os.path.join(args.video_dir, name + ".MP4"))
        rows.append((name, has_video, s))
    # usable = has video and moving; rank by turning, then speed variation
    rows.sort(key=lambda r: (r[1], r[2]["moving_frac"] >= 0.8, r[2]["turn_sum_deg"], r[2]["speed_std_mps"]), reverse=True)
    print(f"{len(rows)} clips with GPS. Need: video, moving_frac >= 0.8, turn_sum >= 30 deg, speed_std >= 1 m/s")
    print(f"{'clip':40s} video  dur   turnSum  max10s  v_mean  v_std  moving")
    for name, vid, s in rows[: args.top]:
        print(f"{name:40s} {'yes' if vid else 'no ':5s} {s['dur_s']:5.1f} {s['turn_sum_deg']:8.1f} {s['max_10s_turn_deg']:7.1f} "
              f"{s['speed_mean_mps']:7.1f} {s['speed_std_mps']:6.2f} {s['moving_frac']:6.2f}")


if __name__ == "__main__":
    main()
