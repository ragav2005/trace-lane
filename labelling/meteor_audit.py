"""METEOR data audit (plan P2 day-1 questions): is each clip's GPS / frame timeline trustworthy?

Per clip:
  * XML frames vs decoded video frames vs container fps (are XML frame numbers video frames?)
  * GPS fix cadence in frames (30 = 1 Hz at 30 fps; 27 seen on some clips)
  * burned-in dashcam clock: frames between seconds ticks of the overlay (true frames per second)
  * GPS position quality: repeated fixes, second difference of 1 s positions
Writes a CSV and an overlay crop strip per clip (to check the crop box by eye).
CPU only; run on the VM from the repo root.
"""

from __future__ import annotations

import argparse
import csv
import os
from multiprocessing import Pool

import cv2
import numpy as np

from meteor_find_turn_clips import read_xml_gps
from p1_metrics import gps_fix_arrivals

# Overlay clock "HH:MM:SS" in a 1920x1080 Thinkware F800 frame (bottom bar). Checked by eye via the strip.
CLOCK_BOX = (440, 1040, 524, 1078)   # x0, y0, x1, y1


def clock_ticks(video: str, box=CLOCK_BOX, strip_path: str | None = None, strip_n: int = 40):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    x0, y0, x1, y1 = box
    prev, ticks, n, crops = None, [], 0, []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        b = g > 170
        if len(crops) < strip_n:
            crops.append(g)
        if prev is not None and np.mean(b != prev) > 0.01:
            ticks.append(n)
        prev, n = b, n + 1
    cap.release()
    if strip_path and crops:
        cv2.imwrite(strip_path, np.vstack(crops))
    iv = np.diff(ticks)
    return {"video_frames_decoded": n, "video_frames_meta": n_meta, "container_fps": round(fps, 3),
            "clock_ticks": len(ticks),
            "clock_interval_median": float(np.median(iv)) if len(iv) else None,
            "clock_interval_p10_p90": [float(np.percentile(iv, 10)), float(np.percentile(iv, 90))] if len(iv) > 3 else None}


def audit_clip(job) -> dict:
    c, a = job
    n_xml, fr, xyz = read_xml_gps(os.path.join(a.xml_dir, c + ".zip"))
    row = {"clip": c, "xml_frames": n_xml, "gps_frames": len(fr)}
    if len(fr) >= 3:
        ff, fx, cad = gps_fix_arrivals(fr, xyz)
        gaps = np.diff(ff)
        steps = np.linalg.norm(np.diff(fx, axis=0), axis=1)
        sd = np.linalg.norm(np.diff(fx, 2, axis=0), axis=1)
        row.update({"gps_cadence": cad, "gps_fixes": len(ff),
                    "gps_cadence_share": round(float(np.mean(gaps == cad)), 3) if len(gaps) else None,
                    "gps_repeat_share": round(float(np.mean(steps < 0.05)), 3) if len(steps) else None,
                    "gps_2nd_diff_med_m": round(float(np.median(sd)), 3) if len(sd) else None})
    v = os.path.join(a.video_dir, c + ".MP4")
    if not a.no_video and os.path.exists(v):
        row.update(clock_ticks(v, strip_path=os.path.splitext(a.out)[0] + f"_clock_{c}.png"))
        if row.get("clock_interval_median") and row.get("gps_cadence"):
            row["gps_vs_clock"] = round(row["gps_cadence"] / row["clock_interval_median"], 3)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--xml-dir", required=True)
    ap.add_argument("--clips", nargs="*", default=[], help="Default: every clip with a video on disk.")
    ap.add_argument("--no-video", action="store_true", help="XML only (fast; all clips with an XML zip).")
    ap.add_argument("--out", default="runs/meteor_audit/audit.csv")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    src = a.xml_dir if a.no_video else a.video_dir
    ext = ".zip" if a.no_video else ".MP4"
    clips = a.clips or sorted(os.path.splitext(f)[0] for f in os.listdir(src) if f.endswith(ext) and not f.startswith("REC_1970"))
    rows = []
    jobs = [(c, a) for c in clips if os.path.exists(os.path.join(a.xml_dir, c + ".zip"))]
    with Pool(a.workers) as pool:
        for k, row in enumerate(pool.imap(audit_clip, jobs, chunksize=2), 1):
            rows.append(row)
            print(f"[{k}/{len(jobs)}] {row}", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "clip", k))
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    cads = [r.get("gps_cadence") for r in rows if r.get("gps_cadence")]
    if cads:
        vals, cnt = np.unique(cads, return_counts=True)
        print("GPS cadence (frames) over clips:", dict(zip(vals.tolist(), cnt.tolist())))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
