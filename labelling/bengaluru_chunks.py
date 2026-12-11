"""Cut a Bengaluru drive into fixed-length chunks (video + GPS CSV) for the P1 geometry check.

The geometry check (p1_geometry_check.py) was validated on the first 60 s of a drive and holds every
frame in memory, so a whole drive is processed as consecutive chunks, unchanged. Each chunk's CSV keeps
the rows from the chunk start onwards, so its first valid row sits at the chunk's video start exactly as
the full CSV's first row sits at the video start (the GPS clock lag is then re-estimated per chunk by the
geometry check). Video is re-encoded with a frame-accurate input seek.

  python labelling/bengaluru_chunks.py --video .../1652937970859.mp4 --csv .../1652937970859.csv \
      --out data/virtual/bengaluru_chunks --chunk-s 60
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess


def valid_rows(rows: list[dict]) -> list[dict]:
    """Same validity rule as p1_geometry_check.load_bengaluru_gps, sorted by time."""
    ok = [r for r in rows if abs(float(r["Latitude"])) > 1.0 and abs(float(r["Longitude"])) > 1.0]
    return sorted(ok, key=lambda r: float(r["Timestamp"]))


def slice_csv(rows: list[dict], start_s: float, length_s: float, tail_s: float = 10.0) -> list[dict]:
    """Rows from video time ``start_s`` (CSV time origin = first valid row) to start + length + tail."""
    v = valid_rows(rows)
    t0 = float(v[0]["Timestamp"])
    return [r for r in v if start_s <= (float(r["Timestamp"]) - t0) / 1000.0 <= start_s + length_s + tail_s]


def chunk_starts(duration_s: float, chunk_s: float) -> list[float]:
    """Starts of every full chunk (a trailing partial chunk is dropped)."""
    n = int(duration_s // chunk_s)
    return [k * chunk_s for k in range(n)]


def video_duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         check=True, capture_output=True, text=True).stdout
    return float(out.strip())


def chunk_ok(path: str, chunk_s: float, tol_s: float = 1.0) -> bool:
    """A finished chunk: the file decodes and is as long as asked (an interrupted or empty encode is not)."""
    if not os.path.exists(path):
        return False
    try:
        return abs(video_duration(path) - chunk_s) <= tol_s
    except (subprocess.CalledProcessError, ValueError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-s", type=float, default=60.0)
    ap.add_argument("--crf", type=int, default=12, help="x264 quality (lower = closer to the source)")
    ap.add_argument("--list", action="store_true", help="print the chunk names that would be written, then exit")
    a = ap.parse_args()
    stem = os.path.splitext(os.path.basename(a.video))[0]
    dur = video_duration(a.video)
    starts = chunk_starts(dur, a.chunk_s)
    names = [f"{stem}_c{k:02d}" for k in range(len(starts))]
    if a.list:
        print(" ".join(names))
        return
    os.makedirs(a.out, exist_ok=True)
    with open(a.csv, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields, rows = reader.fieldnames, list(reader)
    for name, s in zip(names, starts):
        mp4, csv_out = os.path.join(a.out, name + ".mp4"), os.path.join(a.out, name + ".csv")
        if not chunk_ok(mp4, a.chunk_s):
            if os.path.exists(mp4):
                print(f"{name}: existing video is broken or short; redone", flush=True)
            # input seek (-ss before -i): jumps to the nearest keyframe, then decodes and drops frames up to
            # the exact time, so it is frame-accurate when re-encoding and every chunk costs the same
            tmp = mp4[:-4] + ".part.mp4"  # renamed only when complete: an interrupted chunk is redone
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-i", a.video, "-t", f"{a.chunk_s:.3f}",
                            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(a.crf), tmp], check=True)
            if not chunk_ok(tmp, a.chunk_s):
                raise SystemExit(f"{name}: ffmpeg wrote a broken or short chunk ({tmp}); check the source video")
            os.replace(tmp, mp4)
        part = slice_csv(rows, s, a.chunk_s)
        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(part)
        print(f"{name}: video {s:.0f}-{s + a.chunk_s:.0f} s, {len(part)} GPS rows", flush=True)
    print(f"{len(names)} chunks of {a.chunk_s:.0f} s from a {dur:.1f} s drive -> {a.out}")


if __name__ == "__main__":
    main()
