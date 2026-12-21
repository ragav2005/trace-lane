"""P10: end-to-end speed on this laptop, from a decoded frame in memory to the two masks.

  python deploy/benchmark.py --name plugged_in                 # 200 warm-up and 2,000 timed frames -> results/p10.json
  python deploy/benchmark.py --name plugged_in_10min --minutes 10

Real frames of local METEOR videos; decoding is not timed. Power source and governor are stored with the numbers.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import psutil
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import LanePipeline  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def read(pattern: str) -> str:
    for p in sorted(glob.glob(pattern)):
        with open(p, encoding="utf-8") as fh:
            return fh.read().strip()
    return "unknown"


def machine() -> dict:
    with open("/proc/cpuinfo", encoding="utf-8") as fh:
        cpu = next((x.split(":", 1)[1].strip() for x in fh if x.startswith("model name")), platform.processor())
    b = psutil.sensors_battery()
    return {"cpu": cpu, "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "os": platform.platform(),
            "onnxruntime": ort.__version__, "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "power_profile": read("/sys/firmware/acpi/platform_profile"), "plugged_in": None if b is None else bool(b.power_plugged)}


def frames(videos: list[str], every: int):
    """(clip, frame) from the videos, over and over."""
    while True:
        for v in videos:
            cap, k = cv2.VideoCapture(v), 0
            while cap.grab():
                if k % every == 0:
                    ok, f = cap.retrieve()
                    if ok:
                        yield os.path.basename(v)[:-4], f
                k += 1
            cap.release()


def stats(ms: np.ndarray) -> dict:
    p = np.percentile(ms, [50, 95, 99])
    return {"p50_ms": round(float(p[0]), 1), "p95_ms": round(float(p[1]), 1), "p99_ms": round(float(p[2]), 1),
            "fps": round(1000 / float(ms.mean()), 1)}


def summary(ms: np.ndarray, at_s: np.ndarray, max_p99: float) -> dict:
    """``ms``: frames x stages; ``at_s``: when each frame was finished."""
    total = ms.sum(1)
    res = {"frames": len(ms), **stats(total), "stages_p50_ms": {k: round(float(v), 1) for k, v in zip(LanePipeline.stages, np.median(ms, 0))},
           "target_p99_ms": max_p99, "target_met": bool(np.percentile(total, 99) <= max_p99)}
    if at_s[-1] > 180:
        first, last = total[at_s <= 60], total[at_s > at_s[-1] - 60]
        res.update(first_minute=stats(first), last_minute=stats(last),
                   p99_rise=round(float(np.percentile(last, 99) / np.percentile(first, 99) - 1), 3))
    return res


def main() -> None:
    at = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="row name in the results, such as plugged_in or battery")
    ap.add_argument("--precision", choices=["int8", "fp32"], default="int8")
    ap.add_argument("--size", default="768x448")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--minutes", type=float, default=0, help="run this long instead of a number of frames")
    ap.add_argument("--videos", default=at("data", "raw", "meteor", "extracted", "METEOR_Dataset", "Raw Videos"))
    ap.add_argument("--geometry", default=at("runs", "p3_geometry_meteor"))
    ap.add_argument("--results", default=at("results", "p10.json"))
    a = ap.parse_args()
    with open(at("configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    c = g["p10_deploy"]
    m = g["p8_test"]["models"][c["model"]]
    geo = lambda v: os.path.join(a.geometry, f"meteor_{os.path.basename(v)[:-4]}_geometry.npz")  # noqa: E731
    videos = [v for v in sorted(glob.glob(os.path.join(a.videos, "*.MP4"))) if os.path.exists(geo(v))]
    if not videos:
        raise SystemExit(f"no video with a camera file in {a.videos}")
    with np.load(geo(videos[0])) as z:
        maps = z["map_x"], z["map_y"]
    cv2.setNumThreads(a.threads)
    pipe = LanePipeline(at("runs", "p10", f"{c['model']}_{a.size}_{a.precision}.onnx"), maps, (m["ego"], m["road"]), a.threads)
    src = frames(videos, 15)
    for _ in range(a.warmup):
        pipe(next(src)[1])
    before, start, ms, when = machine(), time.time(), [], []
    while (time.time() - start < 60 * a.minutes) if a.minutes else (len(ms) < a.frames):
        ms.append(pipe(next(src)[1])[2])
        when.append(time.time() - start)
    res = {"model": c["model"], "precision": a.precision, "size": a.size, "threads": a.threads, "machine": before,
           **summary(np.array(ms), np.array(when), c["max_p99_ms"])}
    old = {}
    if os.path.exists(a.results):
        with open(a.results, encoding="utf-8") as fh:
            old = json.load(fh)
    old.setdefault("latency", {})[a.name] = res
    with open(a.results + ".part", "w", encoding="utf-8") as fh:
        json.dump(old, fh, indent=1)
    os.replace(a.results + ".part", a.results)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
