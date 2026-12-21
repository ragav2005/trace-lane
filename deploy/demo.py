"""P10: live overlay of the ego lane and the road on a video, with the measured speed.

  python deploy/demo.py --video clip.MP4 --geometry clip_geometry.npz                    # window; q quits
  python deploy/demo.py --video clip.MP4 --geometry clip_geometry.npz --save out.mp4 --no-window

The video plays in real time at ``--fps`` (15). Frames are decoded in a second thread. The time shown is camera frame to
masks, the same as in deploy/benchmark.py; "shown" is the frame rate that was really reached, drawing included.
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import LanePipeline  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROAD, EGO = (200, 140, 40), (60, 200, 60)      # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def blend(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    m = mask.astype(np.uint8)
    if m.any():
        tint = cv2.addWeighted(img, 1 - alpha, np.full_like(img, color), alpha, 0)
        cv2.copyTo(tint, m, img)


def draw(view: np.ndarray, ego: np.ndarray, road: np.ndarray, lines: list[str]) -> np.ndarray:
    """Overlay on a copy of ``view``: road, ego lane with its outline, a text panel and a legend."""
    img = view.copy()
    blend(img, road & ~ego, ROAD, 0.35)
    blend(img, ego, EGO, 0.45)
    cv2.drawContours(img, cv2.findContours(ego.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, EGO, 2, cv2.LINE_AA)
    h = 14 + 24 * len(lines)
    img[8:8 + h, 8:372] = img[8:8 + h, 8:372] // 3
    for k, s in enumerate(lines):
        cv2.putText(img, s, (18, 32 + 24 * k), FONT, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    w = img.shape[1]
    img[8:62, w - 140:w - 8] = img[8:62, w - 140:w - 8] // 3
    for k, (name, c) in enumerate((("ego lane", EGO), ("road", ROAD))):
        cv2.rectangle(img, (w - 130, 18 + 22 * k), (w - 116, 32 + 22 * k), c, -1)
        cv2.putText(img, name, (w - 108, 31 + 22 * k), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def decode(video: str, step: int, out: queue.Queue, stop: threading.Event, start: int, end: int | None) -> None:
    cap, k = cv2.VideoCapture(video), start
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    while not stop.is_set() and (end is None or k < end) and cap.grab():
        if (k - start) % step == 0:
            ok, f = cap.retrieve()
            while ok and not stop.is_set():
                try:
                    out.put(f, timeout=0.2)
                    break
                except queue.Full:
                    pass
        k += 1
    cap.release()
    while not stop.is_set():
        try:
            out.put(None, timeout=0.2)
            return
        except queue.Full:
            pass


def play(pipe: LanePipeline, video: str, fps: float, title: str, save: str | None, window: bool, start_s: float, seconds: float | None) -> dict:
    cap = cv2.VideoCapture(video)
    src = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not src:
        raise SystemExit(f"cannot read {video}")
    step = max(1, round(src / fps))
    fps, first = src / step, int(start_s * src)
    q, stop = queue.Queue(8), threading.Event()
    end = None if seconds is None else first + int(seconds * src)
    t = threading.Thread(target=decode, args=(video, step, q, stop, first, end), daemon=True)
    t.start()
    writer, ms, done, late = None, [], deque(maxlen=30), 0
    begin = None
    try:
        while (frame := q.get()) is not None:
            view, (ego, road), stages = pipe(frame)
            ms.append(sum(stages))
            now = np.median(ms[-30:])
            shown = (len(done) - 1) / (done[-1] - done[0]) if len(done) > 1 else 0.0
            img = draw(view, ego, road, [title, f"{now:.0f} ms per frame ({1000 / now:.0f} FPS possible)", f"shown at {shown:.0f} FPS, laptop CPU"])
            if save and writer is None:
                writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img.shape[1], img.shape[0]))
            if writer:
                writer.write(img)
            begin = begin or time.perf_counter()
            wait = begin + len(ms) / fps - time.perf_counter()
            late += wait < 0
            if wait > 0:
                time.sleep(wait)
            done.append(time.perf_counter())
            if window:
                cv2.imshow("trace-lane", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stop.set()
        t.join()
        if writer:
            writer.release()
        if window:
            cv2.destroyAllWindows()
    if not ms:
        raise SystemExit(f"no frame read from {video}")
    return {"frames": len(ms), "fps": round(fps, 1), "p50_ms": round(float(np.median(ms)), 1),
            "p99_ms": round(float(np.percentile(ms, 99)), 1), "late_frames": late}


def main() -> None:
    at = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--geometry", required=True, help="file with the lens maps map_x and map_y")
    ap.add_argument("--title", default="trace-lane")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--start", type=float, default=0, help="seconds into the video")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--save", default=None, help="also write the overlay to this mp4")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    with open(at("configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    name = g["p10_deploy"]["model"]
    m = g["p8_test"]["models"][name]
    with np.load(a.geometry) as z:
        maps = z["map_x"], z["map_y"]
    pipe = LanePipeline(at("runs", "p10", f"{name}_768x448_int8.onnx"), maps, (m["ego"], m["road"]), a.threads)
    print(play(pipe, a.video, a.fps, a.title, a.save, not a.no_window, a.start, a.seconds))


if __name__ == "__main__":
    main()
