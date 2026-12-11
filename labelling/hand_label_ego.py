"""Hand-label the ego lane on the P1 Test 3 frames: click the path, the tool gives it the vehicle width.

You click points along the centre of where the car will drive, from near to far, as far as the path is
visible. Each click is cast onto the road plane (that clip's camera height and ground normal), the path
starts under the camera, and a corridor of the label width (configs/gates.yaml: labels.ego_width_m) is
built along it on the road and drawn back into the image, the same way the auto-labels are drawn. You
judge the path; the geometry supplies the width.

Keys:  left click = add point   right click / u = undo   r = restart frame
       Enter / s = save          k = skip (unlabellable; you are asked for a reason in the terminal)
       f = toggle the "2 s later" view   q = quit (progress is kept)

To redo frames (a wrong skip, a label to correct), give their draw-order numbers: --redo 1 7. Their saved
result is removed and they are offered again first. The scorer uses the first n day / n night labelled
frames in draw order, so redoing a skip never adds a frame.

Frames are offered in the draw order of order.csv until the day and night quotas are labelled. A saved
path with no pixels in the scored band (every scored pixel hidden by road users) is kept as "unscorable"
and, like a skip, is replaced by the next frame of the same condition.

  python labelling/hand_label_ego.py --frames data/p1_test3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

from ego_labels import load_label_gates, strip_mask

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from p1_learnability import frame_masks, load_gates  # noqa: E402

WIN = "ego lane: click the path (Enter save, u undo, r restart, k skip, f future, q quit)"


def ground_point(K: np.ndarray, n_up: np.ndarray, h: float, uv: tuple[float, float]) -> np.ndarray | None:
    """Camera-frame point where the pixel's ray meets the road plane n_up . X = -h (None above the horizon)."""
    n = np.asarray(n_up, dtype=float) / np.linalg.norm(n_up)
    ray = np.linalg.solve(K, np.array([uv[0], uv[1], 1.0]))
    d = float(n @ ray)
    if d >= -1e-6:
        return None
    return ray * (-h / d)


def car_start_px(K: np.ndarray, n_up: np.ndarray, h: float, max_row: float) -> tuple[int, int] | None:
    """Pixel of the road point straight ahead of the camera (on the car's centre line) nearest the car that
    is still visible above ``max_row``. The driven path always starts here. Geometry only: it says where
    the car is, not where it goes."""
    n = np.asarray(n_up, float) / np.linalg.norm(n_up)
    f = np.array([0.0, 0.0, 1.0]) - n[2] * n
    f /= np.linalg.norm(f)
    for d in np.arange(1.0, 15.0, 0.25):
        P = -h * n + d * f
        u, v = K[0, 0] * P[0] / P[2] + K[0, 2], K[1, 1] * P[1] / P[2] + K[1, 2]
        if v < max_row - 4:
            return int(round(u)), int(round(v))
    return None


def corridor_edges(points: list[np.ndarray], n_up: np.ndarray, h: float, width_m: float,
                   step_m: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Left/right corridor edges along the path [foot under the camera] + ground points."""
    n = np.asarray(n_up, dtype=float) / np.linalg.norm(n_up)
    path = [-h * n] + [np.asarray(p, dtype=float) for p in points]
    dense = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step_m)))
        dense += [a + (b - a) * s for s in np.linspace(0, 1, k + 1)[1:]]
    P = np.array(dense)
    tang = np.gradient(P, axis=0)
    lat = np.cross(n, tang)  # n_up x forward = car's right... sign fixed below
    lat -= np.outer(lat @ n, n)
    lat /= np.maximum(np.linalg.norm(lat, axis=1, keepdims=True), 1e-9)
    # image x grows to the right: make "lat" point to +x (camera right) for a forward path
    if float(np.median(lat[:, 0])) < 0:
        lat = -lat
    half = 0.5 * width_m
    return P - half * lat, P + half * lat


def corridor_mask(shape: tuple[int, int], K: np.ndarray, n_up: np.ndarray, h: float, points: list[np.ndarray],
                  width_m: float) -> np.ndarray:
    if not points:
        return np.zeros(shape, bool)
    left, right = corridor_edges(points, n_up, h, width_m)
    return strip_mask(shape, K, left, right)


def todo(order: list[dict], done: dict[str, dict], n_day: int, n_night: int) -> list[dict]:
    """Frames still to offer: in draw order, per condition, until that condition's quota is labelled."""
    out = []
    for cond, quota in (("day", n_day), ("night", n_night)):
        have = sum(1 for r in order if r["condition"] == cond and done.get(r["name"], {}).get("status") == "labelled")
        for r in order:
            if have >= quota:
                break
            if r["condition"] == cond and r["name"] not in done:
                out.append(r)
                have += 1
    return sorted(out, key=lambda r: int(r["order"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="folder written by p1_test3_frames.py")
    ap.add_argument("--n-day", type=int, default=15)
    ap.add_argument("--n-night", type=int, default=5)
    ap.add_argument("--redo", type=int, nargs="*", default=[], help="draw-order numbers to label again")
    a = ap.parse_args()
    width = load_label_gates()["ego_width_m"]
    lg = load_gates()
    with open(os.path.join(a.frames, "order.csv"), encoding="utf-8-sig") as fh:
        order = list(csv.DictReader(fh))
    out_dir = os.path.join(a.frames, "hand")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.json")
    done: dict[str, dict] = json.load(open(log_path, encoding="utf-8")) if os.path.exists(log_path) else {}
    for r in order:
        if int(r["order"]) in a.redo and r["name"] in done:
            print(f"#{r['order']}: previous result ({done[r['name']]['status']}) removed; offered again")
            done.pop(r["name"])
            png = os.path.join(out_dir, r["name"] + ".png")
            if os.path.exists(png):
                os.remove(png)
    json.dump(done, open(log_path, "w", encoding="utf-8"), indent=1)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    while True:
        queue = todo(order, done, a.n_day, a.n_night)
        if not queue:
            break
        r = queue[0]
        img = cv2.imread(os.path.join(a.frames, r["name"] + ".jpg"))
        fut = cv2.imread(os.path.join(a.frames, r["name"] + "_future.jpg"))
        z = np.load(os.path.join(a.frames, r["name"] + ".npz"))
        K, n_up, h = z["K"], z["n_up"], float(z["h"])
        H, W = img.shape[:2]
        clicks: list[tuple[int, int]] = []
        state = {"future": False}

        def on_mouse(ev, x, y, flags, param):
            if ev == cv2.EVENT_LBUTTONDOWN and ground_point(K, n_up, h, (x, y)) is not None:
                clicks.append((x, y))
            elif ev == cv2.EVENT_RBUTTONDOWN and clicks:
                clicks.pop()

        cv2.setMouseCallback(WIN, on_mouse)
        start = car_start_px(K, n_up, h, float(z["rows"][1]) if "rows" in z else H)
        n_lab = sum(1 for v in done.values() if v.get("status") == "labelled")
        while True:
            pts = [ground_point(K, n_up, h, c) for c in clicks]
            m = corridor_mask((H, W), K, n_up, h, [p for p in pts if p is not None], width)
            view = img.copy()
            view[m] = (0.55 * view[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
            hor = z["horizon"]
            hp = np.stack([np.arange(W), hor], 1)
            hp = hp[np.isfinite(hp[:, 1])].astype(np.int32)
            cv2.polylines(view, [hp], False, (255, 200, 0), 1)
            if start is not None:  # where the car is: the path starts here
                cv2.drawMarker(view, start, (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
                cv2.putText(view, "car", (start[0] + 10, start[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 255, 255), 1, cv2.LINE_AA)
            for c in clicks:
                cv2.circle(view, c, 4, (0, 0, 255), -1)
            cv2.polylines(view, [np.array(clicks, np.int32)], False, (0, 0, 255), 1) if len(clicks) > 1 else None
            if state["future"] and fut is not None:
                view[H - fut.shape[0]:, W - fut.shape[1]:] = fut
                cv2.rectangle(view, (W - fut.shape[1], H - fut.shape[0]), (W - 1, H - 1), (255, 255, 255), 1)
            cv2.rectangle(view, (0, 0), (W, 24), (0, 0, 0), -1)
            cv2.putText(view, f"#{r['order']} {r['condition']}  labelled {n_lab}  points {len(clicks)}",
                        (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WIN, view)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10, ord("s")):
                if not clicks:
                    print("no points: click the path, or press k to skip the frame")
                    continue
                cv2.imwrite(os.path.join(out_dir, r["name"] + ".png"), m.astype(np.uint8))
                n_scored = int((m & frame_masks(dict(z), lg)[0]).sum())
                status = "labelled" if n_scored > 0 else "unscorable"
                done[r["name"]] = {"status": status, "clicks": clicks, "condition": r["condition"], "scored_px": n_scored}
                if status == "unscorable":
                    print(f"#{r['order']}: the path has no pixels in the scored band (3-30 m, road users excluded); "
                          f"kept as unscorable, the next {r['condition']} frame replaces it")
                break
            if key == ord("k"):
                reason = input(f"#{r['order']} skip reason (e.g. no road visible, junction, blocked): ").strip()
                done[r["name"]] = {"status": "skipped", "reason": reason or "unspecified", "condition": r["condition"]}
                break
            if key in (ord("u"),) and clicks:
                clicks.pop()
            elif key == ord("r"):
                clicks.clear()
            elif key == ord("f"):
                state["future"] = not state["future"]
            elif key == ord("q"):
                json.dump(done, open(log_path, "w", encoding="utf-8"), indent=1)
                cv2.destroyAllWindows()
                print(f"saved progress: {n_lab} labelled")
                return
        json.dump(done, open(log_path, "w", encoding="utf-8"), indent=1)
    cv2.destroyAllWindows()
    lab = [k for k, v in done.items() if v["status"] == "labelled"]
    skip = {k: v["reason"] for k, v in done.items() if v["status"] == "skipped"}
    print(f"done: {len(lab)} labelled, {len(skip)} skipped {skip if skip else ''} -> {out_dir}")


if __name__ == "__main__":
    main()
