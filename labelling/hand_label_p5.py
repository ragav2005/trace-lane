"""Hand-label the P5 frames: road, ego (driven path) and opposite lane, per docs/P5_GUIDELINE.md.

Each frame has three layers; press 1 / 2 / 3 to switch:

  1 road      polygons around the paved or compacted carriageway (several if a median splits it)
  2 ego       click the centre of where the car actually drives, near to far (press f for "2 s later");
              the tool gives the path the vehicle width on the road plane, as in P1
  3 opposite  polygons around the road carrying oncoming traffic (right of the centreline; the far
              carriageway of a divided road), or nothing if none is visible

Keys:  left click = add point      right click / u = undo point     n = close polygon, start a new one
       r = clear the current layer    f = toggle the "2 s later" view    o = toggle "oncoming traffic visible"
       Enter / s = save frame     k = skip frame (reason asked in the terminal)     q = quit (progress kept)

Saved per frame: hand/<name>.png with bit 1 = road, bit 2 = ego, bit 4 = opposite, and the clicks,
polygons and flags in hand/log.json. Frames are offered in draw order until each condition's quota is
labelled; a skip is replaced by the next frame of the same condition.

  python labelling/hand_label_p5.py --frames data/p5_val --split val
  python labelling/hand_label_p5.py --frames data/p5_test --split test
  python labelling/hand_label_p5.py --frames data/p5_val --split val --redo 1   # label draw-order #1 again
  python labelling/hand_label_p5.py --frames data/p5_val --oncoming-pass 76 81   # set only the oncoming flag (no numbers: all frames)
  python labelling/hand_label_p5.py --frames data/p5_test --repeat     # blind relabel for the agreement check
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import cv2
import numpy as np

from ego_labels import load_gates, load_label_gates
from hand_label_ego import car_start_px, corridor_mask, ground_point

ROAD, EGO, OPP = 1, 2, 4
LAYERS = {1: ("road", (255, 120, 0)), 2: ("ego", (0, 255, 0)), 3: ("opposite", (255, 0, 255))}
WIN = "P5 label: 1 road  2 ego  3 opposite | n new polygon, u undo, r clear, o oncoming, f future, Enter save, k skip, q quit"


def polygon_mask(shape: tuple[int, int], polys: list[list[tuple[int, int]]]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in polys:
        if len(p) >= 3:
            cv2.fillPoly(m, [np.array(p, np.int32)], 1)
    return m.astype(bool)


def encode(road: np.ndarray, ego: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """One PNG per frame. The opposite lane is road by definition, so it is always written as road too."""
    return ((road | opp) * ROAD + ego * EGO + opp * OPP).astype(np.uint8)


def decode(png: np.ndarray) -> dict[str, np.ndarray]:
    return {"road": (png & ROAD) > 0, "ego": (png & EGO) > 0, "opposite": (png & OPP) > 0}


def todo(order: list[dict], done: dict[str, dict], quotas: dict[str, int]) -> list[dict]:
    """Frames still to offer: in draw order, per condition, until that condition's quota is labelled."""
    out = []
    for cond, quota in quotas.items():
        have = sum(1 for r in order if r["condition"] == cond and done.get(r["name"], {}).get("status") == "labelled")
        for r in order:
            if have >= quota:
                break
            if r["condition"] == cond and r["name"] not in done:
                out.append(r)
                have += 1
    return sorted(out, key=lambda r: int(r["order"]))


def repeat_set(order: list[dict], done: dict[str, dict], n: int, seed: int) -> list[dict]:
    """The frames for the blind relabel: a seeded draw of ``n`` labelled frames."""
    import random
    lab = [r for r in order if done.get(r["name"], {}).get("status") == "labelled"]
    return sorted(random.Random(seed).sample(lab, min(n, len(lab))), key=lambda r: int(r["order"]))


def label_frame(frames_dir: str, r: dict, width: float, header: str) -> dict | None:
    """Interactive labelling of one frame. Returns the result dict, or None on quit."""
    img = cv2.imread(os.path.join(frames_dir, r["name"] + ".jpg"))
    fut = cv2.imread(os.path.join(frames_dir, r["name"] + "_future.jpg"))
    z = np.load(os.path.join(frames_dir, r["name"] + ".npz"))
    K, n_up, h = z["K"], z["n_up"], float(z["h"])
    H, W = img.shape[:2]
    polys = {1: [[]], 3: [[]]}
    clicks: list[tuple[int, int]] = []
    st = {"layer": 1, "future": False, "oncoming": False}

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            if st["layer"] == 2:
                if ground_point(K, n_up, h, (x, y)) is not None:
                    clicks.append((x, y))
            else:
                polys[st["layer"]][-1].append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            undo()

    def undo():
        if st["layer"] == 2:
            if clicks:
                clicks.pop()
        else:
            ps = polys[st["layer"]]
            if ps[-1]:
                ps[-1].pop()
            elif len(ps) > 1:
                ps.pop()

    cv2.setMouseCallback(WIN, on_mouse)
    start = car_start_px(K, n_up, h, float(z["rows"][1]))
    hp = np.stack([np.arange(W), z["horizon"]], 1)
    hp = hp[np.isfinite(hp[:, 1])].astype(np.int32)
    ign = z["obstacle"] | z["hood"] | ~z["valid"]
    while True:
        opp = polygon_mask((H, W), polys[3])
        road = polygon_mask((H, W), polys[1]) | opp  # the opposite lane is road too
        pts = [ground_point(K, n_up, h, c) for c in clicks]
        ego = corridor_mask((H, W), K, n_up, h, [p for p in pts if p is not None], width)
        view = img.copy()
        for m, col, a in ((road, LAYERS[1][1], 0.30), (opp, LAYERS[3][1], 0.35), (ego, LAYERS[2][1], 0.40)):
            view[m] = ((1 - a) * view[m] + a * np.array(col)).astype(np.uint8)
        edge = cv2.morphologyEx(ign.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        view[edge] = (0, 0, 255)  # road users / bonnet: ignored when scoring
        cv2.polylines(view, [hp], False, (255, 200, 0), 1)
        if start is not None:
            cv2.drawMarker(view, start, (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cur = polys.get(st["layer"], [[]])[-1] if st["layer"] != 2 else clicks
        col = LAYERS[st["layer"]][1]
        for c in cur:
            cv2.circle(view, c, 4, col, -1)
        if len(cur) > 1:
            cv2.polylines(view, [np.array(cur, np.int32)], st["layer"] != 2, col, 1)
        if st["future"] and fut is not None:
            view[H - fut.shape[0]:, W - fut.shape[1]:] = fut
            cv2.rectangle(view, (W - fut.shape[1], H - fut.shape[0]), (W - 1, H - 1), (255, 255, 255), 1)
        cv2.rectangle(view, (0, 0), (W, 24), (0, 0, 0), -1)
        cv2.putText(view, f"{header} | layer {LAYERS[st['layer']][0]} | oncoming {'YES' if st['oncoming'] else 'no'}",
                    (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, view)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("1"), ord("2"), ord("3")):
            st["layer"] = key - ord("0")
        elif key == ord("n") and st["layer"] != 2 and len(polys[st["layer"]][-1]) >= 3:
            polys[st["layer"]].append([])
        elif key == ord("u"):
            undo()
        elif key == ord("r"):
            if st["layer"] == 2:
                clicks.clear()
            else:
                polys[st["layer"]] = [[]]
        elif key == ord("f"):
            st["future"] = not st["future"]
        elif key == ord("o"):
            st["oncoming"] = not st["oncoming"]
        elif key in (13, 10, ord("s")):
            if not road.any():
                print("no road polygon: draw the road (layer 1), or press k to skip the frame")
                continue
            if not clicks:
                print("no ego path: click where the car drives (layer 2), or press k to skip the frame")
                continue
            return {"status": "labelled", "condition": r["condition"], "oncoming": st["oncoming"],
                    "road_polys": [p for p in polys[1] if len(p) >= 3], "ego_clicks": clicks,
                    "opposite_polys": [p for p in polys[3] if len(p) >= 3],
                    "mask": encode(road, ego, opp)}
        elif key == ord("k"):
            reason = input(f"{r['name']} skip reason (e.g. no road visible, car park, blocked view): ").strip()
            return {"status": "skipped", "reason": reason or "unspecified", "condition": r["condition"]}
        elif key == ord("q"):
            return None


def oncoming_pass(frames_dir: str, out_dir: str, done: dict[str, dict], order: list[dict], log_path: str,
                  only: list[int] | None = None) -> None:
    """Set only the oncoming flag on frames already labelled (or just the draw-order numbers in ``only``):
    o toggles, Enter keeps and moves on, b goes back, q stops. Masks are not touched."""
    names = [r["name"] for r in order if done.get(r["name"], {}).get("status") == "labelled"
             and (not only or int(r["order"]) in only)]
    k = 0
    while 0 <= k < len(names):
        n = names[k]
        img = cv2.imread(os.path.join(frames_dir, n + ".jpg"))
        fut = cv2.imread(os.path.join(frames_dir, n + "_future.jpg"))
        H, W = img.shape[:2]
        view = img.copy()
        if fut is not None:
            view[H - fut.shape[0]:, W - fut.shape[1]:] = fut
        while True:
            v = view.copy()
            on = done[n]["oncoming"]
            cv2.rectangle(v, (0, 0), (W, 24), (0, 0, 0), -1)
            cv2.putText(v, f"{k + 1}/{len(names)} {n[:7]}  oncoming {'YES' if on else 'no'}   o toggle, Enter next, b back, q quit",
                        (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255) if on else (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WIN, v)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("o"):
                done[n]["oncoming"] = not on
            elif key in (13, 10, ord("s"), ord("b"), ord("q")):
                break
        with open(log_path + ".part", "w", encoding="utf-8") as fh:
            json.dump(done, fh, indent=1)
        os.replace(log_path + ".part", log_path)
        if key == ord("q"):
            break
        k += -1 if key == ord("b") else 1
    cv2.destroyAllWindows()
    print(f"oncoming: {sum(done[n]['oncoming'] for n in names)} of {len(names)} labelled frames")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="data/p5_val or data/p5_test (from p5_testset.py draw)")
    ap.add_argument("--split", choices=["val", "test"], help="whose quotas apply (configs/gates.yaml p5_hand_labels)")
    ap.add_argument("--repeat", action="store_true", help="blind relabel of the agreement frames into hand_repeat/")
    ap.add_argument("--redo", type=int, nargs="*", default=[], help="draw-order numbers to label again")
    ap.add_argument("--oncoming-pass", type=int, nargs="*", default=None,
                    help="only set the oncoming flag: on all labelled frames, or on the draw-order numbers given")
    a = ap.parse_args()
    width = load_label_gates()["ego_width_m"]
    cfg = load_gates()["p5_hand_labels"]
    with open(os.path.join(a.frames, "order.csv"), encoding="utf-8-sig") as fh:
        order = list(csv.DictReader(fh))
    first_log = os.path.join(a.frames, "hand", "log.json")
    out_dir = os.path.join(a.frames, "hand_repeat" if a.repeat else "hand")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.json")
    done: dict[str, dict] = json.load(open(log_path, encoding="utf-8")) if os.path.exists(log_path) else {}
    for r in order:
        if int(r["order"]) in a.redo and done.pop(r["name"], None) is not None:
            print(f"#{r['order']}: previous result removed; offered again")
            png = os.path.join(out_dir, r["name"] + ".png")
            if os.path.exists(png):
                os.remove(png)
    if a.oncoming_pass is not None:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        oncoming_pass(a.frames, out_dir, done, order, log_path, a.oncoming_pass)
        return
    if a.repeat:
        first = json.load(open(first_log, encoding="utf-8"))
        rep = repeat_set(order, first, cfg["agreement_frames"], cfg["seed"])
        queue_fn = lambda: [r for r in rep if r["name"] not in done]  # noqa: E731
    else:
        if not a.split:
            raise SystemExit("--split val|test is required")
        queue_fn = lambda: todo(order, done, cfg["quotas"][a.split])  # noqa: E731
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    while True:
        queue = queue_fn()
        if not queue:
            break
        r = queue[0]
        n_lab = sum(1 for v in done.values() if v.get("status") == "labelled")
        res = label_frame(a.frames, r, width, f"#{r['order']} {r['condition']}  labelled {n_lab}  left {len(queue)}")
        if res is None:
            break
        if res["status"] == "labelled":
            cv2.imwrite(os.path.join(out_dir, r["name"] + ".png"), res.pop("mask"))
        done[r["name"]] = res
        with open(log_path + ".part", "w", encoding="utf-8") as fh:
            json.dump(done, fh, indent=1)
        os.replace(log_path + ".part", log_path)
    cv2.destroyAllWindows()
    lab = [v for v in done.values() if v["status"] == "labelled"]
    print(f"{len(lab)} labelled ({sum(v['oncoming'] for v in lab)} with oncoming traffic), "
          f"{sum(v['status'] == 'skipped' for v in done.values())} skipped -> {out_dir}")


if __name__ == "__main__":
    main()
