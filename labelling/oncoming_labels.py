"""Oncoming-lane labels from METEOR's annotated road-user tracks, and the P1 Test 2 audit (oncoming part).

Each annotated vehicle's box bottom edge is cast onto the ground plane (rigid-mount normal, clip median
camera height), moved into the VO world frame (scaled by the GPS/VO ratio around that moment) and
followed over its track. A track is oncoming when it moves at >= 2 m/s with a heading within 30 deg
of opposite to the ego car's [est.], over >= 1.5 s and >= 3 m. Keep-left: an oncoming track whose
footprint sits mostly left of the ego path is a wrong-side vehicle and is ignored, not labelled.
Only frames inside usable 3 s segments of Plan C-accepted clips are used. Ground casting is trusted to
40 m [est.]: beyond it one pixel of box-bottom jitter moves the point by metres, and distant vehicles
ahead looked like they were rushing toward the car.

  audit: python labelling/oncoming_labels.py audit --geometry runs/p1_geometry_labels/*_geometry.npz --out runs/labels_p1/oncoming
  score: python labelling/oncoming_labels.py score --csv runs/labels_p1/oncoming/tracks.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import re

import cv2
import numpy as np
import yaml

from ego_labels import ClipGeometry, footprint_edges, inside, load_label_gates, project
from lens_model import pixels_to_bearings, virtual_pitch_R

HERE = os.path.dirname(__file__)
VEHICLES = {"Car", "Truck", "Bus", "MotorBike", "Scooter", "MotorizedTricycle", "Bicycle", "Van", "Tractor", "Auto", "Motorcycle"}
_BLOCK = re.compile(rb"<object>(.*?)</object>", re.S)
_NAME = re.compile(rb"^\s*<name>([^<]+)</name>")
_BOX = re.compile(rb"<xmin>([-\d.]+)</xmin>\s*<ymin>([-\d.]+)</ymin>\s*<xmax>([-\d.]+)</xmax>\s*<ymax>([-\d.]+)</ymax>")
_TID = re.compile(rb"<name>track_id</name>\s*<value>\s*(\d+)\s*</value>")


def load_quality_gates(path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, "..", "configs", "gates.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["quality_gates"]


def parse_objects(xml: bytes) -> list[dict]:
    out = []
    for blk in _BLOCK.findall(xml):
        n, b, t = _NAME.search(blk), _BOX.search(blk), _TID.search(blk)
        if n and b and t:
            out.append({"name": n.group(1).decode(), "box": tuple(float(v) for v in b.groups()), "track": int(t.group(1))})
    return out


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def ground_points(px_src: np.ndarray, lens: dict, pitch_deg: float, n_up: np.ndarray, height_m: float) -> np.ndarray:
    """Source pixels -> metric ground points in the virtual camera frame (NaN for rays at/above the horizon)."""
    rays = pixels_to_bearings(np.asarray(px_src, float), lens["f"], lens["k1"], lens.get("k2", 0.0), (lens["cx"], lens["cy"]))
    rv = rays @ virtual_pitch_R(pitch_deg)
    n = np.asarray(n_up, float) / np.linalg.norm(n_up)
    d = rv @ n
    out = np.full((len(rv), 3), np.nan)
    ok = d < -1e-3  # pointing down toward the road
    out[ok] = rv[ok] * (-height_m / d[ok])[:, None]
    return out


def ego_forward_world(poses: np.ndarray, i: int, n_up: np.ndarray) -> np.ndarray:
    """Ego heading at frame i in the world frame, in the road plane."""
    R = poses[i][:3, :3]
    up = R @ (np.asarray(n_up, float) / np.linalg.norm(n_up))
    f = R[:, 2] - (R[:, 2] @ up) * up
    return f / np.linalg.norm(f)


def classify_track(t: np.ndarray, P_m: np.ndarray, ego_fwd: np.ndarray, up: np.ndarray, min_speed: float,
                   max_dev_deg: float, min_dur: float, min_dist: float) -> dict:
    """Oncoming / same / crossing / parked from a track's metric world ground positions (N,3)."""
    dur = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    if dur < min_dur:
        return {"cls": "short", "dur_s": round(dur, 2)}
    k = max(1, len(t) // 3)
    a, b = np.median(P_m[:k], axis=0), np.median(P_m[-k:], axis=0)
    ta, tb = float(np.median(t[:k])), float(np.median(t[-k:]))
    v = (b - a) - ((b - a) @ up) * up
    dist = float(np.linalg.norm(v))
    speed = dist / max(tb - ta, 1e-6)
    res = {"dur_s": round(dur, 2), "dist_m": round(dist, 2), "speed_mps": round(speed, 2)}
    if speed < min_speed or dist < min_dist:
        return {**res, "cls": "parked_or_slow"}
    ang = math.degrees(math.acos(float(np.clip((v / dist) @ ego_fwd, -1.0, 1.0))))
    res["angle_to_ego_deg"] = round(ang, 1)
    if ang >= 180.0 - max_dev_deg:
        return {**res, "cls": "oncoming"}
    if ang <= max_dev_deg:
        return {**res, "cls": "same_direction"}
    return {**res, "cls": "crossing"}


def lateral_offset(obj_cam: np.ndarray, feet: np.ndarray, lats: np.ndarray) -> float | None:
    """Signed offset (m, + = right) of a ground point from the ego path, at the path sample nearest in depth."""
    if len(feet) == 0:
        return None
    k = int(np.argmin(np.abs(feet[:, 2] - obj_cam[2])))
    return float((obj_cam - feet[k]) @ lats[k])


# --------------------------------------------------------------------------- #
# Tracks of one clip
# --------------------------------------------------------------------------- #
class ClipTracks:
    oncoming_sides_only = False  # True: the side of the ego path is computed for oncoming tracks only

    def __init__(self, g: ClipGeometry, lg: dict, qg: dict):
        self.g, self.lg, self.qg = g, lg, qg
        self.up_cam = g.n_up / np.linalg.norm(g.n_up)
        self.tracks: dict[int, dict] = {}
        for i, t in enumerate(g.ts):
            if not inside(g.usable, t, t):
                continue
            s = self.scale_at(t)
            if s is None:
                continue
            xml = g.boxes.xml(int(g.frame_idx[i]))
            if xml is None:
                continue
            for o in parse_objects(xml):
                x0, y0, x1, y1 = o["box"]
                if o["name"] not in VEHICLES or (y1 - y0) < qg["min_track_box_height_px"]:
                    continue
                gp = ground_points(np.array([[x0, y1], [(x0 + x1) / 2, y1], [x1, y1]]), g.lens, g.pitch, g.n_up, g.h)
                if not np.isfinite(gp).all() or gp[1][2] > lg["oncoming_max_range_m"]:
                    continue
                T = g.poses[i]
                world_vo = (T[:3, :3] @ (gp / s).T).T + T[:3, 3]  # VO units
                tr = self.tracks.setdefault(o["track"], {"name": o["name"], "i": [], "t": [], "cam": [], "w_vo": [], "s": [], "box": []})
                tr["i"].append(i)
                tr["t"].append(float(t))
                tr["cam"].append(gp)
                tr["w_vo"].append(world_vo)
                tr["s"].append(s)
                tr["box"].append(o["box"])
        self.classify()

    def scale_at(self, t: float, half: float = 1.5) -> float | None:
        g = self.g
        t0, t1 = max(g.ts[0], t - half), min(g.ts[-1], t + half)
        i0, i1 = int(np.searchsorted(g.ts, t0)), int(np.searchsorted(g.ts, t1 + 1e-9)) - 1
        d_vo = g.vo_cum[i1] - g.vo_cum[i0]
        d_gps = float(np.interp(g.ts[i1], g.gps_t, g.gps_cum) - np.interp(g.ts[i0], g.gps_t, g.gps_cum))
        return d_gps / d_vo if d_vo > 1e-9 and d_gps > 0.5 else None

    def classify(self) -> None:
        lg, qg, g = self.lg, self.qg, self.g
        half_w = 0.5 * lg["ego_width_m"]
        for tid, tr in self.tracks.items():
            t = np.array(tr["t"])
            s_med = float(np.median(tr["s"]))
            centre_m = np.array([w[1] for w in tr["w_vo"]]) * s_med  # metric world, one scale per track
            mid = tr["i"][len(tr["i"]) // 2]
            up_w = g.poses[mid][:3, :3] @ self.up_cam
            fwd = ego_forward_world(g.poses, mid, g.n_up)
            tr.update(classify_track(t, centre_m, fwd, up_w, lg["oncoming_min_speed_mps"], lg["oncoming_max_heading_dev_deg"],
                                     qg["min_track_duration_sec"], qg["min_track_distance_m"]))
            # side of the ego path at every detection (frame-i camera coordinates)
            sides = []
            if tr["cls"] != "oncoming" and self.oncoming_sides_only:
                tr.update(offsets_m=[], right_frac=None, right_of_ego=False)
                continue
            for i, gp in zip(tr["i"], tr["cam"]):
                sc = self.scale_at(g.ts[i])
                if sc is None:
                    continue
                horizon = min(5.0, g.ts[-1] - g.ts[i])
                left, right = footprint_edges(g.poses, g.ts, i, sc, g.n_up, g.h, 0.0, horizon)
                feet = 0.5 * (left + right)
                lats = np.array([self._lat(g, i, k) for k in range(len(feet))]) if len(feet) else np.zeros((0, 3))
                off = lateral_offset(gp[1], feet, lats)
                if off is not None and gp[1][2] <= feet[-1][2] + 5.0:
                    sides.append(off)
            tr["offsets_m"] = sides
            tr["right_frac"] = round(float(np.mean(np.array(sides) > half_w)), 3) if sides else None
            tr["right_of_ego"] = bool(sides) and float(np.median(sides)) > half_w

    @staticmethod
    def _lat(g: ClipGeometry, i: int, k_rel: int) -> np.ndarray:
        k = min(i + k_rel, len(g.poses) - 1)
        T = np.linalg.inv(g.poses[i]) @ g.poses[k]
        R = T[:3, :3]
        nk = R @ (g.n_up / np.linalg.norm(g.n_up))
        lat = R[:, 0] - (R[:, 0] @ nk) * nk
        return lat / np.linalg.norm(lat)

    def labelled(self) -> list[int]:
        """Track ids that become opposite-lane labels: oncoming and on the right (keep-left rule)."""
        return [tid for tid, tr in self.tracks.items() if tr.get("cls") == "oncoming" and tr["right_of_ego"]]

    def footprint_mask(self, i: int, tids: list[int], window_s: float = 4.0) -> np.ndarray:
        """Opposite-lane footprint in frame i: ground swept by the given tracks within +-window_s."""
        g = self.g
        m = np.zeros((g.H, g.W), np.uint8)
        inv_i = np.linalg.inv(g.poses[i])
        s_i = self.scale_at(g.ts[i])
        if s_i is None:
            return m.astype(bool)
        for tid in tids:
            tr = self.tracks[tid]
            pts = []
            for t, w in zip(tr["t"], tr["w_vo"]):
                if abs(t - g.ts[i]) > window_s:
                    continue
                c = (inv_i[:3, :3] @ w.T).T + inv_i[:3, 3]
                pts.append(c * s_i)  # metric, frame-i camera
            for a, b in zip(pts[:-1], pts[1:]):
                quad = np.array([a[0], a[2], b[2], b[0]])
                if (quad[:, 2] < 1.0).any():
                    continue
                cv2.fillPoly(m, [np.round(project(g.K, quad)).astype(np.int32)], 1)
        return m.astype(bool)


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #
def track_card(ct: ClipTracks, tid: int, k: int) -> np.ndarray:
    """Three frames of a track (start / middle / end) with its box, plus a bird's-eye plot."""
    g, tr = ct.g, ct.tracks[tid]
    sel = [0, len(tr["i"]) // 2, len(tr["i"]) - 1]
    tiles = []
    for j in sel:
        i = tr["i"][j]
        f = g.read_frame(i)
        if f is None:
            f = np.zeros((g.H, g.W, 3), np.uint8)
        from ego_labels import box_polygon
        poly = box_polygon(tr["box"][j], g.lens, g.pitch, g.K)
        fp = ct.footprint_mask(i, [tid])
        f[fp] = (0.5 * f[fp] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        if poly is not None:
            cv2.polylines(f, [poly], True, (0, 0, 255), 2)
        cv2.putText(f, f"t={g.ts[i]:.1f}s", (6, g.H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(f, (g.W // 2, g.H // 2), interpolation=cv2.INTER_AREA))
    # bird's-eye in the middle frame's camera: x right, z forward; 10 px per metre
    bev = np.zeros((g.H // 2, g.H // 2, 3), np.uint8)
    i_mid = tr["i"][sel[1]]
    sc = ct.scale_at(g.ts[i_mid]) or 1.0
    left, right = footprint_edges(g.poses, g.ts, i_mid, sc, g.n_up, g.h, 1.8, min(5.0, g.ts[-1] - g.ts[i_mid]))
    inv = np.linalg.inv(g.poses[i_mid])

    def to_px(p):
        return int(bev.shape[1] / 2 + p[0] * 6), int(bev.shape[0] - 10 - p[2] * 6)
    for a, b in zip(left, right):
        cv2.line(bev, to_px(a), to_px(b), (0, 160, 0), 1)
    for w in tr["w_vo"]:
        c = ((inv[:3, :3] @ w.T).T + inv[:3, 3]) * sc
        cv2.circle(bev, to_px(c[1]), 2, (0, 0, 255), -1)
    tiles.append(bev)
    row = np.hstack(tiles)
    head = np.zeros((26, row.shape[1], 3), np.uint8)
    txt = (f"#{k} {g.clip} track {tid} {tr['name']} {tr.get('speed_mps')} m/s angle {tr.get('angle_to_ego_deg')} "
           f"right {tr.get('right_frac')}")
    cv2.putText(head, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([head, row])


def cmd_audit(a) -> None:
    lg, qg = load_label_gates(), load_quality_gates()
    from p1_plan_c import clip_row, load_geometry_gates, load_plan_c_gates
    pc, geo = load_plan_c_gates(), load_geometry_gates("meteor")
    cts = []
    for p in sorted(set(sum((glob.glob(x) for x in a.geometry), []))):
        g = ClipGeometry(p)
        if g.dataset != "meteor" or g.boxes is None or g.lens is None or not g.ok():
            continue
        with open(g.report_json, encoding="utf-8") as fh:
            row = clip_row(g.clip, json.load(fh), pc["clip_accept_checks"], 60.0, 60.0, geo_gates=geo)
        if not row["accepted"]:
            continue
        ct = ClipTracks(g, lg, qg)
        cls = {}
        for tr in ct.tracks.values():
            cls[tr.get("cls")] = cls.get(tr.get("cls"), 0) + 1
        print(f"{g.clip}: {len(ct.tracks)} vehicle tracks {cls}; labelled oncoming {len(ct.labelled())}")
        cts.append(ct)
    onc = [(c, tid) for c, ct in enumerate(cts) for tid, tr in ct.tracks.items() if tr.get("cls") == "oncoming"]
    side = [o for c, tid in onc for o in cts[c].tracks[tid]["offsets_m"]]
    right_frac = float(np.mean(np.array(side) > 0.5 * lg["ego_width_m"])) if side else None
    lab = [(c, tid) for c, tid in onc if cts[c].tracks[tid]["right_of_ego"]]
    print(f"\noncoming tracks {len(onc)} (labelled after keep-left: {len(lab)}); detections right of the ego path: "
          f"{right_frac if right_frac is None else round(right_frac, 3)} over {len(side)} "
          f"(gate >= {lg['min_oncoming_right_side_fraction']}, before the keep-left filter)")
    rng = random.Random(a.seed)
    left = [(c, tid) for c, tid in onc if not cts[c].tracks[tid]["right_of_ego"]]
    pick = [("right", x) for x in rng.sample(lab, min(a.n, len(lab)))]
    pick += [("left", x) for x in rng.sample(left, min(a.n_left, len(left)))]
    os.makedirs(os.path.join(a.out, "cards"), exist_ok=True)
    rows = []
    for k, (side_tag, (c, tid)) in enumerate(pick, 1):
        ct, tr = cts[c], cts[c].tracks[tid]
        cv2.imwrite(os.path.join(a.out, "cards", f"{k:03d}_{side_tag}_{ct.g.clip}_t{tid}.jpg"), track_card(ct, tid, k),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        rows.append({"id": k, "side": side_tag, "labelled": int(side_tag == "right"), "clip": ct.g.clip, "track": tid,
                     "class": tr["name"], "dur_s": tr["dur_s"], "speed_mps": tr["speed_mps"],
                     "angle_to_ego_deg": tr["angle_to_ego_deg"], "right_frac": tr["right_frac"], "is_oncoming": "", "note": ""})
    if not rows:
        raise SystemExit("no oncoming track")
    with open(os.path.join(a.out, "tracks.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"oncoming_tracks": len(onc), "labelled_tracks": len(lab), "left_tracks": len(left),
                   "detections": len(side), "right_of_ego_fraction_auto": right_frac, "audit_tracks": len(rows)}, fh, indent=1)
    print(f"{len(rows)} track cards ({sum(r['labelled'] for r in rows)} labelled, right; "
          f"{sum(1 - r['labelled'] for r in rows)} ignored, left) -> {a.out}/cards; fill is_oncoming (1/0) in tracks.csv")


def side_and_precision(rows: list[dict], n_right: int, n_left: int) -> dict:
    """Label precision on the right (labelled) cards, and the share of truly oncoming vehicles that drive
    on the right, with each side's card precision scaled up to its population of tracks."""
    r = [x for x in rows if x["side"] == "right"]
    l = [x for x in rows if x["side"] == "left"]
    p_r = sum(x["is_oncoming"].strip() == "1" for x in r) / len(r) if r else None
    p_l = sum(x["is_oncoming"].strip() == "1" for x in l) / len(l) if l else 0.0
    true_r = (p_r or 0.0) * n_right
    true_l = p_l * n_left
    side = true_r / (true_r + true_l) if true_r + true_l > 0 else None
    return {"precision": p_r, "n_right_cards": len(r), "n_left_cards": len(l), "left_card_precision": p_l,
            "true_oncoming_right_share": side}


def cmd_score(a) -> None:
    lg = load_label_gates()
    with open(a.csv, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if any(r["is_oncoming"].strip() not in ("0", "1") for r in rows):
        raise SystemExit("fill is_oncoming with 0 or 1 on every row")
    with open(os.path.join(os.path.dirname(a.csv), "summary.json"), encoding="utf-8") as fh:
        sm = json.load(fh)
    r = side_and_precision(rows, sm["labelled_tracks"], sm["left_tracks"])
    need = lg["min_oncoming_audit_tracks"]
    enough = r["n_right_cards"] >= need
    ok = (enough and r["precision"] is not None and r["precision"] >= lg["min_oncoming_precision"]
          and r["true_oncoming_right_share"] is not None and r["true_oncoming_right_share"] >= lg["min_oncoming_right_side_fraction"])
    verdict = "PASS" if ok else ("INSUFFICIENT TRACKS" if not enough else "FAIL")
    print(f"label precision {r['precision']} on {r['n_right_cards']} labelled tracks (>= {lg['min_oncoming_precision']} on "
          f">= {need}); truly oncoming on the right {r['true_oncoming_right_share']} (>= {lg['min_oncoming_right_side_fraction']}; "
          f"left cards {r['n_left_cards']}, of which oncoming {r['left_card_precision']}); auto detection side "
          f"{sm['right_of_ego_fraction_auto']}: {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("audit")
    x.add_argument("--geometry", nargs="+", required=True)
    x.add_argument("--n", type=int, default=30, help="labelled (right-side) tracks to card")
    x.add_argument("--n-left", type=int, default=15, help="ignored (left-side) oncoming tracks to card")
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--out", default="runs/labels_p1/oncoming")
    s = sub.add_parser("score")
    s.add_argument("--csv", required=True)
    a = ap.parse_args()
    {"audit": cmd_audit, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
