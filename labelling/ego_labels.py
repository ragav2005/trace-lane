"""Ego-lane labels from the car's own future path, and the P1 Test 2 audit (ego part).

For a frame at time t, the car's camera centres over [t, t + horizon] (DPVO poses, scaled by the GPS
distance over that same interval) are dropped to the road along the rigid-mount ground normal by the
clip's median camera height, widened to the vehicle width along the car's lateral axis, and projected
into the virtual camera. Only frames whose [t, t + horizon] lies inside usable 3 s segments, on clips
that pass the Plan C clip checks, get a label.

Label values: 1 ego, 0 not ego, 255 ignore (annotated road users and the ego bonnet from the METEOR
boxes, pixels outside the source image, and the cropped bottom band).

  audit: python labelling/ego_labels.py audit --geometry runs/p1_geometry_labels/*_geometry.npz --out runs/labels_p1/ego
  score: python labelling/ego_labels.py score --csv runs/labels_p1/ego/audit.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import zipfile

import cv2
import numpy as np
import yaml

from lens_model import pixels_to_bearings, virtual_pitch_R

HERE = os.path.dirname(__file__)
IGNORE = 255
NOT_OBSTACLE = {"EgoVehicle"}
_OBJ = re.compile(rb"<object>\s*<name>([^<]+)</name>.*?<xmin>([-\d.]+)</xmin>\s*<ymin>([-\d.]+)</ymin>\s*"
                  rb"<xmax>([-\d.]+)</xmax>\s*<ymax>([-\d.]+)</ymax>", re.S)


def load_gates(path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, "..", "configs", "gates.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_label_gates(path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, "..", "configs", "gates.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["p1_kill_switches"]["labels"]


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #
def merge_intervals(iv: np.ndarray) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(map(tuple, np.asarray(iv, dtype=float).reshape(-1, 2))):
        if out and a <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def inside(merged: list[tuple[float, float]], t0: float, t1: float) -> bool:
    return any(a - 1e-6 <= t0 and t1 <= b + 1e-6 for a, b in merged)


def footprint_edges(poses: np.ndarray, ts: np.ndarray, i: int, scale: float, n_up: np.ndarray, height_m: float,
                    width_m: float, horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Left/right footprint edge points (metres, camera-i frame) of the path over [t_i, t_i + horizon_s].
    ``poses`` are camera-to-world; ``n_up`` is the ground normal in the camera frame pointing up (away
    from the road), fixed to the car by the rigid mount."""
    n_up = np.asarray(n_up, dtype=float) / np.linalg.norm(n_up)
    inv_i = np.linalg.inv(poses[i])
    ks = np.where((ts >= ts[i] - 1e-9) & (ts <= ts[i] + horizon_s + 1e-9))[0]
    left, right = [], []
    for k in ks:
        T = inv_i @ poses[k]
        R, C = T[:3, :3], T[:3, 3] * scale
        nk = R @ n_up
        foot = C - height_m * nk
        lat = R[:, 0] - (R[:, 0] @ nk) * nk  # car's right, in the road plane
        lat /= max(np.linalg.norm(lat), 1e-9)
        left.append(foot - 0.5 * width_m * lat)
        right.append(foot + 0.5 * width_m * lat)
    return np.array(left), np.array(right)


def project(K: np.ndarray, pts: np.ndarray) -> np.ndarray:
    z = pts[:, 2]
    return np.stack([K[0, 0] * pts[:, 0] / z + K[0, 2], K[1, 1] * pts[:, 1] / z + K[1, 2]], axis=1)


def strip_mask(shape: tuple[int, int], K: np.ndarray, left: np.ndarray, right: np.ndarray, z_min: float = 1.0) -> np.ndarray:
    """Filled footprint polygon in the image (points closer than z_min are dropped; the strip then
    runs off the bottom of the image, as the real road under the bonnet does)."""
    m = np.zeros(shape, dtype=np.uint8)
    keep = (left[:, 2] >= z_min) & (right[:, 2] >= z_min)
    if keep.sum() < 2:
        return m.astype(bool)
    pl, pr = project(K, left[keep]), project(K, right[keep])
    poly = np.concatenate([pl, pr[::-1]], axis=0)
    poly = np.clip(np.round(poly), -100000, 100000).astype(np.int32)
    cv2.fillPoly(m, [poly], 1)
    return m.astype(bool)


def horizon_rows(n_up: np.ndarray, K: np.ndarray, width: int) -> np.ndarray:
    """Row of the ground plane's vanishing line at every column (points above it are not road)."""
    nx, ny, nz = np.asarray(n_up, dtype=float)
    u = np.arange(width, dtype=float)
    return K[1, 2] - K[1, 1] * (nz + nx * (u - K[0, 2]) / K[0, 0]) / ny


# --------------------------------------------------------------------------- #
# METEOR boxes -> virtual camera
# --------------------------------------------------------------------------- #
def src_to_virtual(pts_src: np.ndarray, lens: dict, pitch_deg: float, K: np.ndarray) -> np.ndarray:
    """Source fisheye pixels -> virtual pinhole pixels (NaN where the ray points behind the camera)."""
    rays = pixels_to_bearings(np.asarray(pts_src, dtype=float), lens["f"], lens["k1"], lens.get("k2", 0.0),
                              (lens["cx"], lens["cy"]))
    rv = rays @ virtual_pitch_R(pitch_deg)  # r_src = R r_virt  ->  r_virt = R^T r_src
    out = np.full((len(rv), 2), np.nan)
    ok = rv[:, 2] > 1e-3
    out[ok] = project(K, rv[ok])
    return out


def box_polygon(box: tuple[float, float, float, float], lens: dict, pitch_deg: float, K: np.ndarray,
                n_edge: int = 16) -> np.ndarray | None:
    x0, y0, x1, y1 = box
    s = np.linspace(0.0, 1.0, n_edge)
    pts = np.concatenate([np.stack([x0 + s * (x1 - x0), np.full_like(s, y0)], 1),
                          np.stack([np.full_like(s, x1), y0 + s * (y1 - y0)], 1),
                          np.stack([x1 - s * (x1 - x0), np.full_like(s, y1)], 1),
                          np.stack([np.full_like(s, x0), y1 - s * (y1 - y0)], 1)])
    v = src_to_virtual(pts, lens, pitch_deg, K)
    v = v[np.isfinite(v).all(axis=1)]
    if len(v) < 3:
        return None
    return cv2.convexHull(np.clip(np.round(v), -100000, 100000).astype(np.int32))


_FRAME = re.compile(r"(?:^|/)frame_(\d+)\.xml$")


class MeteorBoxes:
    """Per-frame METEOR annotation XMLs. Zips differ in layout: 'Annotations/frame_000123.xml' in some,
    '<clip>/Annotations/frame_000123.xml' in others, so frames are indexed by number."""

    def __init__(self, zip_path: str):
        self.zf = zipfile.ZipFile(zip_path)
        self.by_idx = {int(m.group(1)): n for n in self.zf.namelist() if (m := _FRAME.search(n))}

    def xml(self, idx: int) -> bytes | None:
        name = self.by_idx.get(int(idx))
        return self.zf.read(name) if name else None

    def frame(self, idx: int) -> list[tuple[str, tuple[float, float, float, float]]]:
        x = self.xml(idx)
        return [] if x is None else [(m[0].decode(), tuple(float(v) for v in m[1:])) for m in _OBJ.findall(x)]


# --------------------------------------------------------------------------- #
# Per-frame label
# --------------------------------------------------------------------------- #
class ClipGeometry:
    def __init__(self, npz_path: str):
        z = np.load(npz_path, allow_pickle=False)
        self.path = npz_path
        self.poses, self.ts, self.frame_idx = z["poses"], z["ts_rel"], z["frame_idx"]
        self.K, self.n_up, self.h = z["K_virtual"], z["n_mount"], float(z["cam_height_m"])
        self.gps_t, self.gps_cum = z["gps_t"], z["gps_cum_m"]
        self.usable = merge_intervals(z["usable_s"])
        self.map_x, self.map_y, self.valid = z["map_x"], z["map_y"], z["valid_mask"]
        self.rows = z["rows"]
        self.video, self.meta, self.dataset = str(z["video"]), str(z["meta"]), str(z["dataset"])
        self.report_json = str(z["report_json"])
        with open(str(z["camera_json"]), encoding="utf-8") as fh:
            cam = json.load(fh)
        self.lens = cam.get("lens")
        self.pitch = float(cam.get("virtual_pitch_deg") or 0.0)
        self.H, self.W = self.valid.shape
        steps = np.linalg.norm(np.diff(self.poses[:, :3, 3], axis=0), axis=1)
        self.vo_cum = np.concatenate([[0.0], np.cumsum(steps)])
        self.boxes = MeteorBoxes(self.meta) if self.dataset == "meteor" and self.meta.endswith(".zip") else None
        self.clip = os.path.basename(npz_path).replace("_geometry.npz", "").replace(f"{self.dataset}_", "", 1)

    def ok(self) -> bool:
        return bool(np.isfinite(self.n_up).all() and np.isfinite(self.h) and len(self.gps_t) > 1)

    def path_end(self, i: int, path_m: float, max_s: float) -> float | None:
        """Time at which the car has driven ``path_m`` (GPS distance) from pose i; None if that takes longer
        than ``max_s``, runs past the clip, or the span [t_i, end] is not inside one run of usable segments."""
        return self.path_check(i, path_m, max_s)[0]

    def path_check(self, i: int, path_m: float, max_s: float) -> tuple[float | None, str]:
        """(path end time, "") or (None, why): ``path_not_in_clip`` (the clip ends before the car has driven
        ``path_m``), ``too_slow`` (longer than ``max_s``) or ``outside_usable`` (span not in usable segments)."""
        t0 = float(self.ts[i])
        d0 = float(np.interp(t0, self.gps_t, self.gps_cum))
        cum = np.maximum.accumulate(self.gps_cum)
        k = int(np.searchsorted(cum, d0 + path_m))
        if k >= len(cum):
            return None, "path_not_in_clip"
        a, b = k - 1, k  # interpolate the crossing inside GPS step [a, b]
        f = (d0 + path_m - cum[a]) / max(cum[b] - cum[a], 1e-9) if a >= 0 else 0.0
        t1 = float(self.gps_t[a] + f * (self.gps_t[b] - self.gps_t[a])) if a >= 0 else float(self.gps_t[0])
        if t1 <= t0 or t1 > self.ts[-1]:
            return None, "path_not_in_clip"
        if t1 - t0 > max_s:
            return None, "too_slow"
        if not inside(self.usable, t0, t1):
            return None, "outside_usable"
        return t1, ""

    def pitch_rate(self, i: int, half_s: float = 0.2) -> float:
        """Camera pitch rate (deg/s, about the camera's x axis) over [t_i - half_s, t_i + half_s]: a speed
        bump or a dip shows as a short spike."""
        a = int(np.searchsorted(self.ts, self.ts[i] - half_s))
        b = min(int(np.searchsorted(self.ts, self.ts[i] + half_s)), len(self.ts) - 1)
        if b <= a:
            return 0.0
        R = self.poses[a][:3, :3].T @ self.poses[b][:3, :3]
        rv = cv2.Rodrigues(R)[0].ravel()
        return float(np.degrees(rv[0]) / (self.ts[b] - self.ts[a]))

    def labellable(self, path_m: float, max_s: float) -> list[int]:
        return [i for i in range(len(self.ts)) if self.path_end(i, path_m, max_s) is not None]

    def scale(self, i: int, t1: float) -> float | None:
        """GPS distance / VO distance over [t_i, t1]."""
        t0 = self.ts[i]
        k1 = int(np.searchsorted(self.ts, t1 + 1e-9)) - 1
        d_vo = self.vo_cum[k1] - self.vo_cum[i]
        d_gps = float(np.interp(t1, self.gps_t, self.gps_cum) - np.interp(t0, self.gps_t, self.gps_cum))
        return d_gps / d_vo if d_vo > 1e-9 and d_gps > 0.5 else None

    def read_frame(self, i: int) -> np.ndarray | None:
        cap = cv2.VideoCapture(self.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(self.frame_idx[i]))
        ok, f = cap.read()
        cap.release()
        return cv2.remap(f, self.map_x, self.map_y, cv2.INTER_LINEAR) if ok else None

    def iter_frames(self, idxs: list[int]):
        """(i, virtual frame) for pose indices ``idxs`` in time order, decoding the video once."""
        want = {int(self.frame_idx[i]): i for i in idxs}
        last = max(want) if want else -1
        cap = cv2.VideoCapture(self.video)
        f_no = 0
        while f_no <= last:
            ok, f = cap.read()
            if not ok:
                break
            if f_no in want:
                yield want[f_no], cv2.remap(f, self.map_x, self.map_y, cv2.INTER_LINEAR)
            f_no += 1
        cap.release()

    def obstacle_mask(self, i: int, frame: np.ndarray | None = None, detector=None) -> tuple[np.ndarray, np.ndarray, list]:
        """Road users (ignore) and the ego bonnet. METEOR: the dataset's boxes, mapped through the lens.
        Other datasets: ``detector(frame)`` boxes, already in virtual-camera pixels."""
        obst = np.zeros((self.H, self.W), np.uint8)
        hood = np.zeros((self.H, self.W), np.uint8)
        polys = []
        if self.boxes is None and detector is not None and frame is not None:
            for name, (x0, y0, x1, y1) in detector(frame):
                poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
                poly = np.clip(np.round(poly), -100000, 100000).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(obst, [poly], 1)
                polys.append((name, poly))
            return obst.astype(bool), hood.astype(bool), polys
        if self.boxes is None or self.lens is None:
            return obst.astype(bool), hood.astype(bool), polys
        for name, box in self.boxes.frame(int(self.frame_idx[i])):
            poly = box_polygon(box, self.lens, self.pitch, self.K)
            if poly is None:
                continue
            if name in NOT_OBSTACLE:
                # METEOR's EgoVehicle box is a loose rectangle round the bonnet in the source image; mapped into
                # the virtual view it covers visible road in front of the car. The bonnet itself is below the
                # bottom crop (rows[1]), so the box is not used: ``hood`` stays empty.
                continue
            cv2.fillPoly(obst, [poly], 1)
            polys.append((name, poly))
        return obst.astype(bool), hood.astype(bool), polys

    def label(self, i: int, width_m: float, path_m: float, max_s: float, frame: np.ndarray | None = None,
              detector=None) -> dict | None:
        """Ego label for pose i: the path over the next ``path_m`` metres driven (reached within ``max_s``)."""
        t1 = self.path_end(i, path_m, max_s)
        s = self.scale(i, t1) if t1 is not None else None
        if s is None:
            return None
        left, right = footprint_edges(self.poses, self.ts, i, s, self.n_up, self.h, width_m, t1 - float(self.ts[i]))
        raw = strip_mask((self.H, self.W), self.K, left, right)
        obst, hood, polys = self.obstacle_mask(i, frame, detector)
        lab = np.zeros((self.H, self.W), np.uint8)
        lab[raw] = 1
        ign = obst | hood | ~self.valid
        ign[int(self.rows[1]):] = True
        lab[ign] = IGNORE
        hor = horizon_rows(self.n_up, self.K, self.W)
        above = raw & (np.arange(self.H)[:, None] < hor[None, :])
        n_raw = int(raw.sum())
        n_u = np.asarray(self.n_up, dtype=float) / np.linalg.norm(self.n_up)
        rise = float(0.5 * (left[-1] + right[-1]) @ n_u + self.h)  # path end above (+) the road plane under the car
        return {"label": lab, "raw": raw, "polys": polys, "hor": hor, "scale": s, "path_rise_m": rise,
                "raw_px": n_raw, "ego_px": int((lab == 1).sum()),
                "raw_on_obstacle_frac": round(float((raw & obst).sum()) / n_raw, 4) if n_raw else None,
                "above_horizon_px": int(above.sum())}


def overlay(frame: np.ndarray, lab: dict, text: str) -> np.ndarray:
    out = frame.copy()
    ego = lab["label"] == 1
    green = np.zeros_like(out)
    green[..., 1] = 255
    out[ego] = (0.55 * out[ego] + 0.45 * green[ego]).astype(np.uint8)
    edge = cv2.morphologyEx(lab["raw"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    out[edge] = (0, 255, 255)  # full footprint outline, including the parts set to ignore
    for name, poly in lab["polys"]:
        cv2.polylines(out, [poly], True, (128, 128, 128) if name in NOT_OBSTACLE else (0, 0, 255), 1)
    pts = np.stack([np.arange(out.shape[1]), lab["hor"]], 1)
    pts = pts[np.isfinite(pts[:, 1])].astype(np.int32)
    cv2.polylines(out, [pts], False, (255, 200, 0), 1)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def brightness(frame: np.ndarray, valid: np.ndarray) -> float:
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[valid].mean())


# --------------------------------------------------------------------------- #
# Audit
# --------------------------------------------------------------------------- #
def draw_audit(geoms: list[ClipGeometry], n: int, seed: int, path_m: float, max_s: float,
               min_gap_s: float = 1.0) -> list[tuple[int, int]]:
    """(clip index, frame index) pairs: clips take turns, frames at least ``min_gap_s`` apart in a clip."""
    rng = random.Random(seed)
    pools = []
    for g in geoms:
        cand = g.labellable(path_m, max_s)
        rng.shuffle(cand)
        pools.append(cand)
    picked: list[list[int]] = [[] for _ in geoms]
    out = []
    while len(out) < n and any(pools):
        for c, pool in enumerate(pools):
            while pool:
                i = pool.pop()
                if all(abs(geoms[c].ts[i] - geoms[c].ts[j]) >= min_gap_s for j in picked[c]):
                    picked[c].append(i)
                    out.append((c, i))
                    break
            if len(out) >= n:
                break
    return out


def cmd_audit(a) -> None:
    lg = load_label_gates()
    width, path_m, max_s, night = lg["ego_width_m"], lg["ego_path_m"], lg["ego_max_path_s"], lg["night_brightness_max"]
    from p1_plan_c import clip_row, load_geometry_gates, load_plan_c_gates
    pc, geo = load_plan_c_gates(), load_geometry_gates("meteor")
    geoms = []
    for p in sorted(set(sum((glob.glob(x) for x in a.geometry), []))):
        g = ClipGeometry(p)
        with open(g.report_json, encoding="utf-8") as fh:
            rep = json.load(fh)
        row = clip_row(g.clip, rep, pc["clip_accept_checks"], 60.0, 60.0, geo_gates=geo if g.dataset == "meteor" else None)
        if g.dataset == "meteor" and not row["accepted"]:
            print(f"{g.clip}: not accepted by Plan C ({','.join(row['failed_checks'])}); no labels")
            continue
        if not g.ok():
            print(f"{g.clip}: no ground normal / height / GPS; no labels")
            continue
        print(f"{g.clip}: {len(g.labellable(path_m, max_s))} labellable frames, height {g.h:.2f} m, pitch {g.pitch:+.2f}")
        geoms.append(g)
    if not geoms:
        raise SystemExit("no clip to label")
    picks = draw_audit(geoms, a.n, a.seed, path_m, max_s)
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    rows, tiles = [], []
    for k, (c, i) in enumerate(picks, 1):
        g = geoms[c]
        frame = g.read_frame(i)
        lab = g.label(i, width, path_m, max_s) if frame is not None else None
        if lab is None:
            continue
        b = brightness(frame, g.valid)
        cond = "night" if b <= night else "day"
        name = f"{k:03d}_{g.clip}_{int(g.frame_idx[i]):06d}"
        img = overlay(frame, lab, f"#{k} {g.clip} f{int(g.frame_idx[i])} {cond}")
        cv2.imwrite(os.path.join(a.out, "frames", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        cv2.imwrite(os.path.join(a.out, "frames", name + "_label.png"), lab["label"])
        tiles.append(img)
        rows.append({"id": k, "clip": g.clip, "frame": int(g.frame_idx[i]), "t_s": round(float(g.ts[i]), 2),
                     "condition": cond, "brightness": round(b, 1), "scale": round(lab["scale"], 5),
                     "raw_px": lab["raw_px"], "ego_px": lab["ego_px"], "raw_on_obstacle_frac": lab["raw_on_obstacle_frac"],
                     "above_horizon_px": lab["above_horizon_px"], "on_road": "", "on_vehicle": "", "note": ""})
    for s in range(0, len(tiles), 20):  # 4 x 5 contact sheets at half size
        sheet = [cv2.resize(t, (t.shape[1] // 2, t.shape[0] // 2), interpolation=cv2.INTER_AREA) for t in tiles[s:s + 20]]
        while len(sheet) % 4:
            sheet.append(np.zeros_like(sheet[0]))
        grid = np.vstack([np.hstack(sheet[r:r + 4]) for r in range(0, len(sheet), 4)])
        cv2.imwrite(os.path.join(a.out, f"sheet_{s // 20 + 1:02d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(a.out, "audit.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_day = sum(r["condition"] == "day" for r in rows)
    above = sum(r["above_horizon_px"] > 0 for r in rows)
    occl = [r["raw_on_obstacle_frac"] for r in rows if r["raw_on_obstacle_frac"] is not None]
    print(f"\n{len(rows)} audit frames ({n_day} day / {len(rows) - n_day} night) from {len(geoms)} clips -> {a.out}")
    print(f"frames with footprint pixels above the ground horizon: {above} (must be 0)")
    print(f"footprint share inside road-user boxes (set to ignore): median {np.median(occl):.3f}, "
          f"frames > 10%: {sum(o > 0.10 for o in occl)}")
    print("Fill on_road / on_vehicle (1/0) in audit.csv from the sheets, then run: ego_labels.py score --csv ...")


# --------------------------------------------------------------------------- #
# Training set (P1 Test 3)
# --------------------------------------------------------------------------- #
# COCO classes treated as road users: person, bicycle, car, motorcycle, bus, truck and large animals.
ROAD_USER_COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 16: "dog",
                  17: "horse", 18: "sheep", 19: "cow", 20: "elephant"}


class YoloRoadUsers:
    """YOLO11 boxes for road users on a virtual-camera frame (Bengaluru has no annotations)."""

    def __init__(self, weights: str, conf: float):
        from ultralytics import YOLO
        self.model, self.conf = YOLO(weights), conf

    def __call__(self, frame: np.ndarray) -> list[tuple[str, tuple[float, float, float, float]]]:
        r = self.model.predict(frame, conf=self.conf, classes=sorted(ROAD_USER_COCO), verbose=False)[0]
        return [(ROAD_USER_COCO[int(c)], tuple(float(v) for v in b))
                for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]


def accept_clip(g: "ClipGeometry", rep: dict) -> tuple[bool, list[str]]:
    """Which clips may give labels, re-evaluated from the report under the current gates.
    METEOR: the Plan C clip checks (Test 1 passed METEOR under Plan C). Other datasets: the overall
    geometry gate of that dataset, the criterion its Test 1 passed under (Bengaluru: every required check;
    height-source disagreement is a warning there, while Plan C's list would make it required)."""
    from p1_metrics import evaluate_geometry_gates
    from p1_plan_c import clip_row, load_geometry_gates, load_plan_c_gates
    if g.dataset == "meteor":
        row = clip_row(g.clip, rep, load_plan_c_gates()["clip_accept_checks"], 60.0, 60.0,
                       geo_gates=load_geometry_gates("meteor"))
        return row["accepted"], row["failed_checks"]
    rules = (load_label_gates().get("recording_rules") or {}).get(g.dataset)
    checks = evaluate_geometry_gates(rep, load_geometry_gates(g.dataset))
    if rules:  # path checks per chunk; height is judged per recording in recording_ok()
        failed = [k for k in rules["chunk_accept_checks"] if (checks["checks"].get(k) or {}).get("status") != "pass"]
        return not failed, failed
    return checks["overall"] == "PASS", list(checks["required_not_passed"])


def recording_ok(dataset: str, heights: list[float], disagreements: list[float]) -> tuple[bool, str]:
    """Per-recording height rule (rigid mount): median height in range, median height-source disagreement."""
    rules = (load_label_gates().get("recording_rules") or {}).get(dataset)
    if not rules:
        return True, ""
    h = float(np.median(heights))
    lo, hi = rules["height_range_m"]
    dis = [d for d in disagreements if d is not None and np.isfinite(d)]
    d = float(np.median(dis)) if dis else float("nan")
    why = []
    if not lo <= h <= hi:
        why.append(f"median height {h:.2f} m outside {lo}-{hi}")
    if not d <= rules["max_height_source_disagreement"]:
        why.append(f"height sources {d:.2f} apart (> {rules['max_height_source_disagreement']})")
    return not why, "; ".join(why)


def recording_of(clip: str) -> str:
    """Chunks of one drive share the rigid mount: '1652937970859_c03' -> '1652937970859'."""
    return re.sub(r"_c\d+$", "", clip)


def recordings(clips: list[str], meteor_gap_min: float | None) -> dict[str, str]:
    """clip -> recording. Bengaluru: the drive of a chunk. METEOR (owner's decision after P3): a session,
    i.e. clips whose starts are at most ``meteor_gap_min`` apart share one rigid mount and one height, named
    after its first clip. ``meteor_gap_min=None`` keeps every METEOR clip its own recording."""
    out = {c: recording_of(c) for c in clips if not c.startswith("REC_")}
    met = [c for c in clips if c.startswith("REC_")]
    if meteor_gap_min is None:
        out.update({c: c for c in met})
    else:
        from p1_meteor_train_clips import sessions
        for sess in sessions(met, meteor_gap_min):
            out.update({c: sess[0] for c in sess})
    return out


def label_set(geometry: list[str]) -> tuple[list["ClipGeometry"], dict, dict]:
    """Clips that may give labels, their recording and each accepted recording's median camera height.
    Chunks of one recording share that median (rigid mount); METEOR recordings are sessions (P3)."""
    geoms, heights, disagree, dis_of = [], {}, {}, {}
    for p in sorted(set(sum((glob.glob(x) for x in geometry), []))):
        g = ClipGeometry(p)
        with open(g.report_json, encoding="utf-8") as fh:
            rep = json.load(fh)
        ok, failed = accept_clip(g, rep)
        if not ok or not g.ok():
            print(f"{g.clip}: not accepted ({','.join(failed) or 'no ground normal / height / GPS'}); no labels")
            continue
        geoms.append(g)
        dis_of[g.clip] = rep.get("height_unidepth_vs_vo_gps_rel_diff")
    gap = (load_gates().get("data_selection") or {}).get("meteor_recording_gap_min")
    rec_of = recordings([g.clip for g in geoms], gap)
    for g in geoms:
        heights.setdefault(rec_of[g.clip], []).append(g.h)
        disagree.setdefault(rec_of[g.clip], []).append(dis_of[g.clip])
    rec_h = {}
    for r, v in heights.items():
        ok, why = recording_ok(next(g.dataset for g in geoms if rec_of[g.clip] == r), v, disagree[r])
        print(f"recording {r}: {len(v)} accepted clips, heights {min(v):.2f}-{max(v):.2f} m -> median "
              f"{float(np.median(v)):.2f} m{'' if ok else '; REJECTED: ' + why}")
        if ok:
            rec_h[r] = float(np.median(v))
    geoms = [g for g in geoms if rec_of[g.clip] in rec_h]
    for g in geoms:
        g.h = rec_h[rec_of[g.clip]]
    return geoms, rec_of, rec_h


def _write_atomic(path: str, write) -> None:
    with open(path + ".part", "w", newline="", encoding="utf-8") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(path + ".part", path)


def clip_done(out: str, clip: str) -> bool:
    """A clip is finished when its stats JSON (written last) parses."""
    try:
        with open(os.path.join(out, "clips", clip + ".json"), encoding="utf-8") as fh:
            json.load(fh)
        return True
    except (OSError, ValueError):
        return False


def build_clip(g: "ClipGeometry", rec: str, out: str, stride: int, detector, lg: dict) -> dict:
    """Label one clip: images, label PNGs, ``clips/<clip>.csv`` rows and ``clips/<clip>.json`` frame counts
    by reason (the JSON is the done marker, so a hard stop redoes the clip)."""
    width, path_m, max_s, night = lg["ego_width_m"], lg["ego_path_m"], lg["ego_max_path_s"], lg["night_brightness_max"]
    cand = list(range(0, len(g.ts), stride))
    stats = {"clip": g.clip, "dataset": g.dataset, "recording": rec, "height_m": round(g.h, 3),
             "frames_at_stride": len(cand), "path_not_in_clip": 0, "too_slow": 0, "outside_usable": 0,
             "no_scale": 0, "unreadable": 0, "uphill_above_horizon": 0, "written": 0, "written_no_ego_px": 0}
    idxs = []
    for i in cand:
        t1, why = g.path_check(i, path_m, max_s)
        if t1 is None:
            stats[why] += 1
        else:
            idxs.append(i)
    rows, seen = [], set()
    for i, frame in g.iter_frames(idxs):
        seen.add(i)
        lab = g.label(i, width, path_m, max_s, frame=frame, detector=detector)
        if lab is None:
            stats["no_scale"] += 1
            continue
        if lab["above_horizon_px"] > 0:
            # The path rises above the camera's local road plane (road starts to climb): the footprint is
            # then legitimately above the flat-ground horizon, but scored as a sky error, so not used.
            stats["uphill_above_horizon"] += 1
            continue
        name = f"{g.dataset}_{g.clip}_{int(g.frame_idx[i]):06d}"
        cv2.imwrite(os.path.join(out, "images", name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(out, "labels", name + ".png"), lab["label"])
        b = brightness(frame, g.valid)
        stats["written"] += 1
        stats["written_no_ego_px"] += lab["ego_px"] == 0
        rows.append({"name": name, "dataset": g.dataset, "clip": g.clip, "recording": rec,
                     "frame": int(g.frame_idx[i]), "t_s": round(float(g.ts[i]), 2),
                     "condition": "night" if b <= night else "day", "brightness": round(b, 1),
                     "height_m": round(g.h, 3), "ego_px": lab["ego_px"], "raw_px": lab["raw_px"],
                     "raw_on_obstacle_frac": lab["raw_on_obstacle_frac"],
                     "path_rise_m": round(lab["path_rise_m"], 3), "pitch_rate_dps": round(g.pitch_rate(i), 2),
                     # ground horizon is a straight image line: its rows at the first and last column
                     "hor_row_left": round(float(lab["hor"][0]), 2), "hor_row_right": round(float(lab["hor"][-1]), 2)})
    stats["unreadable"] = len(idxs) - len(seen)
    _write_atomic(os.path.join(out, "clips", g.clip + ".csv"),
                  lambda fh: (w := csv.DictWriter(fh, fieldnames=MANIFEST_COLS), w.writeheader(), w.writerows(rows)))
    _write_atomic(os.path.join(out, "clips", g.clip + ".json"), lambda fh: json.dump(stats, fh, indent=1))
    return stats


MANIFEST_COLS = ["name", "dataset", "clip", "recording", "frame", "t_s", "condition", "brightness", "height_m",
                 "ego_px", "raw_px", "raw_on_obstacle_frac", "path_rise_m", "pitch_rate_dps",
                 "hor_row_left", "hor_row_right"]


def cmd_build(a) -> None:
    """Write virtual-camera images, ego label PNGs (1 ego / 0 not / 255 ignore) for every accepted clip's
    labellable frames, one every ``--stride`` poses. ``--shard K N`` labels every N-th clip from K, so
    several processes can share the work; finished clips are skipped. When every clip is done, ``merge``
    writes manifest.csv."""
    lg = load_label_gates()
    geoms, rec_of, _ = label_set(a.geometry)
    if not geoms:
        raise SystemExit("no clip to label")
    k, n = getattr(a, "shard", (0, 1))
    mine = [g for j, g in enumerate(geoms) if j % n == k and not clip_done(a.out, g.clip)]
    print(f"shard {k}/{n}: {len(mine)} clips to label ({sum(clip_done(a.out, g.clip) for g in geoms)} of "
          f"{len(geoms)} already done)")
    for d in ("images", "labels", "clips"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    detector = YoloRoadUsers(a.detector, a.det_conf) if any(g.boxes is None for g in mine) else None
    for g in mine:
        st = build_clip(g, rec_of[g.clip], a.out, a.stride, detector, lg)
        print(f"{g.clip}: {st['written']} frames (height {g.h:.2f} m)"
              + (f"; {st['uphill_above_horizon']} skipped, path above the flat-ground horizon (uphill)"
                 if st["uphill_above_horizon"] else ""), flush=True)
    if all(clip_done(a.out, g.clip) for g in geoms):
        merge(a.out, [g.clip for g in geoms], a.seed)
    else:
        print("other clips are still running: run `merge` when every shard has finished")


def merge(out: str, clips: list[str], seed: int = 0) -> list[dict]:
    """manifest.csv from the per-clip files, the uphill bug check and a 20-frame look sheet."""
    rows, stats = [], []
    for c in clips:
        with open(os.path.join(out, "clips", c + ".csv"), encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
        with open(os.path.join(out, "clips", c + ".json"), encoding="utf-8") as fh:
            stats.append(json.load(fh))
    n_up = sum(s["uphill_above_horizon"] for s in stats)
    n_tried = n_up + sum(s["written"] for s in stats)
    if n_tried and n_up > MAX_UPHILL_FRAC * n_tried:
        raise SystemExit(f"{n_up}/{n_tried} frames have the path above the ground horizon: more than hills "
                         f"explain (> {MAX_UPHILL_FRAC:.0%}); look for a pose or plane bug before continuing")
    if not rows:
        raise SystemExit("no labelled frame")
    _write_atomic(os.path.join(out, "manifest.csv"),
                  lambda fh: (w := csv.DictWriter(fh, fieldnames=MANIFEST_COLS), w.writeheader(), w.writerows(rows)))
    # a quick look: 20 random frames, green = ego, grey = ignore
    pick = random.Random(seed).sample(rows, min(20, len(rows)))
    tiles = []
    for r in pick:
        img = cv2.imread(os.path.join(out, "images", r["name"] + ".jpg"))
        lab = cv2.imread(os.path.join(out, "labels", r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
        img[lab == 1] = (0.55 * img[lab == 1] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        img[lab == IGNORE] = (0.5 * img[lab == IGNORE] + 0.5 * 128).astype(np.uint8)
        cv2.putText(img, f"{r['clip']} f{r['frame']}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(os.path.join(out, "sheet.jpg"), np.vstack([np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles), 4)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    n_day = sum(r["condition"] == "day" for r in rows)
    print(f"\n{len(rows)} labelled frames ({n_day} day / {len(rows) - n_day} night) from {len(clips)} clips -> {out} "
          f"(look at {out}/sheet.jpg)")
    return rows


def cmd_merge(a) -> None:
    geoms, _, _ = label_set(a.geometry)
    missing = [g.clip for g in geoms if not clip_done(a.out, g.clip)]
    if missing:
        raise SystemExit(f"{len(missing)} clips not labelled yet, e.g. {missing[:3]}")
    merge(a.out, [g.clip for g in geoms], a.seed)


MAX_UPHILL_FRAC = 0.25  # [est.] above this share, path-above-horizon is treated as a bug, not as hills


def cmd_score(a) -> None:
    lg = load_label_gates()
    with open(a.csv, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    # a frame whose whole footprint fell inside road-user boxes has no ego pixels: nothing to judge
    empty = [r for r in rows if int(r["ego_px"]) == 0]
    rows = [r for r in rows if int(r["ego_px"]) > 0]
    if empty:
        print(f"{len(empty)} frames have no ego pixels (all ignore) and are not scored: ids {[r['id'] for r in empty]}")
    # "-" in both columns: the auditor could not see the label (too small to judge); reported, not scored
    unseen = [r for r in rows if r["on_road"].strip() == "-" and r["on_vehicle"].strip() == "-"]
    if unseen:
        print(f"{len(unseen)} frames marked not judgeable: ids {[r['id'] for r in unseen]}")
        rows = [r for r in rows if r not in unseen]
    done = [r for r in rows if r["on_road"].strip() in ("0", "1") and r["on_vehicle"].strip() in ("0", "1")]
    if len(done) < len(rows):
        raise SystemExit(f"{len(rows) - len(done)} rows not filled (on_road / on_vehicle must be 0 or 1)")
    n = len(done)
    road = sum(r["on_road"].strip() == "1" for r in done)
    veh = sum(r["on_vehicle"].strip() == "1" for r in done)
    above = sum(int(r["above_horizon_px"]) > 0 for r in done)
    # gates are stated per 100 frames
    road_100, veh_100 = 100.0 * road / n, 100.0 * veh / n
    ok = road_100 >= lg["min_ego_on_road_out_of_100"] and veh_100 <= lg["max_ego_on_obstacle_out_of_100"] and above == 0
    for cond in sorted({r["condition"] for r in done}):
        sub = [r for r in done if r["condition"] == cond]
        print(f"  {cond}: on road {sum(r['on_road'].strip() == '1' for r in sub)}/{len(sub)}, "
              f"on vehicle {sum(r['on_vehicle'].strip() == '1' for r in sub)}/{len(sub)}")
    print(f"ego strip on road {road}/{n} (>= {lg['min_ego_on_road_out_of_100']} per 100), on a vehicle {veh}/{n} "
          f"(<= {lg['max_ego_on_obstacle_out_of_100']} per 100), frames above horizon {above} (0): {'PASS' if ok else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("audit")
    x.add_argument("--geometry", nargs="+", required=True, help="*_geometry.npz files (globs allowed)")
    x.add_argument("--n", type=int, default=100)
    x.add_argument("--seed", type=int, default=0)
    x.add_argument("--out", default="runs/labels_p1/ego")
    b = sub.add_parser("build")
    b.add_argument("--geometry", nargs="+", required=True, help="*_geometry.npz files (globs allowed)")
    b.add_argument("--out", required=True)
    b.add_argument("--stride", type=int, default=3, help="label every n-th pose (15 fps poses -> 5 fps)")
    b.add_argument("--detector", default="yolo11m.pt", help="YOLO11 weights for road users where a dataset has no boxes")
    b.add_argument("--det-conf", type=float, default=0.25)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("K", "N"))
    m = sub.add_parser("merge")
    m.add_argument("--geometry", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--csv", required=True)
    a = ap.parse_args()
    {"audit": cmd_audit, "build": cmd_build, "merge": cmd_merge, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
