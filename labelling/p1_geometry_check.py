"""P1 kill switch, Test 1: geometry (camera remap, DPVO pose, metric scale, ground plane, horizon).

Runs on the GPU VM (.venv-geo). Pure metrics live in p1_metrics.py and are unit-tested locally.

Do-not-regress notes (see docs/DECISIONS.md):
  * UniDepthV2.infer() mutates its camera in place -> pass a fresh Pinhole(K=K_t.clone()) per frame.
  * UniDepthV2.infer() normalises by 255 itself -> pass uint8 tensors.
  * No bfloat16 autocast on UniDepthV2 (shifted Bengaluru's horizon by +33 px).
  * 15 GiB host RAM, no swap -> prune frames right after DPVO, UniDepth at 1 Hz.
  * DPVO.terminate() returns T_wc.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
import random
import subprocess
import zipfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch

from camera_norm import (
    build_pinhole_remap,
    build_virtual_K,
    estimate_geocalib_remap,
    save_camera_contract,
)
from lens_model import build_lens_remap
from lens_scale import clip_foe_row
from p1_metrics import (  # noqa: F401  (re-exported for tests / downstream code)
    GpsTrack,
    bottom_band_static_profile,
    circular_mean_deg,
    MAX_PLAUSIBLE_SPEED_MPS,
    detect_step_anomalies,
    drop_gps_glitches,
    dpvo_crop_rows,
    ecef_course_fn,
    estimate_gps_time_offset,
    evaluate_geometry_gates,
    geometry_gates_for,
    evaluate_vo_against_gps,
    fit_ground_plane_ransac,
    foe_points,
    forward_motion_fraction,
    gps_fix_arrivals,
    gps_track_from_positions,
    interpolate_keyframe_poses,
    load_tum_trajectory,
    gps_track_from_speed,
    ground_height_from_points,
    height_along_normal,
    height_stability,
    plane_horizon_row,
    road_roi_mask,
    triangulate_correspondences,
)

# UniDepth metric scale is trusted only if its implied camera height is physically plausible.
UNIDEPTH_PLAUSIBLE_HEIGHT_M = (0.8, 2.5)


def set_deterministic_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        try:
            dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                            stderr=subprocess.DEVNULL).decode().strip()
            sha += "-dirty" if dirty else ""
        except Exception:
            # VM: hook-deployed checkout (git log works, git status does not) -> tree == commit
            sha += "-deployed"
    except Exception:
        # VM worktrees are deployed by a post-receive hook and have no .git; the hook writes REVISION.
        try:
            with open("REVISION", encoding="utf-8") as f:
                sha = f.read().strip().split()[0] + "-deployed"
        except Exception:
            sha = "nogit"
    return f"{ts}_{sha}"


# --------------------------------------------------------------------------- #
# Video I/O
# --------------------------------------------------------------------------- #
def sample_calibration_frames(video_path: str, n_frames: int = 20, max_seconds: float | None = None):
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(min(total_frames, (max_seconds * src_fps))) if max_seconds else total_frames
    targets = set(np.linspace(0, max(0, max_frames - 1), min(n_frames, max_frames), dtype=int).tolist())
    frames = []
    idx = 0
    while idx < max_frames and len(frames) < len(targets):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in targets:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def sample_frames_at_fps(video_path: str, target_fps: float, max_seconds: float | None = None, remap=None):
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(min(total_frames, (max_seconds * src_fps))) if max_seconds else total_frames
    step = max(1, round(src_fps / target_fps))
    frames, timestamps_sec, frame_indices = [], [], []
    idx = 0
    while idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            if remap is not None:
                frame = cv2.remap(frame, remap[0], remap[1], interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamps_sec.append(pos_ms / 1000.0 if pos_ms > 0 else idx / src_fps)
            frame_indices.append(idx)
        idx += 1
    cap.release()
    ts = np.array(timestamps_sec, dtype=np.float64)
    if len(ts) > 1 and not np.all(np.diff(ts) > 0):
        print("WARNING: decoded timestamps not strictly increasing; falling back to frame_index / fps.")
        ts = np.array(frame_indices, dtype=np.float64) / src_fps
    return frames, ts, np.array(frame_indices, dtype=np.int64)


# --------------------------------------------------------------------------- #
# DPVO
# --------------------------------------------------------------------------- #
def resolve_dpvo_weights(weights_path: str) -> str:
    for path in [weights_path, "external/DPVO/dpvo.pth", "external/DPVO/models/dpvo.pth"]:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"DPVO weights not found at {weights_path}.")


def run_dpvo(frames_bgr, K_virtual: np.ndarray, weights_path: str, row_top: int, row_bottom: int):
    """DPVO on rows [row_top, row_bottom). Cropping the bottom keeps K; cropping the top shifts cy."""
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    from scipy.spatial.transform import Rotation

    resolved_weights = resolve_dpvo_weights(weights_path)
    cfg.merge_from_list(["BUFFER_SIZE", 2048, "PATCHES_PER_FRAME", 80])
    w = frames_bgr[0].shape[1]
    slam = DPVO(cfg, resolved_weights, ht=row_bottom - row_top, wd=w, viz=False)
    intrinsics = torch.tensor(
        [K_virtual[0, 0], K_virtual[1, 1], K_virtual[0, 2], K_virtual[1, 2] - row_top], dtype=torch.float32, device="cuda"
    )
    with torch.no_grad():
        for t, bgr in enumerate(frames_bgr):
            rgb = cv2.cvtColor(np.ascontiguousarray(bgr[row_top:row_bottom]), cv2.COLOR_BGR2RGB)
            slam(t, torch.from_numpy(rgb).permute(2, 0, 1).cuda(), intrinsics)
        poses, tstamps = slam.terminate()
    del slam, intrinsics
    torch.cuda.empty_cache()

    mats = []
    for p in poses:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = p[:3]
        T[:3, :3] = Rotation.from_quat(p[3:7]).as_matrix()
        mats.append(T)
    mats = np.stack(mats, axis=0)
    mats = np.einsum("ij,njk->nik", np.linalg.inv(mats[0]), mats)
    return mats, tstamps


# --------------------------------------------------------------------------- #
# External SLAM (MASt3R-SLAM) hand-off
# --------------------------------------------------------------------------- #
# MASt3R-SLAM's image-folder loader stamps frame k as k / 30.0 regardless of the real rate
# (mast3r_slam/dataloader.py RGBFiles), so keyframe frame index = round(t * 30).
MAST3R_FOLDER_TS_FPS = 30.0


def export_frames_for_slam(out_dir, frames, K_virtual, row_top, row_bottom, ts_rel, frame_idx, args) -> None:
    """Virtual-camera frames (same rows DPVO sees) as PNGs + MASt3R-SLAM intrinsics yaml + timing."""
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    for k, f in enumerate(frames):
        cv2.imwrite(os.path.join(img_dir, f"{k:06d}.png"), f[row_top:row_bottom])
    h = row_bottom - row_top
    with open(os.path.join(out_dir, "intrinsics.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"width: {frames[0].shape[1]}\nheight: {h}\n")
        fh.write(f"calibration: [{K_virtual[0, 0]:.4f}, {K_virtual[1, 1]:.4f}, {K_virtual[0, 2]:.4f}, {K_virtual[1, 2] - row_top:.4f}]\n")
    with open(os.path.join(out_dir, "frames.json"), "w", encoding="utf-8") as fh:
        json.dump({"n_frames": len(frames), "fps": args.fps, "rows": [row_top, row_bottom], "video": args.video,
                   "override_focal": args.override_focal, "ts_rel": [round(float(t), 4) for t in ts_rel],
                   "frame_idx": [int(i) for i in frame_idx]}, fh)
    print(f"Exported {len(frames)} frames ({frames[0].shape[1]}x{h}) to {img_dir}")


def load_external_poses(path: str, n_frames: int, fps: float) -> tuple[np.ndarray, dict]:
    """Keyframe TUM trajectory -> per-frame camera-to-world poses (convention checked from the data)."""
    t_kf, T_kf = load_tum_trajectory(path)
    kf_idx = t_kf * MAST3R_FOLDER_TS_FPS
    if kf_idx.max() > n_frames - 1 + 0.5:
        raise ValueError(f"{path}: keyframe index {kf_idx.max():.1f} beyond {n_frames} frames (subsample != 1?)")
    k = max(1, round(fps))
    as_written = interpolate_keyframe_poses(kf_idx, T_kf, n_frames)
    inverted = np.linalg.inv(as_written)
    fwd_a, fwd_b = forward_motion_fraction(as_written, k), forward_motion_fraction(inverted, k)
    use_inv = (fwd_b or 0.0) > (fwd_a or 0.0)
    poses = inverted if use_inv else as_written
    fwd = fwd_b if use_inv else fwd_a
    if fwd is None or fwd < 0.6:
        print(f"WARNING: neither pose interpretation moves mostly forward (T_wc {fwd_a}, inverse {fwd_b}).")
    poses = np.einsum("ij,njk->nik", np.linalg.inv(poses[0]), poses)
    covered = (np.arange(n_frames) >= kf_idx.min()) & (np.arange(n_frames) <= kf_idx.max())
    if covered.mean() < 0.9:
        print(f"WARNING: pose file covers only frames {kf_idx.min():.0f}..{kf_idx.max():.0f} of {n_frames} "
              f"({covered.mean():.0%}); SLAM lost tracking - poses after the last keyframe are frozen.")
    meta = {
        "pose_source": "mast3r_slam",
        "pose_file": path,
        "pose_keyframes": int(len(t_kf)),
        "pose_keyframe_gap_frames_median": _rnd(np.median(np.diff(kf_idx)), 2) if len(kf_idx) > 1 else None,
        "pose_frame_coverage": _rnd(covered.mean()),
        "pose_convention": "inverse_of_file (file is T_cw)" if use_inv else "as_file (T_wc)",
        "pose_forward_fraction": _rnd(fwd),
        "pose_forward_fraction_alt": _rnd(fwd_a if use_inv else fwd_b),
    }
    return poses, meta


# --------------------------------------------------------------------------- #
# Road features
# --------------------------------------------------------------------------- #
def remap_valid_mask(map_x: np.ndarray, map_y: np.ndarray, src_w: int, src_h: int) -> np.ndarray:
    """Virtual pixels whose source sample lies inside the source image (else black border)."""
    return (map_x >= 0) & (map_x <= src_w - 1) & (map_y >= 0) & (map_y <= src_h - 1)


def build_road_trapezoid_mask(height: int, width: int) -> np.ndarray:
    """Fixed lower-centre road trapezoid (0.62H..0.88H) avoiding sky and vehicle hood."""
    mask = np.zeros((height, width), dtype=np.uint8)
    poly = np.array(
        [
            [int(0.35 * width), int(0.62 * height)],
            [int(0.65 * width), int(0.62 * height)],
            [int(0.85 * width), int(0.88 * height)],
            [int(0.15 * width), int(0.88 * height)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [poly], 255)
    return mask > 0


def track_road_features(frames_seq, mask: np.ndarray, max_corners: int = 400, fb_thresh_px: float = 0.7):
    """Shi-Tomasi corners in ``mask`` on frames_seq[0], tracked frame-to-frame (chained KLT)
    to frames_seq[-1] with a forward-backward consistency check at every step.

    Chaining is required: a ~2 m baseline moves near-field road texture 60+ px with strong
    scale change, which a single LK step cannot follow (verified on the synthetic smoke test).
    The small 11 px window matters: forward motion magnifies road texture each step, and a
    translation-only LK window under-tracks it. On the rendered smoke drive the triangulated
    camera height was biased -15% (31 px), -3.7% (21 px) and -0.3% (11 px).
    """
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_seq]
    H, W = grays[0].shape
    pts0 = cv2.goodFeaturesToTrack(grays[0], maxCorners=max_corners, qualityLevel=0.005, minDistance=6,
                                   mask=mask.astype(np.uint8) * 255)
    if pts0 is None or len(pts0) < 10:
        return None, None
    lk = dict(winSize=(11, 11), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    cur = pts0.astype(np.float32)
    alive = np.ones(len(pts0), dtype=bool)
    for k in range(1, len(grays)):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(grays[k - 1], grays[k], cur, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(grays[k], grays[k - 1], nxt, None, **lk)
        fb = np.linalg.norm((cur - back).reshape(-1, 2), axis=1)
        q = nxt.reshape(-1, 2)
        alive &= (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_thresh_px)
        alive &= (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        cur = nxt
    pa = pts0.reshape(-1, 2)[alive]
    pb = cur.reshape(-1, 2)[alive]
    moving = np.linalg.norm(pb - pa, axis=1) > 1.5
    if moving.sum() < 8:
        return None, None
    return pa[moving], pb[moving]


# --------------------------------------------------------------------------- #
# GPS parsing
# --------------------------------------------------------------------------- #
def load_bengaluru_gps(csv_path: str, video_path: str, max_sec: float) -> tuple[GpsTrack, dict]:
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[(df["Latitude"].abs() > 1.0) & (df["Longitude"].abs() > 1.0)].copy()
    df = df.sort_values("Timestamp").reset_index(drop=True)
    t0_ms = float(df["Timestamp"].iloc[0])
    info = {"gps_time_origin": "first_valid_csv_row"}
    stem = os.path.splitext(os.path.basename(video_path))[0]
    if stem.isdigit() and len(stem) == 13 and t0_ms > 1e12:
        info["csv_first_row_minus_video_name_epoch_s"] = round((t0_ms - float(stem)) / 1000.0, 3)
    df = df[df["Timestamp"] <= t0_ms + (max_sec + 5.0) * 1000.0].reset_index(drop=True)
    t_rel = (df["Timestamp"].values - t0_ms) / 1000.0
    speed = df["speed"].values.astype(np.float64)

    sec_bins = ((df["Timestamp"] - t0_ms) // 1000).astype(int)
    df_1hz = df[t_rel <= max_sec].groupby(sec_bins[t_rel <= max_sec])[["Latitude", "Longitude"]].median()
    coords = list(zip(df_1hz["Latitude"], df_1hz["Longitude"]))
    hav_m = 0.0
    for (lat1, lon1), (lat2, lon2) in zip(coords[:-1], coords[1:]):
        dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
        hav_m += 6371000.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    info["gps_haversine_1hz_m"] = round(hav_m, 2)
    info["gps_rate_hz"] = round(1.0 / float(np.median(np.diff(t_rel))), 2) if len(t_rel) > 2 else None

    course_fn = None
    if "heading" in df.columns:
        hd = df["heading"].values.astype(np.float64)

        def course_fn(a: float, b: float):
            sel = (t_rel >= a) & (t_rel <= b) & (speed >= 2.0)
            return circular_mean_deg(hd[sel]) if sel.sum() >= 2 else None

    # Independent course from lat/lon displacement (the phone's bearing field may be smoothed)
    lat0 = math.radians(float(df["Latitude"].iloc[0]))
    north = np.radians(df["Latitude"].values - df["Latitude"].iloc[0]) * 6371000.0
    east = np.radians(df["Longitude"].values - df["Longitude"].iloc[0]) * 6371000.0 * math.cos(lat0)

    def pos_course_fn(a: float, b: float):
        if a < t_rel[0] or b > t_rel[-1]:
            return None
        de = np.interp(b, t_rel, east) - np.interp(a, t_rel, east)
        dn = np.interp(b, t_rel, north) - np.interp(a, t_rel, north)
        return math.degrees(math.atan2(de, dn)) if math.hypot(de, dn) >= 2.0 else None

    info["track_position_course"] = gps_track_from_speed(t_rel, speed, course_fn=pos_course_fn, source="bengaluru_csv_latlon_course")
    return gps_track_from_speed(t_rel, speed, course_fn=course_fn, source="bengaluru_csv_speed_dt"), info


def load_meteor_gps(fxml_zip: str, frame_idx: np.ndarray, ts_sec: np.ndarray) -> tuple[GpsTrack | None, dict]:
    xml_indices, coords = [], []
    with zipfile.ZipFile(fxml_zip, "r") as zf:
        xml_map = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".xml")}
        for idx in range(int(frame_idx[0]), int(frame_idx[-1]) + 1):  # every frame: fixes arrive every 27-30 frames
            key = f"frame_{idx:06d}.xml"
            if key not in xml_map:
                continue
            root = ET.fromstring(zf.read(xml_map[key]))
            xs = [float(e.text) for e in root.findall(".//x-axis") if e.text]
            ys = [float(e.text) for e in root.findall(".//y-axis") if e.text]
            zs = [float(e.text) for e in root.findall(".//z-axis") if e.text]
            if xs and ys and zs:
                pt = np.array([np.median(xs), np.median(ys), np.median(zs)], dtype=np.float64)
                if np.linalg.norm(pt) > 1e6:  # rejects 0,0,0 cold-boot fixes
                    xml_indices.append(idx)
                    coords.append(pt)
    info = {"gps_xml_samples": len(coords)}
    if len(coords) < 3:
        return None, info
    fr, arr, cadence = gps_fix_arrivals(np.array(xml_indices), np.stack(coords, axis=0))
    xml_indices = fr.tolist()
    info["gps_fix_cadence_frames"] = cadence
    info["gps_fixes"] = int(len(arr))
    t_rel = np.interp(np.array(xml_indices, dtype=np.float64), frame_idx.astype(np.float64), ts_sec - ts_sec[0])
    keep = drop_gps_glitches(t_rel, arr)
    info["gps_glitch_fixes_dropped"] = int(len(arr) - len(keep))
    if len(keep) < len(arr):
        print(f"GPS: dropped {len(arr) - len(keep)} of {len(arr)} XML fixes implying > {MAX_PLAUSIBLE_SPEED_MPS:.0f} m/s.")
    arr, t_rel = arr[keep], t_rel[keep]
    if len(arr) < 3:
        return None, info
    steps = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    info["gps_repeated_fix_fraction"] = round(float(np.mean(steps < 0.05)), 3)
    track = gps_track_from_positions(t_rel, arr, course_fn=ecef_course_fn(t_rel, arr), source="meteor_xml_ecef_1hz")
    return track, info


# --------------------------------------------------------------------------- #
# Visual QA
# --------------------------------------------------------------------------- #
def save_horizon_montage(frames, tiles_info: list[dict], med_hor: float | None, h_crop: int, out_path: str,
                         roi_mask: np.ndarray | None = None) -> None:
    """20 tiles. Yellow = clip-median plane horizon, green = this frame's plane horizon,
    magenta dot = VO focus of expansion, red = DPVO bottom crop, cyan = road sampling region."""
    contours = []
    if roi_mask is not None:
        contours, _ = cv2.findContours(roi_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not tiles_info:
        return
    chosen = [tiles_info[k] for k in np.linspace(0, len(tiles_info) - 1, min(20, len(tiles_info)), dtype=int)]
    tiles = []
    for info in chosen:
        tile = frames[info["idx"]].copy()
        W = tile.shape[1]
        if med_hor is not None:
            y = int(round(med_hor))
            cv2.line(tile, (0, y), (W, y), (0, 255, 255), 2)
        if info.get("hor_left") is not None:
            cv2.line(tile, (0, int(round(info["hor_left"]))), (W, int(round(info["hor_right"]))), (0, 255, 0), 1)
        if info.get("foe_u") is not None and np.isfinite(info["foe_u"]):
            cv2.circle(tile, (int(round(info["foe_u"])), int(round(info["foe_v"]))), 6, (255, 0, 255), 2)
        cv2.line(tile, (0, h_crop), (W, h_crop), (0, 0, 255), 1)
        if contours:
            cv2.drawContours(tile, contours, -1, (255, 255, 0), 2)
        label = f"t={info['t']:.0f}s"
        if med_hor is not None:
            label += f" med={med_hor:.0f}px"
        cv2.putText(tile, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(cv2.resize(tile, (320, 181)))
    while len(tiles) < 20:
        tiles.append(np.zeros((181, 320, 3), dtype=np.uint8))
    rows = [np.hstack(tiles[r * 5 : (r + 1) * 5]) for r in range(4)]
    cv2.imwrite(out_path, np.vstack(rows))


def _rnd(x, nd=3):
    return None if x is None else round(float(x), nd)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    import yaml
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description="P1 kill switch Test 1: geometry, GPS scale, ground plane, horizon.")
    parser.add_argument("--dataset", choices=["bengaluru", "meteor"], required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--meta", default="", help="Bengaluru CSV or METEOR Frame XML zip.")
    parser.add_argument("--max-sec", type=float, default=60.0)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--override-focal", type=float, default=None, help="Fixed source focal (px) for a focal sweep.")
    parser.add_argument("--calib", choices=["yaml", "geocalib", "lens"], default=None,
                        help="yaml: Bengaluru calib.yaml (Bengaluru default). geocalib: per-clip GeoCalib (METEOR default). "
                             "lens: the fixed METEOR lens from --lens-file (meteor_lens_fit.py).")
    parser.add_argument("--lens-file", default="", help="Lens json written by meteor_lens_fit.py scale (with --calib lens).")
    parser.add_argument("--virtual-pitch", default="0",
                        help="--calib lens only: degrees to aim the virtual camera down, or 'auto' to put the "
                             "image-only focus of expansion at --horizon-target-frac of the height.")
    parser.add_argument("--horizon-target-frac", type=float, default=0.55)
    parser.add_argument("--overlay-bottom-frac", type=float, default=0.045,
                        help="--calib lens only: source rows in this bottom band (burned-in bar) are invalid.")
    parser.add_argument("--save-geometry", action="store_true",
                        help="Also write <prefix>_geometry.npz (poses, GPS distance, ground normal, height, remap) "
                             "for the label generator (labelling/ego_labels.py).")
    parser.add_argument("--export-frames", default="", help="Write the virtual-camera PNGs + intrinsics for an external SLAM, then exit.")
    parser.add_argument("--pose-file", default="", help="Use this TUM trajectory (MASt3R-SLAM on --export-frames output) instead of DPVO.")
    parser.add_argument("--crop-bottom-frac", type=float, default=None, help="Bottom band removed before DPVO (default 0.08 meteor, 0 bengaluru).")
    parser.add_argument("--crop-top-frac", type=float, default=0.0, help="Top band (sky) removed before DPVO; cy is shifted accordingly.")
    parser.add_argument("--no-gps-lag-correction", action="store_true", help="Never apply the estimated GPS time offset.")
    parser.add_argument("--height-baseline-m", type=float, default=2.0, help="Target baseline for VO triangulation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="", help="Suffix for output file names.")
    parser.add_argument("--out-dir", default="runs/p1_geometry")
    args = parser.parse_args()

    set_deterministic_seeds(args.seed)
    run_id = get_run_id()
    os.makedirs(args.out_dir, exist_ok=True)
    with open("configs/gates.yaml", "r", encoding="utf-8") as f:
        gates = yaml.safe_load(f)
    geo_g = geometry_gates_for(gates["p1_kill_switches"]["geometry"], args.dataset)
    qg = gates["quality_gates"]
    tag = args.tag or (f"_f{int(args.override_focal)}" if args.override_focal else "")
    prefix = os.path.join(args.out_dir, f"{args.dataset}{tag}")

    vc = gates["virtual_camera"]
    K_virtual = build_virtual_K(vc["width"], vc["height"], vc["hfov_deg"])
    assert abs(K_virtual[0, 0] - vc["focal_px"]) < 0.05, "gates.yaml focal_px inconsistent with hfov_deg"

    # 1. Camera normalisation --------------------------------------------------
    if args.calib is None:
        args.calib = "yaml" if args.dataset == "bengaluru" else "geocalib"
    if args.calib == "yaml" and args.dataset != "bengaluru":
        parser.error("--calib yaml is Bengaluru's calib.yaml; use geocalib or lens for METEOR")
    if args.calib == "lens":
        if not args.lens_file:
            parser.error("--calib lens needs --lens-file")
        if args.override_focal:
            parser.error("--override-focal is not defined for --calib lens (the focal comes with the lens shape)")
        with open(args.lens_file, encoding="utf-8") as fh:
            lens = json.load(fh)
        cap = cv2.VideoCapture(args.video)
        src_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        out_wh = (vc["width"], vc["height"])
        src_max_row = src_size[1] * (1.0 - args.overlay_bottom_frac) if args.overlay_bottom_frac > 0 else None
        pitch_meta = {}
        if args.virtual_pitch == "auto":
            # Mounts differ (some METEOR clips have the horizon ~10 deg below centre, leaving ~60 road
            # rows above the bottom crop). Measure the FOE from straight driving (images only) and re-aim.
            mx0, my0 = build_lens_remap(K_virtual, out_wh, lens, src_size, src_max_row=src_max_row)
            pre = sample_frames_at_fps(args.video, target_fps=5.0, max_seconds=args.max_sec, remap=(mx0, my0))[0]
            pre = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in pre]
            lk_mask = np.zeros(pre[0].shape, dtype=bool)
            lk_mask[: int(pre[0].shape[0] * 0.90)] = True
            foe_row, n_foe = clip_foe_row(pre, K_virtual, lk_mask, stride=5)
            del pre, mx0, my0
            gc.collect()
            if foe_row is None or n_foe < 5:
                pitch = 0.0
                print(f"WARNING: virtual pitch auto: only {n_foe} straight moving runs; keeping pitch 0")
            else:
                target = args.horizon_target_frac * (vc["height"] - 1)
                pitch = float(np.clip(math.degrees(math.atan((foe_row - target) / K_virtual[1, 1])), -15.0, 15.0))
            pitch_meta = {"virtual_pitch_mode": "auto", "foe_row_pre": None if foe_row is None else round(foe_row, 1),
                          "foe_runs": n_foe, "horizon_target_frac": args.horizon_target_frac}
            print(f"virtual pitch: FOE row {foe_row if foe_row is None else round(foe_row, 1)} over {n_foe} runs -> "
                  f"aim down {pitch:+.2f} deg")
        else:
            pitch = float(args.virtual_pitch)
        map_x, map_y = build_lens_remap(K_virtual, out_wh, lens, src_size, pitch_deg=pitch, src_max_row=src_max_row)
        cam_meta = {"source": "fixed_lens_kannala_brandt", "lens_file": args.lens_file,
                    "lens": {k: lens[k] for k in ("f", "k1", "k2", "cx", "cy")}, "K_virtual": K_virtual.tolist(),
                    "virtual_pitch_deg": round(pitch, 3), "overlay_src_max_row": src_max_row, **pitch_meta}
        f_src = float(lens["f"])
    elif args.dataset == "bengaluru" and args.calib == "yaml":
        K_src = np.array([[1250.6, 0.0, 978.4], [0.0, 1254.8, 562.1], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([0.0936, -0.5403, 7.2525e-04, 0.0084, 0.7632], dtype=np.float64)
        # The recorded stream is EIS-zoomed: scale fx, fy together (keep cx, cy and distortion) to the
        # effective focal from configs/gates.yaml, unless a sweep value is given.
        f_eff = args.override_focal or gates.get("cameras", {}).get("bengaluru", {}).get("effective_focal_px")
        if f_eff:
            K_src[1, 1] *= f_eff / K_src[0, 0]
            K_src[0, 0] = f_eff
        map_x, map_y = build_pinhole_remap(K_src, dist, K_virtual, out_size=(vc["width"], vc["height"]))
        cam_meta = {"source": "pocoX3_calib_yaml" + ("_focal_override" if args.override_focal else "_eis_effective_focal" if f_eff else ""),
                    "K_src": K_src.tolist(), "dist": dist.tolist(), "K_virtual": K_virtual.tolist()}
        f_src = float(K_src[0, 0])
    else:
        calib_subset = sample_calibration_frames(args.video, n_frames=20, max_seconds=args.max_sec)
        map_x, map_y, cam_meta = estimate_geocalib_remap(
            calib_subset, K_virtual, out_size=(vc["width"], vc["height"]), device="cuda", override_focal_px=args.override_focal
        )
        del calib_subset
        gc.collect()
        f_src = float(args.override_focal) if args.override_focal else float(np.mean(cam_meta["joint_focal"]))
    save_camera_contract(f"{prefix}_camera.json", cam_meta)

    frames, ts_sec, frame_idx = sample_frames_at_fps(args.video, target_fps=args.fps, max_seconds=args.max_sec, remap=(map_x, map_y))
    H, W = frames[0].shape[:2]
    cap = cv2.VideoCapture(args.video)
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    valid_mask = remap_valid_mask(map_x, map_y, src_w, src_h)
    black_frac = float((~valid_mask).mean())
    ts_rel = ts_sec - ts_sec[0]
    cv2.imwrite(f"{prefix}_undistorted_sample.jpg", frames[0])

    # 2. Hood / static band diagnostic ----------------------------------------
    crop_bottom = args.crop_bottom_frac if args.crop_bottom_frac is not None else (0.08 if args.dataset == "meteor" else 0.0)
    row_top, h_crop = dpvo_crop_rows(H, args.crop_top_frac, crop_bottom)
    small = [cv2.cvtColor(cv2.resize(f, (W // 4, H // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in frames[::3]]
    vm_small = cv2.resize(valid_mask.astype(np.uint8), (W // 4, H // 4), interpolation=cv2.INTER_NEAREST) > 0
    band_profile, std_img = bottom_band_static_profile(small, vm_small)
    std_vis = cv2.applyColorMap(np.clip(std_img * 4.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    std_vis = cv2.resize(std_vis, (W, H), interpolation=cv2.INTER_NEAREST)
    cv2.line(std_vis, (0, h_crop), (W, h_crop), (0, 255, 0), 2)
    cv2.imwrite(f"{prefix}_temporal_std.jpg", std_vis)
    del small, std_img, std_vis
    print(f"[{run_id}] {len(frames)} frames @ ~{args.fps:.0f} fps | black_border={black_frac:.2%} | "
          f"DPVO rows {row_top}..{h_crop} of {H} | bottom static profile {band_profile}")

    if args.export_frames:
        export_frames_for_slam(args.export_frames, frames, K_virtual, row_top, h_crop, ts_rel, frame_idx, args)
        return

    # 3. Poses: DPVO, or an external SLAM trajectory --------------------------------
    pose_meta = {"pose_source": "dpvo"}
    if args.pose_file:
        poses, pose_meta = load_external_poses(args.pose_file, len(frames), args.fps)
    else:
        poses, _ = run_dpvo(frames, K_virtual, weights_path="external/weights/dpvo.pth", row_top=row_top, row_bottom=h_crop)
        pose_meta["pose_forward_fraction"] = _rnd(forward_motion_fraction(poses, max(1, round(args.fps))))
    gc.collect()
    if len(poses) != len(frames):
        print(f"WARNING: {len(poses)} poses for {len(frames)} frames; truncating to the shorter.")
    n = min(len(poses), len(frames))
    poses, ts_rel = poses[:n], ts_rel[:n]
    step_anom = detect_step_anomalies(poses, args.fps)

    # 4. GPS ---------------------------------------------------------------------
    track, track_pos, gps_meta = None, None, {}
    if args.meta and os.path.exists(args.meta):
        if args.dataset == "bengaluru":
            track, gps_meta = load_bengaluru_gps(args.meta, args.video, args.max_sec)
            track_pos = gps_meta.pop("track_position_course")
        else:
            track, gps_meta = load_meteor_gps(args.meta, frame_idx[:n], ts_sec[:n])
    else:
        print("WARNING: no GPS metadata -> VO scale cannot be validated; most gates will be NA.")
    vo_eval, vo_eval_pos, time_offset, lag_applied = {}, {}, {}, 0.0
    if track is not None:
        time_offset = estimate_gps_time_offset(poses, ts_rel, track)
        if time_offset.get("confident") and not args.no_gps_lag_correction and abs(time_offset["best_lag_s"]) >= 0.1:
            lag_applied = float(time_offset["best_lag_s"])
            track = track.shifted(lag_applied)
            track_pos = track_pos.shifted(lag_applied) if track_pos is not None else None
            print(f"GPS time offset {lag_applied:+.2f} s applied (corr {time_offset['corr_at_zero']} -> {time_offset['corr_at_best']})")
        vo_eval = evaluate_vo_against_gps(
            poses, ts_rel, track,
            window_sec=qg["window_sec"], min_speed_mps=geo_g["min_window_speed_mps"],
            turn_threshold_deg=geo_g["turn_threshold_deg"], seg_track_tol_pct=geo_g["seg_track_tol_pct"],
            step_anomaly=step_anom,
            usable_flank_scale_tol=geo_g["usable_flank_scale_tol"],
            usable_flank_rot_tol_deg=geo_g["usable_flank_rot_tol_deg"],
        )
        if track_pos is not None:
            vo_eval_pos = evaluate_vo_against_gps(
                poses, ts_rel, track_pos, window_sec=qg["window_sec"], min_speed_mps=geo_g["min_window_speed_mps"],
                turn_threshold_deg=geo_g["turn_threshold_deg"],
            )
    win_by_idx = {w["index"]: w for w in vo_eval.get("windows", [])}

    def window_scale_at(t: float) -> float | None:
        w = win_by_idx.get(int(t // qg["window_sec"]))
        return w["scale"] if w else None

    # 5. Pick 1 Hz sample frames and a per-frame triangulation baseline -------
    fps_i = max(1, round(args.fps))
    max_gap = max(2, round(args.fps * 0.6))
    default_gap = max(1, round(args.fps / 7.5))
    sample_indices = list(range(0, n - max_gap - 1, fps_i))
    gaps = {}
    for i in sample_indices:
        spd = track.speed(ts_rel[i], ts_rel[i] + 1.0) if (track is not None and track.covers(ts_rel[i], ts_rel[i] + 1.0)) else None
        gaps[i] = int(np.clip(round(args.height_baseline_m * args.fps / spd), 1, max_gap)) if (spd and spd >= 2.0) else default_gap
    needed = {i + k for i in sample_indices for k in range(gaps[i] + 1)}  # chained KLT needs every frame
    for k in range(len(frames)):
        if k not in needed:
            frames[k] = None
    gc.collect()

    # 6. UniDepthV2 ground plane + VO triangulation ---------------------------
    from unidepth.models import UniDepthV2
    from unidepth.utils.camera import Pinhole

    depth_model = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").cuda().eval()
    depth_model.resolution_level = 5
    K_t = torch.from_numpy(K_virtual).float().cuda().unsqueeze(0)

    # Road region placed below the VO horizon (focus of expansion, scale-free, no UniDepth).
    # Both cameras point upward (horizon ~row 380 of 544), so a fixed 0.62H..0.88H trapezoid
    # reached above the horizon into trees/vehicles and broke the plane fits.
    _, foe_v_pre = foe_points(poses, K_virtual, sample_indices, k=fps_i)
    roi_horizon = float(np.nanmedian(foe_v_pre)) if np.isfinite(foe_v_pre).sum() >= 5 else None
    if roi_horizon is not None and roi_horizon + 60.0 < h_crop:
        road_mask = road_roi_mask(H, W, K_virtual, roi_horizon, bottom_row=h_crop)
        roi_source = "foe_horizon"
    else:
        road_mask = build_road_trapezoid_mask(H, W)
        road_mask[h_crop:] = False
        roi_source = "fixed_trapezoid_fallback"
    feat_mask = road_mask & cv2.erode(valid_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    trap_mask = road_mask & valid_mask
    print(f"road ROI: {roi_source}, horizon row {roi_horizon}, {int(trap_mask.sum())} px")
    rng_sub = np.random.default_rng(args.seed)

    ud = {"t": [], "h": [], "normals": [], "clouds": [], "inlier": [], "zmed": []}
    ud_fail = {"too_few_pts": 0, "bad_normal_or_height": 0, "low_inliers": 0}
    vg = {"t": [], "h": [], "inlier": [], "npts": []}
    vg_fail = {"no_gps_scale": 0, "no_tracks": 0, "plane_fit": 0}
    tri_clouds = []  # (t, GPS-scaled triangulated road points)
    ud_pair_scales = []  # (t, s)
    per_frame = {}

    for i in tqdm(sample_indices, desc=f"UniDepthV2 + triangulation ({args.dataset})"):
        t_i = float(ts_rel[i])
        rgb = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        img_u8 = torch.from_numpy(rgb).permute(2, 0, 1).cuda().unsqueeze(0)
        with torch.no_grad():
            pred = depth_model.infer(img_u8, Pinhole(K=K_t.clone()))
        pts = pred["points"].squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        del pred, img_u8
        depth_map = pts[..., 2]
        rec = {"idx": i, "t": t_i}

        # 6a. UniDepth plane (scale-invariant fit, metric height = |d| / norm_factor)
        trap_pts = pts[trap_mask & np.isfinite(depth_map) & (depth_map > 0.0)]
        if len(trap_pts) < 100:
            ud_fail["too_few_pts"] += 1
        else:
            z_med = float(np.median(trap_pts[:, 2]))
            norm_factor = 10.0 / max(z_med, 1e-6)
            pts_norm = trap_pts * norm_factor
            roi = pts_norm[(pts_norm[:, 2] >= 3.0) & (pts_norm[:, 2] <= 25.0)]
            if len(roi) < 100:
                ud_fail["too_few_pts"] += 1
            else:
                if len(roi) > 4000:
                    roi = roi[rng_sub.choice(len(roi), size=4000, replace=False)]
                normal, d_norm, ratio = fit_ground_plane_ransac(roi, thresh=0.18, min_abs_ny=0.88, height_range=(0.50, 3.50))
                if normal is None:
                    ud_fail["bad_normal_or_height"] += 1
                elif ratio < 0.30:
                    ud_fail["low_inliers"] += 1
                else:
                    inl = roi[np.abs(roi @ normal + d_norm) < 0.18]
                    ud["t"].append(t_i)
                    ud["h"].append(abs(d_norm) / norm_factor)
                    ud["normals"].append(normal)
                    ud["clouds"].append(inl / norm_factor)
                    ud["inlier"].append(ratio)
                    ud["zmed"].append(z_med)
                    rec["normal"] = normal
                    rec["hor_left"] = plane_horizon_row(normal, K_virtual, 0.0)
                    rec["hor_right"] = plane_horizon_row(normal, K_virtual, W - 1.0)

        # 6b. VO triangulation of road features (shared by both scale checks)
        j = i + gaps[i]
        pa, pb = track_road_features(frames[i : j + 1], feat_mask)
        pts_vo = triangulate_correspondences(pa, pb, poses[i], poses[j], K_virtual) if pa is not None else None
        if pts_vo is None:
            vg_fail["no_tracks"] += 1
        else:
            good = np.isfinite(pts_vo).all(axis=1) & (pts_vo[:, 2] > 0)
            u_idx = np.clip(np.round(pa[:, 0]).astype(int), 0, W - 1)
            v_idx = np.clip(np.round(pa[:, 1]).astype(int), 0, H - 1)
            z_ud = depth_map[v_idx, u_idx]
            g2 = good & np.isfinite(z_ud) & (z_ud > 1.0)
            if g2.sum() >= 8:
                ud_pair_scales.append((t_i, float(np.median(z_ud[g2] / pts_vo[g2, 2]))))
            s_w = window_scale_at(t_i)
            if s_w is None:
                vg_fail["no_gps_scale"] += 1
            else:
                tri_clouds.append((t_i, pts_vo[good] * s_w))  # metric; height fitted after the mount normal is known
        per_frame[i] = rec

    del depth_model
    torch.cuda.empty_cache()

    # 7. Camera height: UniDepth (rigid-mount normal) and GPS-scaled VO ---------
    ud_rigid_h, pitch_std_deg, n_mount = [], None, None
    if ud["normals"]:
        normals = np.stack(ud["normals"], axis=0)
        n_mount = np.median(normals, axis=0)
        n_mount /= np.linalg.norm(n_mount)
        pitch_std_deg = round(float(np.std(np.degrees(np.arccos(np.clip(normals @ n_mount, -1.0, 1.0))))), 2)
        ud_rigid_h = [float(np.median(-cloud @ n_mount)) for cloud in ud["clouds"]]
    # GPS-scaled VO height: 1-parameter fit along the UniDepth mount normal (direction only,
    # validated against the VO horizon); free RANSAC plane only if no normal is available.
    vg_method = "offset_along_unidepth_normal" if n_mount is not None else "free_ransac_plane"
    # Only VO poses inside usable 3 s segments (flank quality gate) may triangulate the height.
    usable_iv = [r["t"] for r in vo_eval.get("segments_3s", []) if r.get("usable")]
    n_tri_all = len(tri_clouds)
    if vo_eval.get("segments_3s"):
        tri_clouds = [(t, c) for t, c in tri_clouds if any(a <= t <= b for a, b in usable_iv)]
    vg_fail["outside_usable_segments"] = n_tri_all - len(tri_clouds)
    for t_i, cloud in tri_clouds:
        res = height_along_normal(cloud, n_mount) if n_mount is not None else ground_height_from_points(cloud)
        if res is None:
            vg_fail["plane_fit"] += 1
        else:
            vg["t"].append(t_i)
            vg["h"].append(res["height_m"])
            vg["inlier"].append(res["inlier_ratio"])
            vg["npts"].append(res["n_points"])
    ud_stats = height_stability(ud["t"], ud_rigid_h, window_sec=qg["window_sec"])
    vg_stats = height_stability(vg["t"], vg["h"], window_sec=qg["window_sec"])

    ud_plausible = ud_stats["median_m"] is not None and UNIDEPTH_PLAUSIBLE_HEIGHT_M[0] <= ud_stats["median_m"] <= UNIDEPTH_PLAUSIBLE_HEIGHT_M[1]
    scale_ud = round(float(np.median([s for _, s in ud_pair_scales])), 6) if ud_pair_scales else None
    scale_gps = vo_eval.get("scale_gps_median")
    scale_rel_diff = round(abs(scale_ud - scale_gps) / scale_gps, 4) if (ud_plausible and scale_ud and scale_gps) else None
    # UniDepthV2's metric height is used only if its metric scale agrees with GPS; a plausible-
    # looking but mis-scaled UniDepth (Bengaluru: 28% off GPS) must not be the height source.
    ud_metric_verified = ud_plausible and scale_rel_diff is not None and scale_rel_diff <= geo_g["max_unidepth_gps_scale_diff"]
    if ud_metric_verified:
        h_source, h_stats = "unidepth_v2", ud_stats
    elif vg_stats["n"] >= 10:
        h_source, h_stats = "vo_gps_triangulation", vg_stats
    elif ud_plausible and scale_gps is None:
        h_source, h_stats = "unidepth_v2_unverified_no_gps", ud_stats
    else:
        h_source, h_stats = None, height_stability([], [])

    h_rel_diff = None
    if ud_plausible and vg_stats["median_m"]:
        h_rel_diff = round(abs(ud_stats["median_m"] - vg_stats["median_m"]) / vg_stats["median_m"], 4)
    for w in vo_eval.get("windows", []):
        w0, w1 = w["window_s"]
        ws = [s for (t, s) in ud_pair_scales if w0 <= t < w1]
        w["unidepth_scale_median"] = round(float(np.median(ws)), 6) if ws else None

    # 8. Horizon: plane vs VO focus of expansion -------------------------------
    foe_u, foe_v = foe_points(poses, K_virtual, sample_indices, k=fps_i)
    hor_plane_rows = [plane_horizon_row(per_frame[i]["normal"], K_virtual) for i in sample_indices if "normal" in per_frame[i]]
    med_hor = float(np.median(hor_plane_rows)) if hor_plane_rows else None
    foe_diffs, foe_rows = [], []
    for k, i in enumerate(sample_indices):
        if np.isfinite(foe_v[k]):
            per_frame[i]["foe_u"], per_frame[i]["foe_v"] = float(foe_u[k]), float(foe_v[k])
            foe_rows.append(float(foe_v[k]))
            if "normal" in per_frame[i]:
                foe_diffs.append(float(foe_v[k]) - plane_horizon_row(per_frame[i]["normal"], K_virtual, float(foe_u[k])))
    med_foe = float(np.median(foe_rows)) if foe_rows else None
    hor_diff = round(abs(float(np.median(foe_diffs))), 1) if foe_diffs else None

    save_horizon_montage(frames, [per_frame[i] for i in sample_indices], med_hor, h_crop, f"{prefix}_horizon_20frames.jpg", roi_mask=trap_mask)

    # 9. Report ----------------------------------------------------------------
    report = {
        "run_id": run_id,
        **pose_meta,
        "calib_source": cam_meta.get("source", cam_meta.get("model")),
        "virtual_pitch_deg": cam_meta.get("virtual_pitch_deg"),
        "seed": args.seed,
        "dataset": args.dataset,
        "video": args.video,
        "fps": args.fps,
        "max_sec": args.max_sec,
        "virtual_hfov_deg": vc["hfov_deg"],
        "source_focal_px": round(f_src, 2),
        "override_focal_px": args.override_focal,
        "geocalib_joint_focal_px": cam_meta.get("joint_focal"),
        "geocalib_focal_mean_px": cam_meta.get("focal_mean_px"),
        "geocalib_focal_cv": cam_meta.get("focal_cv"),
        "black_border_fraction": round(black_frac, 4),
        "crop_bottom_frac": crop_bottom,
        "crop_top_frac": args.crop_top_frac,
        "dpvo_rows_used": [row_top, h_crop],
        "road_roi_source": roi_source,
        "road_roi_horizon_row": _rnd(roi_horizon, 1),
        "road_roi_pixels": int(trap_mask.sum()),
        "bottom_band_static_fraction": band_profile,
        "frames_sampled": n,
        "dpvo_step_anomaly_fraction": round(float(step_anom.mean()), 4) if len(step_anom) else None,
        "dpvo_tracked_fraction": vo_eval.get("tracked_fraction"),
        "gps_source": track.source if track is not None else None,
        **gps_meta,
        "gps_time_offset": time_offset,
        "gps_time_offset_applied_s": lag_applied,
        "gps_distance_m": vo_eval.get("total_gps_m"),
        "moving_gps_windows": vo_eval.get("moving_windows"),
        "scale_gps_median": scale_gps,
        "scale_gps_window_cv": vo_eval.get("scale_gps_cv"),
        "gps_window_err_median_pct": vo_eval.get("window_err_median_pct"),
        "gps_window_err_loo_median_pct": vo_eval.get("window_err_loo_median_pct"),
        "seg3s_count": vo_eval.get("seg3s_count"),
        "seg3s_err_median_pct": vo_eval.get("seg3s_err_median_pct"),
        "seg3s_err_p90_pct": vo_eval.get("seg3s_err_p90_pct"),
        "seg3s_err_loo_median_pct": vo_eval.get("seg3s_err_loo_median_pct"),
        "seg3s_err_flank_median_pct": vo_eval.get("seg3s_err_flank_median_pct"),
        "seg3s_err_flank_p90_pct": vo_eval.get("seg3s_err_flank_p90_pct"),
        "usable_fraction": vo_eval.get("usable_fraction"),
        "usable_seg_count": vo_eval.get("usable_seg_count"),
        "usable_flank_err_median_pct": vo_eval.get("usable_flank_err_median_pct"),
        "usable_flank_err_p90_pct": vo_eval.get("usable_flank_err_p90_pct"),
        "usable_heading_err_median_deg": vo_eval.get("usable_heading_err_median_deg"),
        "usable_heading_err_p90_deg": vo_eval.get("usable_heading_err_p90_deg"),
        "rejected_flank_err_median_pct": vo_eval.get("rejected_flank_err_median_pct"),
        "heading_err_median_deg": vo_eval.get("heading_err_median_deg"),
        "heading_err_max_deg": vo_eval.get("heading_err_max_deg"),
        "heading_windows_nonturn": vo_eval.get("heading_windows_nonturn"),
        "yaw_slope": vo_eval.get("yaw_slope"),
        "yaw_slope_gps_position_course": vo_eval_pos.get("yaw_slope"),
        "heading_err_median_deg_position_course": vo_eval_pos.get("heading_err_median_deg"),
        "turn_windows_position_course": [(w["window_s"], w["vo_dyaw_deg"], w["gps_dyaw_deg"]) for w in vo_eval_pos.get("windows", []) if w["is_turn_window"]],
        "yaw_signal_deg": vo_eval.get("yaw_signal_deg"),
        "implied_source_focal_px": _rnd(vo_eval["yaw_slope"] * f_src, 1) if vo_eval.get("yaw_slope") else None,
        "scaled_vo_piecewise_m_circular": vo_eval.get("scaled_vo_piecewise_m_circular"),
        "scale_unidepth_2frame_median": scale_ud,
        "scale_unidepth_vs_gps_rel_diff": scale_rel_diff,
        "unidepth_scale_plausible": bool(ud_plausible),
        "unidepth_trap_depth_median_m": _rnd(np.median(ud["zmed"]), 2) if ud["zmed"] else None,
        "plane_frames_eval": len(sample_indices),
        "plane_success_rate": round(len(ud["h"]) / max(1, len(sample_indices)), 3),
        "plane_fail_reasons": ud_fail,
        "plane_inlier_ratio_mean": _rnd(np.mean(ud["inlier"])) if ud["inlier"] else None,
        "cam_pitch_std_deg": pitch_std_deg,
        "cam_height_source": h_source,
        "cam_height_m": h_stats["median_m"],
        "cam_height_trimmed_std_m": h_stats["trimmed_std_m"],
        "cam_height_half_clip_diff_m": h_stats["half_clip_diff_m"],
        "cam_height_rolling_10s_std_m": h_stats["rolling_10s_std_m"],
        "cam_height_unidepth": ud_stats,
        "cam_height_vo_gps": {**vg_stats, "method": vg_method, "fail_reasons": vg_fail,
                              "inlier_ratio_mean": _rnd(np.mean(vg["inlier"])) if vg["inlier"] else None,
                              "points_median": int(np.median(vg["npts"])) if vg["npts"] else None},
        "height_unidepth_vs_vo_gps_rel_diff": h_rel_diff,
        "horizon_v_px_median": _rnd(med_hor, 1),
        "horizon_foe_v_px_median": _rnd(med_foe, 1),
        "horizon_foe_vs_plane_px": hor_diff,
        "horizon_foe_pairs": len(foe_diffs),
        "gps_windows": vo_eval.get("windows", []),
        "segments_3s": vo_eval.get("segments_3s", []),
    }
    report["gates"] = evaluate_geometry_gates(report, geo_g)

    report_path = f"{prefix}_p1_geometry_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))

    if args.save_geometry:
        nan3 = np.full(3, np.nan)
        np.savez_compressed(
            f"{prefix}_geometry.npz",
            poses=poses, ts_rel=ts_rel, frame_idx=frame_idx[:n], K_virtual=K_virtual,
            n_mount=n_mount if n_mount is not None else nan3,
            cam_height_m=np.float64(h_stats["median_m"] if h_stats["median_m"] is not None else np.nan),
            gps_t=track.t if track is not None else np.zeros(0), gps_cum_m=track.cum_m if track is not None else np.zeros(0),
            usable_s=np.array([r["t"] for r in vo_eval.get("segments_3s", []) if r.get("usable")], dtype=np.float64).reshape(-1, 2),
            map_x=map_x, map_y=map_y, valid_mask=valid_mask, rows=np.array([row_top, h_crop]),
            horizon_row=np.float64(med_hor if med_hor is not None else np.nan),
            camera_json=np.array(f"{prefix}_camera.json"), report_json=np.array(report_path),
            video=np.array(args.video), meta=np.array(args.meta), dataset=np.array(args.dataset),
        )
        print(f"geometry -> {prefix}_geometry.npz")

    print("\n=== P1 Geometry Gates ===")
    for name, chk in report["gates"]["checks"].items():
        print(f"  [{chk['status'].upper():4}] {name}: {chk['value']} {chk['op']} {chk['threshold']}")
    print(f"OVERALL: {report['gates']['overall']}  (required not passed: {report['gates']['required_not_passed']}; "
          f"warnings: {report['gates']['warnings']})")
    print(f"camera height source: {h_source}; UniDepth scale plausible: {ud_plausible}; "
          f"yaw slope {report['yaw_slope']} -> implied source focal {report['implied_source_focal_px']} px")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
