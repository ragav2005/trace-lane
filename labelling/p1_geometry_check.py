import argparse
import gc
import json
import math
import os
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


def sample_frames_at_fps(
    video_path: str,
    target_fps: float,
    max_seconds: float | None = None,
    remap: tuple[np.ndarray, np.ndarray] | None = None,
):
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = int(min(total_frames, (max_seconds * src_fps))) if max_seconds else total_frames
    step = max(1, round(src_fps / target_fps))

    frames = []
    timestamps_sec = []
    frame_indices = []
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
    return frames, np.array(timestamps_sec, dtype=np.float64), np.array(frame_indices, dtype=np.int64)


def resolve_dpvo_weights(weights_path: str) -> str:
    candidates = [weights_path, "external/DPVO/dpvo.pth", "external/DPVO/models/dpvo.pth"]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"DPVO weights not found at {weights_path}.")


def run_dpvo(frames_bgr: list[np.ndarray], K_virtual: np.ndarray, weights_path: str):
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    from scipy.spatial.transform import Rotation

    resolved_weights = resolve_dpvo_weights(weights_path)
    cfg.merge_from_list(["BUFFER_SIZE", 2048, "PATCHES_PER_FRAME", 80])
    h, w = frames_bgr[0].shape[:2]
    slam = DPVO(cfg, resolved_weights, ht=h, wd=w, viz=False)
    intrinsics = torch.tensor(
        [K_virtual[0, 0], K_virtual[1, 1], K_virtual[0, 2], K_virtual[1, 2]],
        dtype=torch.float32,
        device="cuda",
    )

    with torch.no_grad():
        for t, bgr in enumerate(frames_bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
            slam(t, img_t, intrinsics)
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
    T0_inv = np.linalg.inv(mats[0])
    mats = np.einsum("ij,njk->nik", T0_inv, mats)
    return mats, tstamps


def triangulate_correspondences(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    T_wc_a: np.ndarray,
    T_wc_b: np.ndarray,
    K: np.ndarray,
) -> np.ndarray | None:
    """Triangulate 2D correspondences (N, 2) into camera-a 3D coordinates (N, 3) in VO units."""
    T_ba = np.linalg.inv(T_wc_b) @ T_wc_a
    if np.linalg.norm(T_ba[:3, 3]) < 1e-4:
        return None
    P_a = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P_b = K @ T_ba[:3, :4]
    pts_4d = cv2.triangulatePoints(P_a, P_b, pts_a.T, pts_b.T)
    w = pts_4d[3]
    valid = np.abs(w) > 1e-8
    pts_3d = np.full((len(pts_a), 3), np.nan, dtype=np.float64)
    pts_3d[valid] = (pts_4d[:3, valid] / w[valid]).T
    return pts_3d


def build_road_trapezoid_mask(height: int, width: int) -> np.ndarray:
    """Fixed lower-center road trapezoid (0.60H..0.88H) avoiding sky and vehicle bonnet."""
    mask = np.zeros((height, width), dtype=np.uint8)
    poly = np.array(
        [
            [int(0.38 * width), int(0.60 * height)],
            [int(0.62 * width), int(0.60 * height)],
            [int(0.80 * width), int(0.88 * height)],
            [int(0.20 * width), int(0.88 * height)],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [poly], 255)
    return mask > 0


def estimate_pair_scale(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    T_wc_a: np.ndarray,
    T_wc_b: np.ndarray,
    K: np.ndarray,
    depth_map_a: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> float | None:
    """Short-baseline (2-frame) triangulation scale cross-check against UniDepthV2."""
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
    H, W = gray_a.shape

    trap = build_road_trapezoid_mask(H, W).astype(np.uint8) * 255
    if valid_mask is not None:
        eroded = cv2.erode(valid_mask.astype(np.uint8) * 255, np.ones((15, 15), np.uint8))
        trap = cv2.bitwise_and(trap, eroded)

    pts_a = cv2.goodFeaturesToTrack(gray_a, maxCorners=250, qualityLevel=0.01, minDistance=10, mask=trap)
    if pts_a is None or len(pts_a) < 15:
        return None

    pts_b, status, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts_a, None)
    valid = status.squeeze(-1) == 1
    if valid.sum() < 12:
        return None
    pts_a = pts_a[valid].reshape(-1, 2)
    pts_b = pts_b[valid].reshape(-1, 2)

    flow_mag = np.linalg.norm(pts_b - pts_a, axis=-1)
    moving = flow_mag > 1.5
    if moving.sum() < 10:
        return None
    pts_a = pts_a[moving]
    pts_b = pts_b[moving]

    pts_3d_vo = triangulate_correspondences(pts_a, pts_b, T_wc_a, T_wc_b, K)
    if pts_3d_vo is None:
        return None

    z_vo = pts_3d_vo[:, 2]
    u_idx = np.clip(np.round(pts_a[:, 0]).astype(int), 0, W - 1)
    v_idx = np.clip(np.round(pts_a[:, 1]).astype(int), 0, H - 1)
    z_metric = depth_map_a[v_idx, u_idx]

    good = np.isfinite(z_vo) & (z_vo > 0.05) & (z_metric >= 3.0) & (z_metric <= 30.0)
    if good.sum() < 8:
        return None
    return float(np.median(z_metric[good] / z_vo[good]))


def fit_ground_plane_ransac(
    points_3d: np.ndarray,
    n_iters: int = 300,
    thresh: float = 0.20,
    min_abs_ny: float = 0.90,
    height_range: tuple[float, float] | None = None,
):
    """Fit plane n.X + d = 0 with upward normal (ny <= -min_abs_ny in x-right, y-down, z-forward frame)."""
    rng = np.random.default_rng(42)
    N = len(points_3d)
    if N < 30:
        return None, None, 0.0
    best_inliers = None
    best_count = 0
    for _ in range(n_iters):
        idx = rng.choice(N, size=3, replace=False)
        p0, p1, p2 = points_3d[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        if normal[1] > 0:
            normal = -normal
        if abs(normal[1]) < min_abs_ny:
            continue
        d = -np.dot(normal, p0)
        if height_range is not None and not (height_range[0] <= abs(d) <= height_range[1]):
            continue
        dists = np.abs(points_3d @ normal + d)
        inliers = dists < thresh
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < 20:
        return None, None, 0.0
    pts = points_3d[best_inliers]
    centroid = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - centroid, full_matrices=False)
    normal = vh[-1]
    if normal[1] > 0:
        normal = -normal
    if abs(normal[1]) < min_abs_ny:
        return None, None, 0.0
    d = -np.dot(normal, centroid)
    if height_range is not None and not (height_range[0] <= abs(d) <= height_range[1]):
        return None, None, 0.0
    return normal, float(d), best_count / N


def parse_bengaluru_gps_windows(
    csv_path: str,
    ts_sec: np.ndarray,
    poses: np.ndarray,
    window_sec: float = 10.0,
    min_speed_mps: float = 2.0,
) -> dict:
    """Plan C: Compute per-10s-window GPS scale from CSV speed*dt, skipping stopped (<2 m/s) windows."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[(df["Latitude"].abs() > 1.0) & (df["Longitude"].abs() > 1.0)].copy()
    t0_ms = float(df["Timestamp"].iloc[0])
    duration_sec = float(ts_sec[-1] - ts_sec[0]) if len(ts_sec) > 1 else 60.0
    df = df[df["Timestamp"] <= t0_ms + duration_sec * 1000.0].reset_index(drop=True)
    t_rel = (df["Timestamp"].values - t0_ms) / 1000.0
    dt = np.clip(np.diff(t_rel), 0.0, 2.0)
    speed = np.clip(df["speed"].values[:-1], 0.0, 40.0)
    seg_dist = speed * dt
    seg_t = t_rel[:-1]

    total_gps_speed_m = float(seg_dist.sum())

    # 1 Hz Haversine cross-check
    sec_bins = ((df["Timestamp"] - t0_ms) // 1000).astype(int)
    df_1hz = df.groupby(sec_bins)[["Latitude", "Longitude"]].median().reset_index(drop=True)
    coords = list(zip(df_1hz["Latitude"], df_1hz["Longitude"]))
    hav_m = 0.0
    for (lat1, lon1), (lat2, lon2) in zip(coords[:-1], coords[1:]):
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
        hav_m += 6371000.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    # VO per-step displacement
    vo_step = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    vo_t = ts_sec[:-1] - ts_sec[0]

    windows = []
    n_win = max(1, int(duration_sec // window_sec))
    for w in range(n_win):
        w0, w1 = w * window_sec, (w + 1) * window_sec
        d_gps = float(seg_dist[(seg_t >= w0) & (seg_t < w1)].sum())
        d_vo = float(vo_step[(vo_t >= w0) & (vo_t < w1)].sum())
        mean_v = d_gps / window_sec
        if mean_v >= min_speed_mps and d_vo > 1e-4:
            windows.append(
                {
                    "window_s": [w0, w1],
                    "gps_m": round(d_gps, 2),
                    "vo_units": round(d_vo, 4),
                    "mean_speed_mps": round(mean_v, 2),
                    "scale": round(d_gps / d_vo, 4),
                }
            )

    if not windows:
        return {
            "total_gps_m": round(total_gps_speed_m, 2),
            "gps_haversine_1hz_m": round(hav_m, 2),
            "moving_windows": 0,
            "scale_gps_median": None,
            "scale_gps_cv": None,
            "window_err_median_pct": None,
            "windows": [],
        }

    s_vals = np.array([w["scale"] for w in windows], dtype=np.float64)
    s_med = float(np.median(s_vals))
    s_cv = float(np.std(s_vals) / max(np.mean(s_vals), 1e-6))
    win_errs = [abs(w["vo_units"] * s_med - w["gps_m"]) / w["gps_m"] * 100.0 for w in windows]

    return {
        "total_gps_m": round(total_gps_speed_m, 2),
        "gps_haversine_1hz_m": round(hav_m, 2),
        "moving_windows": len(windows),
        "scale_gps_median": round(s_med, 4),
        "scale_gps_cv": round(s_cv, 4),
        "window_err_median_pct": round(float(np.median(win_errs)), 2),
        "windows": windows,
    }


def main() -> None:
    import yaml
    from tqdm import tqdm

    parser = argparse.ArgumentParser(description="Phase 1 Kill Switch Test 1 (Plan C): Geometry, GPS Scale & Ground Plane.")
    parser.add_argument("--dataset", choices=["bengaluru", "meteor"], required=True)
    parser.add_argument("--video", required=True, help="Path to raw MP4 clip.")
    parser.add_argument("--meta", default="", help="Bengaluru CSV or METEOR Frame XML zip.")
    parser.add_argument("--max-sec", type=float, default=60.0, help="Seconds of clip to evaluate.")
    parser.add_argument("--out-dir", default="runs/p1_geometry", help="Output directory for diagnostics.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open("configs/gates.yaml", "r", encoding="utf-8") as f:
        gates = yaml.safe_load(f)

    K_virtual = build_virtual_K(
        gates["virtual_camera"]["width"],
        gates["virtual_camera"]["height"],
        gates["virtual_camera"]["hfov_deg"],
    )

    if args.dataset == "bengaluru":
        K_src = np.array([[1250.6, 0.0, 978.4], [0.0, 1254.8, 562.1], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([0.0936, -0.5403, 7.2525e-04, 0.0084, 0.7632], dtype=np.float64)
        map_x, map_y = build_pinhole_remap(K_src, dist, K_virtual)
        cam_meta = {"source": "pocoX3_calib_yaml", "K_src": K_src.tolist(), "dist": dist.tolist(), "K_virtual": K_virtual.tolist()}
    else:
        calib_subset = sample_calibration_frames(args.video, n_frames=20, max_seconds=args.max_sec)
        map_x, map_y, cam_meta = estimate_geocalib_remap(calib_subset, K_virtual, device="cuda")
        del calib_subset
        gc.collect()

    save_camera_contract(os.path.join(args.out_dir, f"{args.dataset}_camera.json"), cam_meta)
    virtual_frames, ts_sec, frame_idx = sample_frames_at_fps(
        args.video, target_fps=15.0, max_seconds=args.max_sec, remap=(map_x, map_y)
    )
    valid_mask = virtual_frames[0].sum(axis=-1) > 0
    black_frac = float((~valid_mask).mean())
    print(f"Sampled & remapped {len(virtual_frames)} frames at ~15 fps (black_border={black_frac:.1%})")
    cv2.imwrite(os.path.join(args.out_dir, f"{args.dataset}_undistorted_sample.jpg"), virtual_frames[0])

    poses, tracked_ts = run_dpvo(virtual_frames, K_virtual, weights_path="external/weights/dpvo.pth")
    gc.collect()
    tracked_frac = len(poses) / max(1, len(virtual_frames))
    print(f"DPVO tracked {len(poses)}/{len(virtual_frames)} frames ({tracked_frac:.1%})")

    # Plan C: 10s-window GPS scale (Bengaluru)
    gps_info = {}
    if args.dataset == "bengaluru" and args.meta and os.path.exists(args.meta):
        gps_info = parse_bengaluru_gps_windows(args.meta, ts_sec, poses, window_sec=10.0, min_speed_mps=2.0)

    # Sample at ~1 Hz (every 15 frames) in FP32 to avoid BF16 horizon drift and stay low-RAM
    sample_indices = list(range(0, len(poses) - 3, 15))
    needed = set(sample_indices) | {i + 2 for i in sample_indices} | {0}
    for idx_f in range(len(virtual_frames)):
        if idx_f not in needed:
            virtual_frames[idx_f] = None
    gc.collect()

    from unidepth.models import UniDepthV2
    from unidepth.utils.camera import Pinhole

    depth_model = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").cuda().eval()
    depth_model.resolution_level = 5
    K_t = torch.from_numpy(K_virtual).float().cuda().unsqueeze(0)
    cam_obj = Pinhole(K=K_t)

    H, W = virtual_frames[0].shape[:2]
    trap_mask = build_road_trapezoid_mask(H, W) & valid_mask

    unidepth_scales = []
    cam_heights = []
    horizon_rows = []
    inlier_ratios = []
    fail_reasons = {"too_few_pts": 0, "bad_normal_or_height": 0, "low_inliers": 0}
    rng_sub = np.random.default_rng(42)

    for i in tqdm(sample_indices, desc=f"UniDepthV2 FP32 ({args.dataset})"):
        rgb = cv2.cvtColor(virtual_frames[i], cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().cuda().unsqueeze(0) / 255.0
        with torch.no_grad():
            pred = depth_model.infer(img_t, cam_obj)
        pts = pred["points"].squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        del pred, img_t
        depth_map = pts[..., 2]

        roi_valid = trap_mask & (depth_map >= 3.0) & (depth_map <= 18.0)
        valid_roi = pts[roi_valid]
        if len(valid_roi) < 100:
            fail_reasons["too_few_pts"] += 1
        else:
            if len(valid_roi) > 4000:
                valid_roi = valid_roi[rng_sub.choice(len(valid_roi), size=4000, replace=False)]
            normal, d, inlier_ratio = fit_ground_plane_ransac(
                valid_roi, thresh=0.20, min_abs_ny=0.90, height_range=(0.8, 2.2)
            )
            if normal is None:
                fail_reasons["bad_normal_or_height"] += 1
            elif inlier_ratio < 0.25:
                fail_reasons["low_inliers"] += 1
            else:
                cam_heights.append(abs(d))
                inlier_ratios.append(inlier_ratio)
                v_hor = K_virtual[1, 2] - K_virtual[1, 1] * (normal[2] / normal[1])
                if 0.0 <= v_hor < H:
                    horizon_rows.append(float(v_hor))

        s_pair = estimate_pair_scale(
            virtual_frames[i], virtual_frames[i + 2], poses[i], poses[i + 2], K_virtual, depth_map, valid_mask=valid_mask
        )
        if s_pair is not None and 0.1 < s_pair < 500.0:
            unidepth_scales.append(s_pair)

    plane_success_rate = len(cam_heights) / max(1, len(sample_indices))
    vo_total_units = float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())
    duration_actual = float(ts_sec[-1] - ts_sec[0]) if len(ts_sec) > 1 else args.max_sec

    scale_primary = gps_info.get("scale_gps_median")
    scale_unidepth = round(float(np.median(unidepth_scales)), 4) if unidepth_scales else None
    if scale_primary is None:
        scale_primary = scale_unidepth or 1.0

    scaled_vo_m = vo_total_units * scale_primary
    gps_total_m = gps_info.get("total_gps_m")
    total_err_pct = (
        round(abs(scaled_vo_m - gps_total_m) / gps_total_m * 100.0, 2)
        if gps_total_m and gps_total_m > 1.0
        else None
    )

    vis = virtual_frames[0].copy()
    if horizon_rows:
        med_hor = int(round(float(np.median(horizon_rows))))
        cv2.line(vis, (0, med_hor), (vis.shape[1], med_hor), (0, 255, 255), 2)
    cv2.imwrite(os.path.join(args.out_dir, f"{args.dataset}_horizon_check.jpg"), vis)

    report = {
        "dataset": args.dataset,
        "video": args.video,
        "scale_mode": "plan_c_gps_10s_windows" if gps_info.get("scale_gps_median") else "unidepth_2frame_fallback",
        "virtual_hfov_deg": gates["virtual_camera"]["hfov_deg"],
        "black_border_fraction": round(black_frac, 4),
        "frames_sampled": len(virtual_frames),
        "dpvo_tracked_fraction": round(tracked_frac, 4),
        "scale_gps_median": gps_info.get("scale_gps_median"),
        "scale_gps_window_cv": gps_info.get("scale_gps_cv"),
        "scale_unidepth_2frame_median": scale_unidepth,
        "moving_gps_windows": gps_info.get("moving_windows"),
        "gps_window_err_median_pct": gps_info.get("window_err_median_pct"),
        "scaled_vo_distance_m": round(scaled_vo_m, 2),
        "gps_distance_m": gps_total_m,
        "gps_haversine_1hz_m": gps_info.get("gps_haversine_1hz_m"),
        "vo_vs_gps_error_pct": total_err_pct,
        "implied_speed_kmh": round((scaled_vo_m / max(duration_actual, 1.0)) * 3.6, 2),
        "plane_frames_eval": len(sample_indices),
        "plane_success_rate": round(plane_success_rate, 3),
        "plane_fail_reasons": fail_reasons,
        "cam_height_mean_m": round(float(np.mean(cam_heights)), 3) if cam_heights else None,
        "cam_height_std_m": round(float(np.std(cam_heights)), 3) if cam_heights else None,
        "plane_inlier_ratio_mean": round(float(np.mean(inlier_ratios)), 3) if inlier_ratios else None,
        "horizon_v_px_median": round(float(np.median(horizon_rows)), 1) if horizon_rows else None,
        "gps_windows": gps_info.get("windows", []),
    }
    report_path = os.path.join(args.out_dir, f"{args.dataset}_p1_geometry_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== P1 Geometry Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
