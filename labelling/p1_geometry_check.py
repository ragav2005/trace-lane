import argparse
import json
import math
import os
import zipfile
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from camera_norm import (
    build_pinhole_remap,
    build_virtual_K,
    estimate_geocalib_remap,
    save_camera_contract,
)


def sample_frames_at_fps(video_path: str, target_fps: float, max_seconds: float | None = None):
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
            frames.append(frame)
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            timestamps_sec.append(pos_ms / 1000.0 if pos_ms > 0 else idx / src_fps)
            frame_indices.append(idx)
        idx += 1
    cap.release()
    return frames, np.array(timestamps_sec, dtype=np.float64), np.array(frame_indices, dtype=np.int64)


def run_dpvo(frames_bgr: list[np.ndarray], K_virtual: np.ndarray, weights_path: str):
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    from scipy.spatial.transform import Rotation

    if not os.path.exists(weights_path):
        os.makedirs(os.path.dirname(weights_path), exist_ok=True)
        url = "https://huggingface.co/datasets/princeton-vl/DPVO/resolve/main/dpvo.pth"
        torch.hub.download_url_to_file(url, weights_path)

    cfg.merge_from_list(["BUFFER_SIZE", 2048, "PATCHES_PER_FRAME", 80])
    h, w = frames_bgr[0].shape[:2]
    slam = DPVO(cfg, weights_path, ht=h, wd=w, viz=False)
    intrinsics = torch.tensor(
        [K_virtual[0, 0], K_virtual[1, 1], K_virtual[0, 2], K_virtual[1, 2]],
        dtype=torch.float32,
        device="cuda",
    )

    for t, bgr in enumerate(frames_bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).cuda()
        slam(t, img_t, intrinsics)

    poses, tstamps = slam.terminate()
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


def estimate_pair_scale(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    T_wc_a: np.ndarray,
    T_wc_b: np.ndarray,
    K: np.ndarray,
    depth_map_a: np.ndarray,
) -> float | None:
    """Triangulate road features between frame a and b using unscaled VO pose, compare with metric depth."""
    gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
    H, W = gray_a.shape

    mask = np.zeros_like(gray_a)
    mask[int(0.55 * H) : int(0.92 * H), int(0.20 * W) : int(0.80 * W)] = 255
    pts_a = cv2.goodFeaturesToTrack(gray_a, maxCorners=200, qualityLevel=0.01, minDistance=12, mask=mask)
    if pts_a is None or len(pts_a) < 15:
        return None

    pts_b, status, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, pts_a, None)
    valid = status.squeeze(-1) == 1
    if valid.sum() < 12:
        return None
    pts_a = pts_a[valid].reshape(-1, 2)
    pts_b = pts_b[valid].reshape(-1, 2)

    # Relative transform from camera a to camera b: T_ba = inv(T_wc_b) @ T_wc_a
    T_ba = np.linalg.inv(T_wc_b) @ T_wc_a
    if np.linalg.norm(T_ba[:3, 3]) < 1e-4:
        return None

    P_a = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P_b = K @ T_ba[:3, :4]
    pts_4d = cv2.triangulatePoints(P_a, P_b, pts_a.T, pts_b.T)
    z_vo = pts_4d[2] / np.maximum(pts_4d[3], 1e-8)

    u_idx = np.clip(np.round(pts_a[:, 0]).astype(int), 0, W - 1)
    v_idx = np.clip(np.round(pts_a[:, 1]).astype(int), 0, H - 1)
    z_metric = depth_map_a[v_idx, u_idx]

    good = (z_vo > 0.05) & (z_metric >= 3.0) & (z_metric <= 35.0)
    if good.sum() < 8:
        return None
    return float(np.median(z_metric[good] / z_vo[good]))


def fit_ground_plane_ransac(points_3d: np.ndarray, n_iters: int = 300, thresh: float = 0.06):
    """Fit plane n.X + d = 0 with upward normal (ny < 0 in camera frame x-right, y-down, z-forward)."""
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
        d = -np.dot(normal, p0)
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
    _, _, vh = np.linalg.svd(pts - centroid)
    normal = vh[-1]
    if normal[1] > 0:
        normal = -normal
    d = -np.dot(normal, centroid)
    return normal, float(d), best_count / N


def parse_meteor_gps_distance(fxml_zip: str, start_idx: int, end_idx: int) -> float | None:
    coords = []
    with zipfile.ZipFile(fxml_zip, "r") as zf:
        names_set = set(zf.namelist())
        for idx in range(start_idx, end_idx + 1, 15):
            name = f"Annotations/frame_{idx:06d}.xml"
            if name not in names_set:
                continue
            root = ET.fromstring(zf.read(name))
            lat_el = root.find(".//GPSData/latitude")
            lon_el = root.find(".//GPSData/longitude")
            if lat_el is not None and lon_el is not None:
                lat, lon = float(lat_el.text or 0.0), float(lon_el.text or 0.0)
                if abs(lat) > 1.0 and abs(lon) > 1.0:
                    coords.append((lat, lon))
    if len(coords) < 2:
        return None
    dist = 0.0
    for (lat1, lon1), (lat2, lon2) in zip(coords[:-1], coords[1:]):
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
        dist += 6371000.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return dist


def parse_bengaluru_gps_distance(csv_path: str, duration_sec: float) -> float | None:
    df = pd.read_csv(csv_path)
    df = df[(df["Latitude"].abs() > 1.0) & (df["Longitude"].abs() > 1.0)].copy()
    if len(df) < 2:
        return None
    t0 = df["Timestamp"].iloc[0]
    df = df[df["Timestamp"] <= t0 + duration_sec * 1000.0]
    coords = list(zip(df["Latitude"], df["Longitude"]))
    dist = 0.0
    for (lat1, lon1), (lat2, lon2) in zip(coords[:-1], coords[1:]):
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
        dist += 6371000.0 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return dist


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Kill Switch Test 1: Geometry, Scale, Ground Plane & Horizon.")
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

    raw_frames, ts_sec, frame_idx = sample_frames_at_fps(args.video, target_fps=15.0, max_seconds=args.max_sec)
    print(f"Sampled {len(raw_frames)} frames at ~15 fps from {args.video}")

    if args.dataset == "bengaluru":
        K_src = np.array([[1250.6, 0.0, 978.4], [0.0, 1254.8, 562.1], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([0.0936, -0.5403, 7.2525e-04, 0.0084, 0.7632], dtype=np.float64)
        map_x, map_y = build_pinhole_remap(K_src, dist, K_virtual)
        cam_meta = {"source": "pocoX3_calib_yaml", "K_src": K_src.tolist(), "dist": dist.tolist()}
    else:
        calib_subset = [raw_frames[i] for i in np.linspace(0, len(raw_frames) - 1, min(20, len(raw_frames)), dtype=int)]
        map_x, map_y, cam_meta = estimate_geocalib_remap(calib_subset, K_virtual, device="cuda")

    save_camera_contract(os.path.join(args.out_dir, f"{args.dataset}_camera.json"), cam_meta)
    virtual_frames = [cv2.remap(f, map_x, map_y, interpolation=cv2.INTER_LINEAR) for f in raw_frames]
    cv2.imwrite(os.path.join(args.out_dir, f"{args.dataset}_undistorted_sample.jpg"), virtual_frames[0])

    poses, tracked_ts = run_dpvo(virtual_frames, K_virtual, weights_path="external/weights/dpvo.pth")
    tracked_frac = len(poses) / max(1, len(virtual_frames))
    print(f"DPVO tracked {len(poses)}/{len(virtual_frames)} frames ({tracked_frac:.1%})")

    from unidepth.models import UniDepthV2
    from unidepth.utils.camera import Pinhole

    depth_model = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").cuda().eval()
    K_t = torch.from_numpy(K_virtual).float().cuda().unsqueeze(0)
    cam_obj = Pinhole(K=K_t)

    sample_indices = list(range(0, len(poses) - 8, 7))
    scales = []
    cam_heights = []
    horizon_rows = []
    inlier_ratios = []

    for i in sample_indices:
        rgb = cv2.cvtColor(virtual_frames[i], cv2.COLOR_BGR2RGB)
        img_t = torch.from_numpy(rgb).permute(2, 0, 1).float().cuda().unsqueeze(0) / 255.0
        with torch.no_grad():
            pred = depth_model.infer(img_t, cam_obj)
        pts = pred["points"].squeeze(0).permute(1, 2, 0).cpu().numpy()
        depth_map = pts[..., 2]

        H, W, _ = pts.shape
        roi = pts[int(0.60 * H) : int(0.92 * H), int(0.35 * W) : int(0.65 * W)]
        valid_roi = roi[(roi[..., 2] >= 4.0) & (roi[..., 2] <= 15.0)]
        normal, d, inlier_ratio = fit_ground_plane_ransac(valid_roi)
        if normal is not None and inlier_ratio >= 0.5:
            cam_heights.append(abs(d))
            inlier_ratios.append(inlier_ratio)
            v_hor = K_virtual[1, 2] - K_virtual[1, 1] * (normal[2] / normal[1])
            horizon_rows.append(v_hor)

        s_pair = estimate_pair_scale(virtual_frames[i], virtual_frames[i + 7], poses[i], poses[i + 7], K_virtual, depth_map)
        if s_pair is not None and 0.05 < s_pair < 500.0:
            scales.append(s_pair)

    median_scale = float(np.median(scales)) if scales else 1.0
    vo_dists = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    raw_vo_total = float(vo_dists.sum())
    scaled_vo_m = raw_vo_total * median_scale

    gps_dist = None
    if args.dataset == "meteor" and args.meta and os.path.exists(args.meta):
        gps_dist = parse_meteor_gps_distance(args.meta, int(frame_idx[0]), int(frame_idx[-1]))
    elif args.dataset == "bengaluru" and args.meta and os.path.exists(args.meta):
        gps_dist = parse_bengaluru_gps_distance(args.meta, args.max_sec)

    scale_err_pct = None
    if gps_dist is not None and gps_dist > 1.0:
        scale_err_pct = round(abs(scaled_vo_m - gps_dist) / gps_dist * 100.0, 2)

    vis = virtual_frames[0].copy()
    if horizon_rows:
        med_hor = int(round(float(np.median(horizon_rows))))
        cv2.line(vis, (0, med_hor), (vis.shape[1], med_hor), (0, 255, 255), 2)
    cv2.imwrite(os.path.join(args.out_dir, f"{args.dataset}_horizon_check.jpg"), vis)

    report = {
        "dataset": args.dataset,
        "video": args.video,
        "frames_sampled": len(virtual_frames),
        "dpvo_tracked_fraction": round(tracked_frac, 4),
        "metric_scale_factor": round(median_scale, 4),
        "scaled_vo_distance_m": round(scaled_vo_m, 2),
        "gps_distance_m": round(gps_dist, 2) if gps_dist is not None else None,
        "vo_vs_gps_error_pct": scale_err_pct,
        "cam_height_mean_m": round(float(np.mean(cam_heights)), 3) if cam_heights else None,
        "cam_height_std_m": round(float(np.std(cam_heights)), 3) if cam_heights else None,
        "plane_inlier_ratio_mean": round(float(np.mean(inlier_ratios)), 3) if inlier_ratios else None,
        "horizon_v_px_median": round(float(np.median(horizon_rows)), 1) if horizon_rows else None,
    }
    report_path = os.path.join(args.out_dir, f"{args.dataset}_p1_geometry_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n=== P1 Geometry Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
