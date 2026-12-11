import json
import os
import cv2
import numpy as np
import torch


def build_virtual_K(width: int = 960, height: int = 544, hfov_deg: float = 70.0) -> np.ndarray:
    fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def bengaluru_camera(f_eff: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Poco X3 calib.yaml (K, distortion). The recorded stream is EIS-zoomed: ``f_eff`` scales fx, fy
    together (cx, cy and distortion kept); see cameras.bengaluru.effective_focal_px in configs/gates.yaml."""
    K = np.array([[1250.6, 0.0, 978.4], [0.0, 1254.8, 562.1], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([0.0936, -0.5403, 7.2525e-04, 0.0084, 0.7632], dtype=np.float64)
    if f_eff:
        K[1, 1] *= f_eff / K[0, 0]
        K[0, 0] = f_eff
    return K, dist


def build_pinhole_remap(
    K_src: np.ndarray,
    dist_coeffs: np.ndarray,
    K_virtual: np.ndarray,
    out_size: tuple[int, int] = (960, 544),
) -> tuple[np.ndarray, np.ndarray]:
    map_x, map_y = cv2.initUndistortRectifyMap(
        cameraMatrix=K_src,
        distCoeffs=dist_coeffs,
        R=np.eye(3, dtype=np.float64),
        newCameraMatrix=K_virtual,
        size=out_size,
        m1type=cv2.CV_32FC1,
    )
    return map_x, map_y


def _project_rays_with_geocalib_cam(cam, rays_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cam, "world2image"):
        out = cam.world2image(rays_t)
        if isinstance(out, tuple):
            return out[0], out[1]
        return out, torch.ones(out.shape[:-1], dtype=torch.bool, device=out.device)
    if hasattr(cam, "project"):
        out = cam.project(rays_t)
        if isinstance(out, tuple):
            return out[0], out[1]
        return out, torch.ones(out.shape[:-1], dtype=torch.bool, device=out.device)
    if hasattr(cam, "denormalize") and hasattr(cam, "distort"):
        xy = rays_t[..., :2] / rays_t[..., 2:3].clamp(min=1e-6)
        pts_2d = cam.denormalize(cam.distort(xy))
        return pts_2d, rays_t[..., 2] > 0
    raise AttributeError(f"Unsupported GeoCalib camera API on {type(cam)}: {dir(cam)}")


def estimate_geocalib_remap(
    frames_bgr: list[np.ndarray],
    K_virtual: np.ndarray,
    out_size: tuple[int, int] = (960, 544),
    device: str = "cuda",
    override_focal_px: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate joint clip intrinsics + simple_divisional distortion via GeoCalib."""
    from geocalib import GeoCalib

    model = GeoCalib(weights="distorted").to(device).eval()

    # 1. Joint multi-frame calibration (shared_intrinsics=True) for stable clip camera contract
    joint_subset = frames_bgr[: min(16, len(frames_bgr))]
    imgs_joint = [
        torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
        for f in joint_subset
    ]
    batch_joint = torch.stack(imgs_joint, dim=0).to(device)
    with torch.no_grad():
        res_joint = model.calibrate(batch_joint, camera_model="simple_divisional", shared_intrinsics=True)
    cam_joint = res_joint["camera"][0]
    if override_focal_px is not None:
        cam_joint.f.data.fill_(float(override_focal_px))
    joint_f = cam_joint.f.detach().cpu().tolist()
    joint_c = cam_joint.c.detach().cpu().tolist()
    joint_k1 = cam_joint.k1.detach().cpu().tolist() if hasattr(cam_joint, "k1") else None
    del batch_joint, res_joint

    # 2. Per-frame focal spread check across small batches (keeps host/GPU RAM low)
    f_scalars = []
    batch_size = 4
    for start in range(0, len(frames_bgr), batch_size):
        chunk = frames_bgr[start : start + batch_size]
        imgs = [torch.from_numpy(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0 for f in chunk]
        batch = torch.stack(imgs, dim=0).to(device)
        with torch.no_grad():
            res = model.calibrate(batch, camera_model="simple_divisional", shared_intrinsics=False)
        f_vals = res["camera"].f.detach().cpu().numpy().mean(axis=-1)
        f_scalars.extend(float(fv) for fv in f_vals)
        del batch, res

    f_arr = np.array(f_scalars, dtype=np.float64)
    focal_mean = float(np.mean(f_arr))
    focal_cv_raw = float(np.std(f_arr) / max(focal_mean, 1e-6))
    lo, hi = np.percentile(f_arr, [15, 85])
    f_trim = f_arr[(f_arr >= lo) & (f_arr <= hi)]
    focal_cv_trimmed = float(np.std(f_trim) / max(np.mean(f_trim), 1e-6)) if len(f_trim) >= 3 else focal_cv_raw

    w_out, h_out = out_size
    u, v = np.meshgrid(np.arange(w_out, dtype=np.float64), np.arange(h_out, dtype=np.float64))
    ones = np.ones_like(u)
    pix_h = np.stack([u, v, ones], axis=-1).reshape(-1, 3)
    rays = (np.linalg.inv(K_virtual) @ pix_h.T).T

    rays_t = torch.from_numpy(rays).float().to(device)
    with torch.no_grad():
        pts_2d, valid = _project_rays_with_geocalib_cam(cam_joint, rays_t)

    pts_2d_np = pts_2d.detach().cpu().numpy().reshape(h_out, w_out, 2)
    valid_np = valid.detach().cpu().numpy().reshape(h_out, w_out)
    pts_2d_np[~valid_np] = -1.0

    map_x = pts_2d_np[..., 0].astype(np.float32)
    map_y = pts_2d_np[..., 1].astype(np.float32)

    meta = {
        "model": "geocalib_simple_divisional_joint",
        "num_frames": len(frames_bgr),
        "joint_focal": joint_f,
        "joint_principal_point": joint_c,
        "joint_k1": joint_k1,
        "focal_mean_px": round(focal_mean, 2),
        "focal_cv": round(focal_cv_trimmed, 4),
        "focal_cv_raw": round(focal_cv_raw, 4),
        "K_virtual": K_virtual.tolist(),
    }
    del model, rays_t, cam_joint
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return map_x, map_y, meta


def save_camera_contract(out_json: str, meta: dict) -> None:
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
