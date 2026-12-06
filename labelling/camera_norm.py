import json
import os
import cv2
import numpy as np
import torch


def build_virtual_K(width: int = 960, height: int = 544, hfov_deg: float = 90.0) -> np.ndarray:
    fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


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


def estimate_geocalib_remap(
    frames_bgr: list[np.ndarray],
    K_virtual: np.ndarray,
    out_size: tuple[int, int] = (960, 544),
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate intrinsics + simple_divisional distortion via GeoCalib and build remap LUTs."""
    from geocalib import GeoCalib

    model = GeoCalib(weights="distorted").to(device).eval()
    imgs = []
    for f in frames_bgr:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        imgs.append(t)
    batch = torch.stack(imgs, dim=0).to(device)

    with torch.no_grad():
        res = model.calibrate(batch, camera_model="simple_divisional", shared_intrinsics=True)

    cam = res["camera"]
    # Build pixel grid in virtual pinhole camera and project through GeoCalib camera model
    w_out, h_out = out_size
    u, v = np.meshgrid(np.arange(w_out, dtype=np.float64), np.arange(h_out, dtype=np.float64))
    ones = np.ones_like(u)
    pix_h = np.stack([u, v, ones], axis=-1).reshape(-1, 3)
    rays = (np.linalg.inv(K_virtual) @ pix_h.T).T  # (N, 3)

    rays_t = torch.from_numpy(rays).float().to(device).unsqueeze(0)
    with torch.no_grad():
        pts_2d, valid = cam.camera2image(rays_t)

    pts_2d_np = pts_2d.squeeze(0).cpu().numpy().reshape(h_out, w_out, 2)
    valid_np = valid.squeeze(0).cpu().numpy().reshape(h_out, w_out)
    pts_2d_np[~valid_np] = -1.0

    map_x = pts_2d_np[..., 0].astype(np.float32)
    map_y = pts_2d_np[..., 1].astype(np.float32)

    meta = {
        "model": "geocalib_simple_divisional",
        "focal": cam.f.detach().cpu().tolist(),
        "principal_point": cam.c.detach().cpu().tolist(),
        "dist": cam.dist.detach().cpu().tolist() if hasattr(cam, "dist") else None,
        "K_virtual": K_virtual.tolist(),
    }
    return map_x, map_y, meta


def save_camera_contract(out_json: str, meta: dict) -> None:
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
