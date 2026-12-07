import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
from camera_norm import build_virtual_K
from p1_geometry_check import triangulate_correspondences, fit_ground_plane_ransac


def test_synthetic_scale_and_ground_plane():
    K = build_virtual_K(960, 544, 70.0)
    true_scale = 3.75
    true_height = 1.40

    # Synthetic 3D road points on plane y = +1.40 m (camera frame: x-right, y-down, z-forward)
    rng = np.random.default_rng(7)
    x = rng.uniform(-3.0, 3.0, size=120)
    z = rng.uniform(5.0, 20.0, size=120)
    y = np.full_like(x, true_height)
    pts_metric = np.stack([x, y, z], axis=-1)

    # Camera moves forward +2.0 m in metric space -> +2.0 / true_scale in unscaled VO space
    T_wc_a = np.eye(4)
    T_wc_b_metric = np.eye(4)
    T_wc_b_metric[2, 3] = 2.0

    T_wc_b_vo = np.eye(4)
    T_wc_b_vo[2, 3] = 2.0 / true_scale

    # Project into camera a and camera b using metric poses
    p_a_h = (K @ pts_metric.T).T
    pts_a = p_a_h[:, :2] / p_a_h[:, 2:3]

    pts_b_cam = (np.linalg.inv(T_wc_b_metric)[:3, :3] @ pts_metric.T).T + np.linalg.inv(T_wc_b_metric)[:3, 3]
    p_b_h = (K @ pts_b_cam.T).T
    pts_b = p_b_h[:, :2] / p_b_h[:, 2:3]

    # Triangulate with unscaled VO pose
    pts_vo = triangulate_correspondences(pts_a, pts_b, T_wc_a, T_wc_b_vo, K)
    recovered_scale = float(np.median(pts_metric[:, 2] / pts_vo[:, 2]))
    assert abs(recovered_scale - true_scale) / true_scale < 1e-3, f"Expected {true_scale}, got {recovered_scale}"

    # Verify ground-plane RANSAC recovers exact camera height and level horizon
    normal, d, inl = fit_ground_plane_ransac(pts_metric, thresh=0.05, min_abs_ny=0.85)
    assert normal is not None and inl > 0.99
    assert abs(abs(d) - true_height) < 1e-3
    v_hor = K[1, 2] - K[1, 1] * (normal[2] / normal[1])
    assert abs(v_hor - 272.0) < 1e-2
