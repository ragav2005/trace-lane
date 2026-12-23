"""tests for loading camera poses from other tools."""
import os

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
from labelling.geometry.run_geometry import MAST3R_FOLDER_TS_FPS, load_external_poses
from labelling.geometry.metrics import matrix_to_quat
from test_geometry_metrics import make_drive


def write_tum(path, idx, T, scale=1.0, origin=None):
    origin = np.eye(4) if origin is None else origin
    with open(path, "w") as f:
        for i, M in zip(idx, T):
            M = origin @ M
            q = matrix_to_quat(M[:3, :3])
            x, y, z = M[:3, 3] * scale
            f.write(f"{i / MAST3R_FOLDER_TS_FPS} {x} {y} {z} {q[0]} {q[1]} {q[2]} {q[3]}\n")


@pytest.mark.parametrize("as_tcw", [False, True])
def test_load_external_poses_recovers_trajectory(tmp_path, as_tcw):
    d = make_drive(duration=30.0, yaw_rate_fn=lambda t: 8.0 if 10 <= t < 15 else 0.0)
    P = d["poses"]
    rng = np.random.default_rng(4)
    kf = np.unique(np.concatenate([[0], np.sort(rng.choice(np.arange(1, len(P) - 1), 60, replace=False)), [len(P) - 1]]))
    origin = np.eye(4)
    origin[:3, 3] = [3.0, -1.0, 7.0]
    stored = np.linalg.inv(origin @ P[kf]) if as_tcw else P[kf]
    path = tmp_path / "traj.txt"
    write_tum(path, kf, stored, scale=1.0, origin=np.eye(4) if as_tcw else origin)
    poses, meta = load_external_poses(str(path), len(P), 15.0)
    assert meta["pose_convention"].startswith("inverse") == as_tcw
    assert meta["pose_forward_fraction"] == 1.0 and meta["pose_frame_coverage"] == 1.0
    assert np.allclose(poses[kf], P[kf], atol=1e-6)


def test_load_external_poses_rejects_wrong_timebase(tmp_path):
    d = make_drive(duration=10.0)
    P = d["poses"]
    path = tmp_path / "traj.txt"
    write_tum(path, np.arange(0, len(P)) * 2, P)
    with pytest.raises(ValueError):
        load_external_poses(str(path), len(P), 15.0)
