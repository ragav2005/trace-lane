"""Pure metric functions for the P1 geometry kill switch.

Everything here depends only on numpy / cv2, so it is unit-tested on the laptop
without a GPU, DPVO, UniDepthV2 or the raw data (see tests/test_p1_metrics.py).

Conventions
-----------
* Camera frame: x right, y down, z forward (OpenCV).
* Poses are T_wc (camera-to-world) 4x4 matrices; world = first camera frame.
* Ground plane: n . X + d = 0 with n pointing up (n_y < 0); camera height = |d|.
* Headings / courses are compass-style degrees (clockwise positive when seen
  from above). In the camera-0 world frame that is atan2(x, z).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Basic geometry
# --------------------------------------------------------------------------- #
def wrap_deg(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def circular_mean_deg(angles_deg: np.ndarray) -> float | None:
    a = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    if a.size == 0:
        return None
    return math.degrees(math.atan2(float(np.mean(np.sin(a))), float(np.mean(np.cos(a)))))


def triangulate_correspondences(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    T_wc_a: np.ndarray,
    T_wc_b: np.ndarray,
    K: np.ndarray,
) -> np.ndarray | None:
    """Triangulate pixel correspondences into camera-a coordinates (pose units)."""
    T_ba = np.linalg.inv(T_wc_b) @ T_wc_a
    if np.linalg.norm(T_ba[:3, 3]) < 1e-6:
        return None
    P_a = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P_b = K @ T_ba[:3, :4]
    pts_4d = cv2.triangulatePoints(P_a, P_b, np.asarray(pts_a, np.float64).T, np.asarray(pts_b, np.float64).T)
    w = pts_4d[3]
    valid = np.abs(w) > 1e-12
    pts_3d = np.full((len(pts_a), 3), np.nan, dtype=np.float64)
    pts_3d[valid] = (pts_4d[:3, valid] / w[valid]).T
    return pts_3d


def fit_ground_plane_ransac(
    points_3d: np.ndarray,
    n_iters: int = 300,
    thresh: float = 0.15,
    min_abs_ny: float = 0.88,
    height_range: tuple[float, float] | None = None,
    seed: int = 42,
):
    """RANSAC plane with an upward normal. Returns (normal, d, inlier_ratio) or (None, None, 0)."""
    rng = np.random.default_rng(seed)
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
        if norm < 1e-9:
            continue
        normal /= norm
        if normal[1] > 0:
            normal = -normal
        if abs(normal[1]) < min_abs_ny:
            continue
        d = -np.dot(normal, p0)
        if height_range is not None and not (height_range[0] <= abs(d) <= height_range[1]):
            continue
        inliers = np.abs(points_3d @ normal + d) < thresh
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


def ground_height_from_points(
    pts_metric: np.ndarray,
    z_range: tuple[float, float] = (3.0, 40.0),
    thresh_m: float = 0.12,
    min_inlier_ratio: float = 0.30,
    height_range: tuple[float, float] = (0.5, 3.5),
) -> dict | None:
    """Camera height from metric 3D road points (e.g. GPS-scaled VO triangulation)."""
    p = pts_metric[np.all(np.isfinite(pts_metric), axis=1)]
    p = p[(p[:, 2] >= z_range[0]) & (p[:, 2] <= z_range[1])]
    if len(p) < 30:
        return None
    normal, d, ratio = fit_ground_plane_ransac(p, thresh=thresh_m, min_abs_ny=0.88, height_range=height_range)
    if normal is None or ratio < min_inlier_ratio:
        return None
    return {"height_m": abs(d), "normal": normal, "inlier_ratio": ratio, "n_points": int(len(p))}


def height_along_normal(
    pts: np.ndarray,
    normal: np.ndarray,
    z_range: tuple[float, float] = (3.0, 30.0),
    min_points: int = 10,
    mad_k: float = 3.0,
    min_inlier_frac: float = 0.5,
) -> dict | None:
    """Camera height as a 1-parameter fit: h = median(-n . X) over road points, with ``n`` fixed.

    The ground *direction* is far better determined than a free 3-point RANSAC plane on a few
    dozen noisy far-field points (UniDepthV2's normal agrees with the VO horizon to 5-8 px on
    both datasets), so only the offset is estimated. Off-road points (vehicles, kerbs) are
    rejected with a MAD test. Units follow ``pts`` (metres if GPS-scaled, VO units otherwise).
    """
    p = pts[np.all(np.isfinite(pts), axis=1)]
    p = p[(p[:, 2] >= z_range[0]) & (p[:, 2] <= z_range[1])]
    if len(p) < min_points:
        return None
    h = -(p @ normal)
    med = float(np.median(h))
    if med <= 0:
        return None
    mad = 1.4826 * float(np.median(np.abs(h - med)))
    inl = np.abs(h - med) <= max(mad_k * mad, 0.03 * med)
    if inl.sum() < min_points or inl.mean() < min_inlier_frac:
        return None
    return {"height_m": float(np.median(h[inl])), "n_points": int(len(p)), "inlier_ratio": float(inl.mean()),
            "mad_m": round(mad, 4)}


def plane_horizon_row(normal: np.ndarray, K: np.ndarray, u: float | None = None) -> float:
    """Image row of the plane's vanishing line at column u (default: principal point column)."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = cx if u is None else u
    nx, ny, nz = normal
    return float(cy - fy * (nz + nx * (u - cx) / fx) / ny)


def foe_points(
    poses: np.ndarray,
    K: np.ndarray,
    idx_list: list[int],
    k: int,
    max_lateral_ratio: float = 0.3,
    min_rel_norm: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Focus of expansion (u, v) of the chord from frame i to i+k, in frame i's image.

    The chord of a car's motion is parallel to the local road, so its vanishing
    point lies on the road's horizon line. This is a scale-free horizon estimate
    from VO alone, independent of UniDepthV2. NaN where invalid.
    """
    n = len(poses)
    chords = []
    for i in idx_list:
        j = i + k
        if j >= n:
            chords.append(None)
            continue
        T = np.linalg.inv(poses[i]) @ poses[j]
        chords.append(T[:3, 3].copy())
    norms = np.array([np.linalg.norm(c) for c in chords if c is not None], dtype=np.float64)
    ref = float(np.median(norms)) if norms.size else 0.0
    us, vs = [], []
    for c in chords:
        if c is None or ref <= 0 or np.linalg.norm(c) < min_rel_norm * ref or c[2] <= 1e-12:
            us.append(np.nan)
            vs.append(np.nan)
            continue
        if abs(c[0] / c[2]) > max_lateral_ratio:
            us.append(np.nan)
            vs.append(np.nan)
            continue
        us.append(K[0, 2] + K[0, 0] * c[0] / c[2])
        vs.append(K[1, 2] + K[1, 1] * c[1] / c[2])
    return np.array(us, dtype=np.float64), np.array(vs, dtype=np.float64)


def road_roi_mask(
    height: int,
    width: int,
    K: np.ndarray,
    horizon_v: float,
    bottom_row: int | None = None,
    min_rows_below_horizon: float = 30.0,
    half_width_m: float = 3.0,
    h_guess_m: float = 1.4,
) -> np.ndarray:
    """Road region placed relative to the horizon, not at fixed image fractions.

    Rows start ``min_rows_below_horizon`` px below the horizon (~40 m at f=831, h=1.4) and the
    lateral extent is +-``half_width_m`` on a flat road: |u - cx| <= half_width * (v - hor) / h.
    ``h_guess_m`` only shapes the region; the height itself is measured from the points.
    """
    bottom_row = height if bottom_row is None else min(height, bottom_row)
    v = np.arange(height, dtype=np.float64)[:, None]
    u = np.arange(width, dtype=np.float64)[None, :]
    dv = v - horizon_v
    rows_ok = (dv >= min_rows_below_horizon) & (v < bottom_row)
    cols_ok = np.abs(u - K[0, 2]) <= half_width_m * np.maximum(dv, 0.0) / h_guess_m
    return rows_ok & cols_ok


def dpvo_crop_rows(h_full: int, top_frac: float, bottom_frac: float, multiple: int = 16) -> tuple[int, int]:
    """(top, bottom) rows kept for DPVO; height is a multiple of 16. Cropping the top shifts cy by -top."""
    top = int(math.floor(h_full * max(0.0, min(0.5, float(top_frac)))))
    bottom = int(math.floor(h_full * (1.0 - max(0.0, min(0.4, float(bottom_frac))))))
    h = bottom - top
    h -= h % multiple
    h = max(multiple * 4, h)
    return top, top + h


def dpvo_crop_height(h_full: int, crop_bottom_frac: float, multiple: int = 16, max_frac: float = 0.4) -> int:
    """Rows kept for DPVO after removing the bottom band, rounded down to a multiple of 16."""
    frac = max(0.0, min(max_frac, float(crop_bottom_frac)))
    h = int(math.floor(h_full * (1.0 - frac)))
    h -= h % multiple
    return max(multiple * 4, h)


def bottom_band_static_profile(
    gray_frames: list[np.ndarray],
    valid_mask: np.ndarray | None = None,
    std_thresh: float = 4.0,
    bands: tuple[float, ...] = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20),
) -> tuple[dict, np.ndarray]:
    """Fraction of temporally static valid pixels in bottom bands (hood / dashboard detector).

    Returns ({"0-4%": frac, ...}, per-pixel temporal std image).
    """
    stack = np.stack([g.astype(np.float32) for g in gray_frames], axis=0)
    std = stack.std(axis=0)
    H = std.shape[0]
    valid = np.ones_like(std, dtype=bool) if valid_mask is None else valid_mask.astype(bool)
    static = (std < std_thresh) & valid
    profile = {}
    for lo, hi in zip(bands[:-1], bands[1:]):
        r0, r1 = int(round(H * (1.0 - hi))), int(round(H * (1.0 - lo)))
        n_valid = int(valid[r0:r1].sum())
        profile[f"{int(lo * 100)}-{int(hi * 100)}%"] = round(float(static[r0:r1].sum()) / n_valid, 3) if n_valid else None
    return profile, std


# --------------------------------------------------------------------------- #
# External SLAM trajectories (MASt3R-SLAM keyframes, TUM format)
# --------------------------------------------------------------------------- #
def quat_to_matrix(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(q_xyzw, dtype=np.float64) / np.linalg.norm(q_xyzw)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (x, y, z, w), w >= 0."""
    m = R
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q, dtype=np.float64)
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def _slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(min(1.0, d))
    return (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)


def load_tum_trajectory(path: str) -> tuple[np.ndarray, np.ndarray]:
    """TUM lines 't tx ty tz qx qy qz qw' -> (t, 4x4 matrices as written)."""
    rows = [list(map(float, ln.split())) for ln in open(path, encoding="utf-8") if ln.strip() and not ln.startswith("#")]
    arr = np.array(rows, dtype=np.float64)
    T = np.tile(np.eye(4), (len(arr), 1, 1))
    for k, r in enumerate(arr):
        T[k, :3, :3] = quat_to_matrix(r[4:8])
        T[k, :3, 3] = r[1:4]
    order = np.argsort(arr[:, 0])
    return arr[order, 0], T[order]


def interpolate_keyframe_poses(kf_index: np.ndarray, kf_T: np.ndarray, n_frames: int) -> np.ndarray:
    """Poses for frames 0..n-1 from keyframes at (float) frame indices: slerp rotation, lerp translation.

    Frames before the first / after the last keyframe are held constant (reported separately).
    """
    kf_index = np.asarray(kf_index, dtype=np.float64)
    qs = [matrix_to_quat(T[:3, :3]) for T in kf_T]
    out = np.tile(np.eye(4), (n_frames, 1, 1))
    for f in range(n_frames):
        j = int(np.searchsorted(kf_index, f, side="right"))
        if j == 0:
            out[f] = kf_T[0]
            continue
        if j >= len(kf_index):
            out[f] = kf_T[-1]
            continue
        i0, i1 = j - 1, j
        a = (f - kf_index[i0]) / max(kf_index[i1] - kf_index[i0], 1e-9)
        out[f, :3, :3] = quat_to_matrix(_slerp(qs[i0], qs[i1], a))
        out[f, :3, 3] = (1 - a) * kf_T[i0, :3, 3] + a * kf_T[i1, :3, 3]
    return out


def forward_motion_fraction(poses: np.ndarray, k: int) -> float | None:
    """Fraction of k-frame chords (expressed in the start camera) that point forward (+z).

    A car moves forward, so for correctly interpreted camera-to-world OpenCV poses this is ~1;
    ~0 means the poses are world-to-camera (or the z axis is flipped).
    """
    zs = []
    for i in range(0, len(poses) - k, max(1, k // 2)):
        c = (np.linalg.inv(poses[i]) @ poses[i + k])[:3, 3]
        if np.linalg.norm(c) > 1e-9:
            zs.append(c[2] / np.linalg.norm(c))
    return float(np.mean(np.array(zs) > 0.5)) if zs else None


# --------------------------------------------------------------------------- #
# DPVO health
# --------------------------------------------------------------------------- #
def detect_step_anomalies(
    poses: np.ndarray,
    fps: float,
    max_rot_rate_dps: float = 60.0,
    jump_factor: float = 5.0,
) -> np.ndarray:
    """Boolean per step (len N-1): physically implausible rotation or translation jump.

    A car does not rotate faster than ~60 deg/s; a step more than 5x the local
    (+-1 s) median step is a VO teleport. Thresholds are deliberately loose so
    that only genuine tracking breaks are flagged.
    """
    n = len(poses)
    if n < 2:
        return np.zeros(0, dtype=bool)
    R_rel = np.einsum("nji,njk->nik", poses[:-1, :3, :3], poses[1:, :3, :3])
    cos_a = np.clip((np.trace(R_rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    rot_deg = np.degrees(np.arccos(cos_a))
    rot_bad = rot_deg > max_rot_rate_dps / fps

    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    floor = 0.2 * float(np.median(steps)) + 1e-12
    half = max(1, int(round(fps)))
    jump_bad = np.zeros_like(rot_bad)
    for s in range(len(steps)):
        lo, hi = max(0, s - half), min(len(steps), s + half + 1)
        neigh = np.concatenate([steps[lo:s], steps[s + 1 : hi]])
        local = float(np.median(neigh)) if neigh.size else floor
        jump_bad[s] = steps[s] > jump_factor * max(local, floor)
    return rot_bad | jump_bad


# --------------------------------------------------------------------------- #
# GPS reference track
# --------------------------------------------------------------------------- #
@dataclass
class GpsTrack:
    """Cumulative GPS distance vs time (seconds relative to video start)."""

    t: np.ndarray
    cum_m: np.ndarray
    course_fn: Callable[[float, float], float | None] | None = None
    source: str = ""

    def __post_init__(self):
        t = np.asarray(self.t, dtype=np.float64)
        c = np.asarray(self.cum_m, dtype=np.float64)
        keep = np.concatenate([[True], np.diff(t) > 1e-9])
        self.t, self.cum_m = t[keep], c[keep]

    @property
    def t_end(self) -> float:
        return float(self.t[-1])

    def covers(self, t0: float, t1: float, tol: float = 1e-6) -> bool:
        return t0 >= self.t[0] - tol and t1 <= self.t[-1] + tol

    def dist(self, t0: float, t1: float) -> float:
        return float(np.interp(t1, self.t, self.cum_m) - np.interp(t0, self.t, self.cum_m))

    def speed(self, t0: float, t1: float) -> float:
        return self.dist(t0, t1) / max(t1 - t0, 1e-9)

    def shifted(self, lag_s: float) -> "GpsTrack":
        """Re-time the track for a GPS clock that runs ``lag_s`` late: video t <-> GPS t + lag."""
        fn = self.course_fn
        course = (lambda a, b: fn(a + lag_s, b + lag_s)) if fn is not None else None
        return GpsTrack(self.t - lag_s, self.cum_m.copy(), course_fn=course, source=f"{self.source}+lag{lag_s:+.2f}s")


def gps_track_from_speed(t_rel: np.ndarray, speed_mps: np.ndarray, **kw) -> GpsTrack:
    t_rel = np.asarray(t_rel, dtype=np.float64)
    dt = np.clip(np.diff(t_rel), 0.0, 2.0)
    seg = np.clip(np.asarray(speed_mps, dtype=np.float64)[:-1], 0.0, 40.0) * dt
    return GpsTrack(t_rel, np.concatenate([[0.0], np.cumsum(seg)]), **kw)


MAX_PLAUSIBLE_SPEED_MPS = 45.0


def drop_gps_glitches(t: np.ndarray, xyz: np.ndarray, max_speed: float = MAX_PLAUSIBLE_SPEED_MPS,
                      n_starts: int = 5) -> np.ndarray:
    """Indices of position fixes forming the longest chain reachable at <= max_speed.

    Each fix is kept if it is reachable from the previously kept fix at a plausible speed
    (METEOR's XML GPS has isolated jumps of km). The chain is grown from each of the first
    ``n_starts`` fixes and the longest one wins, so a glitched first fix cannot discard the clip.
    """
    t = np.asarray(t, dtype=np.float64)
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(t) == 0:
        return np.zeros(0, dtype=int)
    best: list[int] = []
    for s in range(min(n_starts, len(t))):
        keep = [s]
        for i in range(s + 1, len(t)):
            j = keep[-1]
            dt = t[i] - t[j]
            if dt > 0 and np.linalg.norm(xyz[i] - xyz[j]) / dt <= max_speed:
                keep.append(i)
        if len(keep) > len(best):
            best = keep
    return np.array(best, dtype=int)


def gps_fix_arrivals(frames: np.ndarray, xyz: np.ndarray, min_move_m: float = 1e-6) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Per-frame GPS (METEOR XML repeats the last fix on every frame) -> one sample per real fix.

    A fix is taken at the frame where the position first changes, so its time is right whatever the
    fix cadence (27 frames on some clips, 30 on others). Sampling every 30th frame instead returns a
    fix that is 0-26 frames stale and sometimes skips one: ~11% median error on 3 s distances on a
    27-frame clip. While the position does not change (a stop), the held fix is re-emitted every
    `cadence` frames so a stop is not smeared into the next move. Returns (frames, xyz, cadence).
    """
    frames = np.asarray(frames)
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(frames) == 0:
        return frames, xyz, None
    change = np.concatenate([[True], np.linalg.norm(np.diff(xyz, axis=0), axis=1) > min_move_m])
    idx = np.nonzero(change)[0]
    gaps = np.diff(frames[idx])
    cadence = int(np.median(gaps)) if len(gaps) else None
    if not cadence or cadence <= 0:
        return frames[idx], xyz[idx], cadence
    keep = []
    for a, b in zip(idx, list(idx[1:]) + [len(frames)]):
        keep.append(a)
        f_end = frames[b - 1]
        f = frames[a] + cadence
        while f <= f_end and (b == len(frames) or frames[b] - f > cadence // 2):
            keep.append(int(np.searchsorted(frames, f)))
            f += cadence
    keep = np.unique(np.array(keep, dtype=int))
    return frames[keep], xyz[keep], cadence


def gps_track_from_positions(t_rel: np.ndarray, xyz_m: np.ndarray, **kw) -> GpsTrack:
    seg = np.linalg.norm(np.diff(np.asarray(xyz_m, dtype=np.float64), axis=0), axis=1)
    return GpsTrack(np.asarray(t_rel, dtype=np.float64), np.concatenate([[0.0], np.cumsum(seg)]), **kw)


def ecef_to_enu_rotation(p_ecef: np.ndarray) -> np.ndarray:
    x, y, z = p_ecef
    lon = math.atan2(y, x)
    lat = math.atan2(z, math.hypot(x, y))  # geocentric latitude; < 0.2 deg error, fine for headings
    return np.array(
        [
            [-math.sin(lon), math.cos(lon), 0.0],
            [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)],
            [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)],
        ],
        dtype=np.float64,
    )


def ecef_course_fn(t_rel: np.ndarray, xyz_ecef: np.ndarray, min_disp_m: float = 1.0):
    t_rel = np.asarray(t_rel, dtype=np.float64)
    xyz = np.asarray(xyz_ecef, dtype=np.float64)
    R = ecef_to_enu_rotation(xyz[0])

    def course(t0: float, t1: float) -> float | None:
        if t0 < t_rel[0] - 1e-6 or t1 > t_rel[-1] + 1e-6:
            return None
        p0 = np.array([np.interp(t0, t_rel, xyz[:, k]) for k in range(3)])
        p1 = np.array([np.interp(t1, t_rel, xyz[:, k]) for k in range(3)])
        e, n, _ = R @ (p1 - p0)
        if math.hypot(e, n) < min_disp_m:
            return None
        return math.degrees(math.atan2(e, n))

    return course


def vo_course_deg(poses: np.ndarray, ts_rel: np.ndarray, t0: float, t1: float, min_rel_disp: float = 1e-9) -> float | None:
    """Course over ground of the VO trajectory between t0 and t1 (camera-0 world frame)."""
    p0 = np.array([np.interp(t0, ts_rel, poses[:, k, 3]) for k in range(3)])
    p1 = np.array([np.interp(t1, ts_rel, poses[:, k, 3]) for k in range(3)])
    v = p1 - p0
    if math.hypot(v[0], v[2]) < min_rel_disp:
        return None
    return math.degrees(math.atan2(v[0], v[2]))


# --------------------------------------------------------------------------- #
# VO vs GPS evaluation
# --------------------------------------------------------------------------- #
def evaluate_vo_against_gps(
    poses: np.ndarray,
    ts_rel: np.ndarray,
    track: GpsTrack,
    window_sec: float = 10.0,
    min_speed_mps: float = 3.0,
    turn_threshold_deg: float = 20.0,
    course_span_sec: float = 2.0,
    seg_sec: float = 3.0,
    seg_step_sec: float = 1.0,
    seg_track_tol_pct: float = 25.0,
    step_anomaly: np.ndarray | None = None,
    usable_flank_scale_tol: float = 0.15,
    usable_flank_rot_tol_deg: float = 6.0,
    usable_min_flank_sec: float = 2.0,
) -> dict:
    """Compare a DPVO trajectory to GPS.

    Honest (non-circular) metrics:
      * scale_gps_cv              -- spread of per-window GPS/VO scale (VO scale drift)
      * window_err_median_pct     -- each window predicted with the clip-median scale
      * window_err_loo_median_pct -- each window predicted with its neighbours' scale
      * seg3s_err_median_pct      -- 3 s ego-footprint horizon, scaled by its window
      * tracked_fraction          -- moving 3 s segments within tolerance and free of VO jumps
      * heading_err_*             -- course change, VO vs GPS, non-turn windows
      * yaw_slope                 -- regression of VO course change on GPS (focal check)
    ``scaled_vo_piecewise_m`` is circular by construction and only kept for reference.

    Per-segment usability (label-time quality gate, decided WITHOUT the segment's own error):
    a moving 3 s segment is usable when both flanks (>= usable_min_flank_sec each) exist, their
    GPS/VO scales agree within usable_flank_scale_tol, VO rotation inside each flank matches GPS
    within usable_flank_rot_tol_deg, and no VO step anomaly touches the flanks or the segment.
    Honest accuracy on usable segments: the segment's own flank-scaled distance error, and the
    heading change between the flanks (flank-to-flank course, not the within-flank rotation
    used for selection). Rejected segments are summarised too, to show the gate discriminates.
    """
    ts_rel = np.asarray(ts_rel, dtype=np.float64)
    n = min(len(poses), len(ts_rel))
    poses, ts_rel = poses[:n], ts_rel[:n]
    vo_step = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    vo_cum = np.concatenate([[0.0], np.cumsum(vo_step)])

    def vo_dist(t0: float, t1: float) -> float:
        return float(np.interp(t1, ts_rel, vo_cum) - np.interp(t0, ts_rel, vo_cum))

    def has_jump(t0: float, t1: float) -> bool:
        if step_anomaly is None or not len(step_anomaly):
            return False
        m = (ts_rel[:-1] >= t0) & (ts_rel[:-1] < t1)
        return bool(np.any(step_anomaly[: len(m)][m[: len(step_anomaly)]]))

    def gps_course(t0: float, t1: float) -> float | None:
        return track.course_fn(t0, t1) if track.course_fn is not None else None

    def rot_dev(a: float, b: float) -> float | None:
        """|VO - GPS| course change from the first to the second half of [a, b]."""
        m = (a + b) / 2.0
        v0, v1 = vo_course_deg(poses, ts_rel, a, m), vo_course_deg(poses, ts_rel, m, b)
        g0, g1 = gps_course(a, m), gps_course(m, b)
        if None in (v0, v1, g0, g1):
            return None
        return abs(wrap_deg(wrap_deg(v1 - v0) - wrap_deg(g1 - g0)))

    t_end = min(float(ts_rel[-1]), track.t_end)
    windows = []
    n_win = int(math.ceil(t_end / window_sec)) if t_end > 0 else 0
    for k in range(n_win):
        w0, w1 = k * window_sec, min(t_end, (k + 1) * window_sec)
        span = w1 - w0
        if span < 5.0 or not track.covers(w0, w1):
            continue
        d_gps = track.dist(w0, w1)
        d_vo = vo_dist(w0, w1)
        mean_v = d_gps / span
        if mean_v < min_speed_mps or d_vo <= 1e-9:
            continue
        cs = min(course_span_sec, span / 3.0)
        gps_dyaw = vo_dyaw = None
        if track.course_fn is not None:
            g0, g1 = track.course_fn(w0, w0 + cs), track.course_fn(w1 - cs, w1)
            if g0 is not None and g1 is not None:
                gps_dyaw = wrap_deg(g1 - g0)
        v0, v1 = vo_course_deg(poses, ts_rel, w0, w0 + cs), vo_course_deg(poses, ts_rel, w1 - cs, w1)
        if v0 is not None and v1 is not None:
            vo_dyaw = wrap_deg(v1 - v0)
        is_turn = bool(gps_dyaw is not None and abs(gps_dyaw) > turn_threshold_deg)
        heading_err = abs(wrap_deg(vo_dyaw - gps_dyaw)) if (gps_dyaw is not None and vo_dyaw is not None) else None
        windows.append(
            {
                "index": k,
                "window_s": [round(w0, 2), round(w1, 2)],
                "gps_m": round(d_gps, 2),
                "vo_units": round(d_vo, 6),
                "mean_speed_mps": round(mean_v, 2),
                "scale": d_gps / d_vo,
                "vo_dyaw_deg": round(vo_dyaw, 2) if vo_dyaw is not None else None,
                "gps_dyaw_deg": round(gps_dyaw, 2) if gps_dyaw is not None else None,
                "is_turn_window": is_turn,
                "heading_err_deg": round(heading_err, 2) if heading_err is not None else None,
            }
        )

    out = {
        "total_gps_m": round(track.dist(0.0, t_end), 2),
        "evaluated_duration_s": round(t_end, 2),
        "moving_windows": len(windows),
        "scale_gps_median": None,
        "scale_gps_cv": None,
        "window_err_median_pct": None,
        "window_err_loo_median_pct": None,
        "heading_err_median_deg": None,
        "heading_err_max_deg": None,
        "heading_windows_nonturn": 0,
        "yaw_slope": None,
        "yaw_signal_deg": None,
        "seg3s_count": 0,
        "seg3s_err_median_pct": None,
        "seg3s_err_p90_pct": None,
        "seg3s_err_loo_median_pct": None,
        "seg3s_err_flank_median_pct": None,
        "seg3s_err_flank_p90_pct": None,
        "tracked_fraction": None,
        "usable_fraction": None,
        "usable_seg_count": 0,
        "usable_flank_err_median_pct": None,
        "usable_flank_err_p90_pct": None,
        "usable_heading_err_median_deg": None,
        "usable_heading_err_p90_deg": None,
        "rejected_flank_err_median_pct": None,
        "scaled_vo_piecewise_m_circular": None,
        "windows": windows,
    }
    if not windows:
        return out

    s_vals = np.array([w["scale"] for w in windows], dtype=np.float64)
    s_med = float(np.median(s_vals))
    by_idx = {w["index"]: w for w in windows}
    win_errs, loo_errs = [], []
    for w in windows:
        win_errs.append(abs(w["vo_units"] * s_med - w["gps_m"]) / w["gps_m"] * 100.0)
        neigh = [by_idx[j]["scale"] for j in (w["index"] - 1, w["index"] + 1) if j in by_idx]
        if neigh:
            s_loo = float(np.mean(neigh))
            w["err_loo_pct"] = round(abs(w["vo_units"] * s_loo - w["gps_m"]) / w["gps_m"] * 100.0, 2)
            loo_errs.append(w["err_loo_pct"])
    for w in windows:
        w["scale"] = round(w["scale"], 6)

    non_turn = [w["heading_err_deg"] for w in windows if w["heading_err_deg"] is not None and not w["is_turn_window"]]
    pairs = [(w["gps_dyaw_deg"], w["vo_dyaw_deg"]) for w in windows if w["gps_dyaw_deg"] is not None and w["vo_dyaw_deg"] is not None]
    if pairs:
        g = np.array([p[0] for p in pairs])
        v = np.array([p[1] for p in pairs])
        out["yaw_signal_deg"] = round(float(np.abs(g).sum()), 2)
        if float((g * g).sum()) > 1e-6:
            out["yaw_slope"] = round(float((g * v).sum() / (g * g).sum()), 4)

    # 3 s segments (the ego-footprint horizon)
    seg_errs, seg_loo, seg_flank, tracked = [], [], [], []
    seg_records = []
    flank_sec = (window_sec - seg_sec) / 2.0
    t0 = 0.0
    while t0 + seg_sec <= t_end + 1e-9:
        t1 = t0 + seg_sec
        if track.covers(t0, t1):
            d_gps = track.dist(t0, t1)
            if d_gps / seg_sec >= min_speed_mps:
                k = int(((t0 + t1) / 2.0) // window_sec)
                scale = by_idx[k]["scale"] if k in by_idx else s_med
                err = abs(vo_dist(t0, t1) * scale - d_gps) / d_gps * 100.0
                seg_errs.append(err)
                neigh = [by_idx[j]["scale"] for j in (k - 1, k + 1) if j in by_idx]
                if neigh:
                    seg_loo.append(abs(vo_dist(t0, t1) * float(np.mean(neigh)) - d_gps) / d_gps * 100.0)
                # continuous ("flank") scale: from the seconds just before and after the
                # segment, never the segment itself -> honest for a sliding-scale pipeline
                fa0, fb1 = max(0.0, t0 - flank_sec), min(t_end, t1 + flank_sec)
                g_fl = track.dist(fa0, t0) + track.dist(t1, fb1) if track.covers(fa0, fb1) else 0.0
                v_fl = vo_dist(fa0, t0) + vo_dist(t1, fb1)
                flank_err = None
                if (t0 - fa0) + (fb1 - t1) >= flank_sec and v_fl > 1e-12 and g_fl / ((t0 - fa0) + (fb1 - t1)) >= min_speed_mps:
                    flank_err = abs(vo_dist(t0, t1) * g_fl / v_fl - d_gps) / d_gps * 100.0
                    seg_flank.append(flank_err)
                jump = has_jump(t0, t1)
                ok = (err <= seg_track_tol_pct) and not jump
                tracked.append(ok)
                # usability: flanks only (never this segment's own GPS distance)
                reasons, scale_ratio, rot_max, hdg_err = [], None, None, None
                if flank_err is None or (t0 - fa0) < usable_min_flank_sec or (fb1 - t1) < usable_min_flank_sec:
                    reasons.append("no_two_sided_flank")
                else:
                    gL, gR, vL, vR = track.dist(fa0, t0), track.dist(t1, fb1), vo_dist(fa0, t0), vo_dist(t1, fb1)
                    if min(gL, gR) <= 1e-9 or min(vL, vR) <= 1e-12:
                        reasons.append("flank_not_moving")
                    else:
                        scale_ratio = abs(math.log((gL / vL) / (gR / vR)))
                        if scale_ratio > math.log1p(usable_flank_scale_tol):
                            reasons.append("flank_scale_mismatch")
                    devs = [rot_dev(fa0, t0), rot_dev(t1, fb1)]
                    if None in devs:
                        reasons.append("flank_rotation_unmeasured")
                    else:
                        rot_max = max(devs)
                        if rot_max > usable_flank_rot_tol_deg:
                            reasons.append("flank_rotation_mismatch")
                    if has_jump(fa0, fb1):
                        reasons.append("vo_jump")
                    vL_c, vR_c = vo_course_deg(poses, ts_rel, fa0, t0), vo_course_deg(poses, ts_rel, t1, fb1)
                    gL_c, gR_c = gps_course(fa0, t0), gps_course(t1, fb1)
                    if None not in (vL_c, vR_c, gL_c, gR_c):
                        hdg_err = abs(wrap_deg(wrap_deg(vR_c - vL_c) - wrap_deg(gR_c - gL_c)))
                seg_records.append({"t": [round(t0, 1), round(t1, 1)], "err_pct": round(err, 2),
                                    "err_flank_pct": round(flank_err, 2) if flank_err is not None else None, "vo_jump": jump,
                                    "usable": not reasons, "reject": reasons,
                                    "flank_scale_logratio": round(scale_ratio, 4) if scale_ratio is not None else None,
                                    "flank_rot_dev_deg": round(rot_max, 2) if rot_max is not None else None,
                                    "heading_err_deg": round(hdg_err, 2) if hdg_err is not None else None})
        t0 += seg_step_sec

    use = [r for r in seg_records if r["usable"]]
    u_err = [r["err_flank_pct"] for r in use]
    u_hdg = [r["heading_err_deg"] for r in use if r["heading_err_deg"] is not None]
    rej_err = [r["err_flank_pct"] for r in seg_records if not r["usable"] and r["err_flank_pct"] is not None]
    pct = lambda v, q: round(float(np.percentile(v, q)), 2) if v else None  # noqa: E731
    out.update(
        {
            "usable_fraction": round(len(use) / len(seg_records), 4) if seg_records else None,
            "usable_seg_count": len(use),
            "usable_flank_err_median_pct": pct(u_err, 50),
            "usable_flank_err_p90_pct": pct(u_err, 90),
            "usable_heading_err_median_deg": pct(u_hdg, 50),
            "usable_heading_err_p90_deg": pct(u_hdg, 90),
            "rejected_flank_err_median_pct": pct(rej_err, 50),
        }
    )

    step_scales = np.array([by_idx[int(t // window_sec)]["scale"] if int(t // window_sec) in by_idx else s_med for t in ts_rel[:-1]])

    out.update(
        {
            "scale_gps_median": round(s_med, 6),
            "scale_gps_cv": round(float(np.std(s_vals) / max(np.mean(s_vals), 1e-12)), 4),
            "window_err_median_pct": round(float(np.median(win_errs)), 2),
            "window_err_loo_median_pct": round(float(np.median(loo_errs)), 2) if loo_errs else None,
            "heading_err_median_deg": round(float(np.median(non_turn)), 2) if non_turn else None,
            "heading_err_max_deg": round(float(np.max(non_turn)), 2) if non_turn else None,
            "heading_windows_nonturn": len(non_turn),
            "seg3s_count": len(seg_errs),
            "seg3s_err_median_pct": round(float(np.median(seg_errs)), 2) if seg_errs else None,
            "seg3s_err_p90_pct": round(float(np.percentile(seg_errs, 90)), 2) if seg_errs else None,
            "seg3s_err_loo_median_pct": round(float(np.median(seg_loo)), 2) if seg_loo else None,
            "seg3s_err_flank_median_pct": round(float(np.median(seg_flank)), 2) if seg_flank else None,
            "seg3s_err_flank_p90_pct": round(float(np.percentile(seg_flank, 90)), 2) if seg_flank else None,
            "tracked_fraction": round(float(np.mean(tracked)), 4) if tracked else None,
            "scaled_vo_piecewise_m_circular": round(float(np.sum(vo_step * step_scales)), 2),
            "segments_3s": seg_records,
        }
    )
    return out


def estimate_gps_time_offset(
    poses: np.ndarray,
    ts_rel: np.ndarray,
    track: GpsTrack,
    max_lag_s: float = 4.0,
    bin_s: float = 1.0,
    min_corr: float = 0.90,
    min_gain: float = 0.03,
) -> dict:
    """Lag (s) maximising the correlation of VO and GPS speed profiles (scale-free).

    Positive lag means the GPS clock runs late: GPS(t + lag) matches VO(t); apply it with
    ``track.shifted(lag)``. Coarse 0.25 s search over +-max_lag_s, then 0.05 s refinement.
    ``confident`` requires a strong correlation, a clear gain over zero lag, and a best lag
    away from the search edge -- on near-constant-speed clips the profile carries no timing
    information and the lag must not be applied.
    """
    n = min(len(poses), len(ts_rel))
    vo_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poses[:n, :3, 3], axis=0), axis=1))])
    t_end = min(float(ts_rel[n - 1]), track.t_end)
    edges = np.arange(0.0, t_end - bin_s + 1e-9, bin_s)
    empty = {"best_lag_s": None, "corr_at_best": None, "corr_at_zero": None, "confident": False}
    if len(edges) < 8:
        return empty
    vo_v = np.interp(edges + bin_s, ts_rel[:n], vo_cum) - np.interp(edges, ts_rel[:n], vo_cum)

    def corr(lag: float) -> float | None:
        a, b = edges + lag, edges + lag + bin_s
        ok = (a >= track.t[0]) & (b <= track.t_end)
        if ok.sum() < 8:
            return None
        g = np.interp(b[ok], track.t, track.cum_m) - np.interp(a[ok], track.t, track.cum_m)
        v = vo_v[ok]
        if np.std(g) < 1e-9 or np.std(v) < 1e-12:
            return None
        return float(np.corrcoef(v, g)[0, 1])

    def search(lags):
        best = (None, -2.0)
        for lag in lags:
            c = corr(float(lag))
            if c is not None and c > best[1]:
                best = (float(lag), c)
        return best

    coarse = search(np.arange(-max_lag_s, max_lag_s + 1e-9, 0.25))
    if coarse[0] is None:
        return empty
    fine = search(np.arange(coarse[0] - 0.25, coarse[0] + 0.25 + 1e-9, 0.05))
    best_lag, best_c = fine if fine[0] is not None else coarse
    c0 = corr(0.0)
    at_edge = abs(abs(coarse[0]) - max_lag_s) < 1e-9
    confident = bool(best_c >= min_corr and c0 is not None and best_c - c0 >= min_gain and not at_edge)
    return {
        "best_lag_s": round(best_lag, 2),
        "corr_at_best": round(best_c, 4),
        "corr_at_zero": round(c0, 4) if c0 is not None else None,
        "confident": confident,
    }


# --------------------------------------------------------------------------- #
# Camera-height stability
# --------------------------------------------------------------------------- #
def height_stability(times_s: list[float], heights_m: list[float], window_sec: float = 10.0, trim_m: float = 0.25) -> dict:
    """Stats for per-frame camera heights. ``times_s`` must be aligned 1:1 with ``heights_m``."""
    t = np.asarray(times_s, dtype=np.float64)
    h = np.asarray(heights_m, dtype=np.float64)
    assert t.shape == h.shape, "times and heights must be aligned"
    if h.size == 0:
        return {"n": 0, "median_m": None, "mean_m": None, "std_m": None, "trimmed_std_m": None,
                "half_clip_diff_m": None, "rolling_10s_std_m": None, "rolling_10s_medians_m": []}
    order = np.argsort(t)
    t, h = t[order], h[order]
    med = float(np.median(h))
    trim = h[np.abs(h - med) <= trim_m]
    trim = trim if trim.size >= 3 else h
    half = None
    if h.size >= 6:
        mid = h.size // 2
        half = round(abs(float(np.median(h[:mid])) - float(np.median(h[mid:]))), 3)
    meds = []
    for b in np.unique((t // window_sec).astype(int)):
        sel = h[(t // window_sec).astype(int) == b]
        if sel.size >= 2:
            meds.append(float(np.median(sel)))
    return {
        "n": int(h.size),
        "median_m": round(med, 3),
        "mean_m": round(float(np.mean(h)), 3),
        "std_m": round(float(np.std(h)), 3),
        "trimmed_std_m": round(float(np.std(trim)), 3),
        "half_clip_diff_m": half,
        "rolling_10s_std_m": round(float(np.std(meds)), 3) if len(meds) >= 2 else None,
        "rolling_10s_medians_m": [round(m, 3) for m in meds],
    }


# --------------------------------------------------------------------------- #
# Gate evaluation
# --------------------------------------------------------------------------- #
def _check(value, threshold, op: str, note: str = "") -> dict:
    if value is None or threshold is None:
        status = "na"
    elif op == "<=":
        status = "pass" if value <= threshold else "fail"
    elif op == ">=":
        status = "pass" if value >= threshold else "fail"
    else:
        raise ValueError(op)
    d = {"value": value, "op": op, "threshold": threshold, "status": status}
    if note:
        d["note"] = note
    return d


def geometry_gates_for(geo: dict, dataset: str | None) -> dict:
    """The geometry gate block with ``dataset_overrides[dataset]`` merged over it."""
    g = {k: v for k, v in geo.items() if k != "dataset_overrides"}
    g.update((geo.get("dataset_overrides") or {}).get(dataset or "", {}))
    return g


def evaluate_geometry_gates(r: dict, g: dict) -> dict:
    """Pass/fail for every P1 geometry check. ``r`` is the report, ``g`` the geometry gate block."""
    c = {}
    c["black_border_fraction"] = _check(r.get("black_border_fraction"), g["max_black_border_fraction"], "<=")
    c["moving_gps_windows"] = _check(r.get("moving_gps_windows"), g["min_moving_windows"], ">=",
                                     "enough GPS evidence to judge VO")
    c["dpvo_tracked_fraction"] = _check(r.get("dpvo_tracked_fraction"), g["min_dpvo_tracked_fraction"], ">=",
                                        f"moving 3 s segments within {g['seg_track_tol_pct']}% of GPS and free of VO jumps")
    c["scale_gps_window_cv"] = _check(r.get("scale_gps_window_cv"), g["max_scale_window_cv"], "<=")
    pct = 100.0 * g["max_vo_gps_scale_error"]
    c["gps_window_err_median_pct"] = _check(r.get("gps_window_err_median_pct"), pct, "<=")
    c["seg3s_err_median_pct"] = _check(r.get("seg3s_err_median_pct"), pct, "<=", "3 s ego-footprint horizon")
    c["seg3s_flank_err_median_pct"] = _check(r.get("seg3s_err_flank_median_pct"), g["max_seg3s_flank_err_median_pct"], "<=",
                                             "continuous GPS scale from the surrounding seconds, segment excluded")
    c["seg3s_flank_err_p90_pct"] = _check(r.get("seg3s_err_flank_p90_pct"), g["max_seg3s_flank_err_p90_pct"], "<=")
    c["usable_seg_count"] = _check(r.get("usable_seg_count"), g["min_usable_segments"], ">=",
                                   "3 s segments passing the flank quality gate (enough evidence)")
    c["usable_fraction"] = _check(r.get("usable_fraction"), g["min_usable_fraction"], ">=",
                                  "share of moving 3 s segments usable for labels (yield)")
    c["usable_flank_err_median_pct"] = _check(r.get("usable_flank_err_median_pct"), g["max_seg3s_flank_err_median_pct"], "<=",
                                              "usable segments; usability never looks at the segment's own error")
    c["usable_flank_err_p90_pct"] = _check(r.get("usable_flank_err_p90_pct"), g["max_seg3s_flank_err_p90_pct"], "<=")
    c["usable_heading_err_median_deg"] = _check(r.get("usable_heading_err_median_deg"), g["max_usable_heading_err_median_deg"], "<=",
                                                "flank-to-flank course change, VO vs GPS")
    c["usable_heading_err_p90_deg"] = _check(r.get("usable_heading_err_p90_deg"), g["max_usable_heading_err_p90_deg"], "<=")
    c["heading_err_median_deg"] = _check(r.get("heading_err_median_deg"), g["max_nonturn_heading_err_median_deg"], "<=")
    c["heading_err_max_deg"] = _check(r.get("heading_err_max_deg"), g["max_nonturn_heading_err_max_deg"], "<=")
    slope = r.get("yaw_slope")
    signal = r.get("yaw_signal_deg") or 0.0
    slope_err = round(abs(slope - 1.0), 4) if (slope is not None and signal >= g["min_yaw_signal_deg"]) else None
    c["yaw_slope_abs_err"] = _check(slope_err, g["max_yaw_slope_err"], "<=",
                                    f"NA unless GPS course change sums to >= {g['min_yaw_signal_deg']} deg")
    c["plane_success_rate"] = _check(r.get("plane_success_rate"), g["min_plane_success_rate"], ">=")
    h = r.get("cam_height_m")
    c["cam_height_min"] = _check(h, g["min_cam_height_m"], ">=")
    c["cam_height_max"] = _check(h, g["max_cam_height_m"], "<=")
    c["cam_height_frame_trimmed_std_m"] = _check(r.get("cam_height_trimmed_std_m"), g["max_cam_height_frame_trimmed_std_m"], "<=")
    c["cam_height_half_clip_diff_m"] = _check(r.get("cam_height_half_clip_diff_m"), g["max_cam_height_half_clip_diff_m"], "<=")
    c["cam_height_rolling_10s_std_m"] = _check(r.get("cam_height_rolling_10s_std_m"), g["max_cam_height_std_m"], "<=")
    c["height_source_disagreement"] = _check(r.get("height_unidepth_vs_vo_gps_rel_diff"), g["max_height_source_disagreement"], "<=",
                                             "UniDepth vs GPS-scaled VO triangulation; NA if UniDepth scale implausible")
    c["unidepth_vs_gps_scale_rel_diff"] = _check(r.get("scale_unidepth_vs_gps_rel_diff"), g["max_unidepth_gps_scale_diff"], "<=",
                                                 "NA if UniDepth scale implausible")
    c["horizon_foe_vs_plane_px"] = _check(r.get("horizon_foe_vs_plane_px"), g["max_horizon_error_px"], "<=",
                                          "VO focus of expansion vs UniDepth ground-plane horizon")
    c["geocalib_focal_cv"] = _check(r.get("geocalib_focal_cv"), g["max_geocalib_focal_cv"], "<=", "GeoCalib datasets only")

    statuses = [v["status"] for v in c.values()]
    failed = [k for k, v in c.items() if v["status"] == "fail"]
    na = [k for k, v in c.items() if v["status"] == "na"]
    required = g.get("required_checks", [])
    missing_required = [k for k in required if c.get(k, {}).get("status") != "pass"]
    # Required checks decide the verdict; failed diagnostics are surfaced as warnings, never dropped.
    overall = "PASS" if not missing_required else "FAIL"
    return {
        "overall": overall,
        "warnings": [k for k in failed if k not in required],
        "failed": failed,
        "not_evaluated": na,
        "required_not_passed": missing_required,
        "n_pass": statuses.count("pass"),
        "checks": c,
        "manual_checks": [
            "Open <dataset>_horizon_20frames.jpg: the yellow (median plane) line must sit within +-15 px "
            "of the visible horizon / road vanishing point on the 20 tiles.",
            "Open <dataset>_temporal_std.jpg: the DPVO crop line must lie above any static hood/dashboard band.",
        ],
    }
