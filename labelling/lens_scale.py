"""Lens scale from rotation: image yaw vs GPS course change.

On a lens with the right shape but the wrong focal f_a, the virtual pinhole view is the true view
with tan(angle) scaled by q = F_true / f_a, so the rotation recovered from frame pairs is q times
the true yaw. GPS course change over the same windows gives the true yaw, hence F_true = slope * f_a.
Rotation comes from per-pair essential matrices (RANSAC, fixed seed): deterministic and independent
of DPVO. The GPS clock offset is searched on the yaw signal itself.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def pair_pose(frames: list[np.ndarray], K: np.ndarray, mask: np.ndarray | None,
              min_inliers: int = 40, fb_thresh_px: float = 0.7):
    """Relative pose from the first to the last of a short run of undistorted grey frames.
    Features are tracked frame to frame (forward-backward checked) and one essential matrix is
    solved between the ends: a longer baseline gives more rotation per pair for the same pixel noise.
    Returns (R, t, n_inliers, median_flow_px); R, t are None when the geometry is not trustworthy."""
    g0 = frames[0]
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=1000, qualityLevel=0.01, minDistance=9,
                                 mask=None if mask is None else mask.astype(np.uint8) * 255)
    if p0 is None or len(p0) < min_inliers:
        return None, None, 0, 0.0
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    start, cur = p0.copy(), p0.copy()
    for ga, gb in zip(frames[:-1], frames[1:]):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(ga, gb, cur, None, **lk)
        back, stb, _ = cv2.calcOpticalFlowPyrLK(gb, ga, nxt, None, **lk)
        ok = (st[:, 0] == 1) & (stb[:, 0] == 1) & (np.linalg.norm((back - cur)[:, 0], axis=1) < fb_thresh_px)
        start, cur = start[ok], nxt[ok]
        if len(cur) < min_inliers:
            return None, None, int(len(cur)), 0.0
    a, b = start[:, 0].astype(np.float64), cur[:, 0].astype(np.float64)
    flow = float(np.median(np.linalg.norm(b - a, axis=1)))
    cv2.setRNGSeed(0)
    try:  # the 5-point solver asserts on degenerate samples (e.g. near-zero parallax)
        E, inl = cv2.findEssentialMat(a, b, K, method=cv2.RANSAC, prob=0.999, threshold=0.75)
        if E is None or E.shape != (3, 3):
            return None, None, 0, flow
        n_in, R, t, _ = cv2.recoverPose(E, a, b, K, mask=inl.copy())
    except cv2.error:
        return None, None, 0, flow
    if n_in < min_inliers:
        return None, None, int(n_in), flow
    return R, t[:, 0], int(n_in), flow


def pair_yaw_deg(frames: list[np.ndarray], K: np.ndarray, mask: np.ndarray | None,
                 min_inliers: int = 40, fb_thresh_px: float = 0.7) -> tuple[float | None, int]:
    """Heading change (deg; right turn positive) over a short run of frames; None if untrustworthy."""
    R, _, n_in, _ = pair_pose(frames, K, mask, min_inliers, fb_thresh_px)
    if R is None:
        return None, n_in
    rv = cv2.Rodrigues(R)[0][:, 0]
    # R maps camera-0 coordinates to the last camera; a right turn rotates the camera by +a about
    # +y (down), so R carries -a about y.
    return float(-math.degrees(rv[1])), int(n_in)


def clip_foe_row(frames: list[np.ndarray], K: np.ndarray, mask: np.ndarray | None, stride: int = 5,
                 max_yaw_deg: float = 1.5, min_flow_px: float = 3.0) -> tuple[float | None, int]:
    """Median image row of the focus of expansion over straight, moving runs of ``stride`` steps.
    On a flat road this is the horizon row, measured without GPS or VO."""
    rows = []
    for i0 in range(0, len(frames) - stride, stride):
        R, t, _, flow = pair_pose(frames[i0: i0 + stride + 1], K, mask)
        if R is None or flow < min_flow_px:
            continue
        if abs(math.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))) > max_yaw_deg:
            continue
        c = -R.T @ t  # last camera centre in the first camera's frame = direction of travel
        if c[2] <= 0.9 * np.linalg.norm(c):
            continue
        rows.append(K[1, 2] + K[1, 1] * c[1] / c[2])
    return (float(np.median(rows)) if rows else None), len(rows)


def clip_yaw_steps(frames: list[np.ndarray], t: np.ndarray, K: np.ndarray, mask: np.ndarray | None,
                   stride: int = 5) -> tuple[np.ndarray, list[float | None], list[int]]:
    """Yaw over consecutive non-overlapping runs of ``stride`` frame steps: (run end times incl. start, steps, inliers)."""
    idx = list(range(0, len(frames) - 1, stride))
    if idx[-1] != len(frames) - 1:
        idx.append(len(frames) - 1)
    steps, inl = [], []
    for i0, i1 in zip(idx[:-1], idx[1:]):
        s, n = pair_yaw_deg(frames[i0: i1 + 1], K, mask)
        steps.append(s)
        inl.append(n)
    return np.asarray(t)[idx], steps, inl


def clip_yaw_track(t: np.ndarray, steps_deg: list[float | None]) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative yaw at each frame time, failed pairs bridged by linear interpolation of the rate."""
    steps = np.array([np.nan if s is None else s for s in steps_deg], dtype=np.float64)
    good = np.isfinite(steps)
    if good.sum() < 2:
        return t, np.full(len(t), np.nan)
    mid = 0.5 * (t[1:] + t[:-1])
    dt = np.diff(t)
    rate = steps / dt
    rate[~good] = np.interp(mid[~good], mid[good], rate[good])
    return t, np.concatenate([[0.0], np.cumsum(rate * dt)])


def gps_course_track(track, t_grid: np.ndarray, half_window_s: float = 1.0, min_speed_mps: float = 3.0) -> np.ndarray:
    """Unwrapped GPS course (deg) on t_grid from chords of +-half_window_s; NaN when slow/unknown."""
    out = np.full(len(t_grid), np.nan)
    for i, tc in enumerate(t_grid):
        a, b = tc - half_window_s, tc + half_window_s
        if not track.covers(a, b) or track.speed(a, b) < min_speed_mps or track.course_fn is None:
            continue
        c = track.course_fn(a, b)
        if c is not None:
            out[i] = c
    good = np.isfinite(out)
    if good.sum() >= 2:
        out[good] = np.rad2deg(np.unwrap(np.deg2rad(out[good])))
    return out


def yaw_slope_vs_gps(t: np.ndarray, yaw_cum: np.ndarray, track, window_s: float = 4.0, step_s: float = 1.0,
                     min_turn_deg: float = 12.0, max_lag_s: float = 8.0, lag_step_s: float = 0.25,
                     half_window_s: float = 1.0) -> dict:
    """Slope of image yaw on GPS course change over turn windows, at the best GPS clock offset.

    Positive lag: GPS(t + lag) matches video(t), as in ``GpsTrack.shifted``.
    """
    empty = {"slope": None, "lag_s": None, "n_turn_windows": 0, "turn_signal_deg": 0.0, "corr": None}
    if not np.isfinite(yaw_cum).any():
        return empty
    starts = np.arange(t[0], t[-1] - window_s + 1e-9, step_s)
    if len(starts) < 4:
        return empty
    # The GPS course is a +-half_window_s chord, i.e. a moving average of heading: give the image yaw
    # the same boxcar so both signals pass the same filter (otherwise the slope is biased ~3%).
    off = np.linspace(-half_window_s, half_window_s, 21)
    good_t = np.isfinite(yaw_cum)
    smooth = lambda tc: np.interp(tc[:, None] + off[None, :], t[good_t], yaw_cum[good_t]).mean(axis=1)
    lo, hi = t[good_t][0] + half_window_s, t[good_t][-1] - half_window_s
    starts = starts[(starts >= lo) & (starts + window_s <= hi)]
    if len(starts) < 4:
        return empty
    dv = smooth(starts + window_s) - smooth(starts)

    def gps_d(lag: float) -> np.ndarray:
        grid = np.concatenate([starts, starts + window_s]) + lag
        c = gps_course_track(track, grid, half_window_s=half_window_s)
        return c[len(starts):] - c[: len(starts)]

    def score(lag: float):
        dg = gps_d(lag)
        ok = np.isfinite(dg) & np.isfinite(dv)
        if ok.sum() < 6 or np.std(dg[ok]) < 1e-6 or np.std(dv[ok]) < 1e-9:
            return None, dg
        return float(np.corrcoef(dv[ok], dg[ok])[0, 1]), dg

    best = (None, -2.0, None)
    for lag in np.arange(-max_lag_s, max_lag_s + 1e-9, lag_step_s):
        cr, dg = score(float(lag))
        if cr is not None and cr > best[1]:
            best = (float(lag), cr, dg)
    if best[0] is None:
        return empty
    lag, cr, dg = best
    turn = np.isfinite(dg) & np.isfinite(dv) & (np.abs(dg) >= min_turn_deg)
    if turn.sum() < 2:
        return {**empty, "lag_s": lag, "corr": round(cr, 4)}
    g, v = dg[turn], dv[turn]
    return {
        "slope": round(float((g * v).sum() / (g * g).sum()), 4),
        "slope_median_ratio": round(float(np.median(v / g)), 4),
        "lag_s": round(lag, 2),
        "lag_at_search_edge": bool(abs(abs(lag) - max_lag_s) < 1e-9),
        "corr": round(cr, 4),
        "n_turn_windows": int(turn.sum()),
        "turn_signal_deg": round(float(np.abs(g).sum()), 1),
    }
