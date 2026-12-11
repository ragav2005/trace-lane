"""Fixed fisheye lens model and a target-free plumb-line fit.

Model: Kannala-Brandt (the OpenCV fisheye model) with a fixed principal point c,
    r(theta) = f * (theta + k1*theta^3 + k2*theta^5),
where theta is the angle between a ray and the optical axis and r the image radius in px.

Fit: straight 3D edges (poles, building edges, kerbs) project to great circles on the unit
sphere. Edge chains are pooled from many frames; for a candidate (f, k1) every chain is lifted
to bearings and its out-of-plane RMS, divided by its angular extent (a scale-free curvature),
is the chain error; the cost is a trimmed mean over the chains that some plausible lens straightens
(curved objects never qualify). Straightness is invariant to tan(theta) -> s*tan(theta), so it fixes
the lens shape but not its scale: the fit returns a valley (best k1 per focal) and the focal is
chosen from a metric reference -- rotation vs GPS course (lens_scale.py).
"""

from __future__ import annotations

import cv2
import math

import numpy as np

THETA_MAX = np.deg2rad(110.0)  # largest ray angle ever considered (well past a 140 deg diagonal)


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #
def kb_radius(theta, f: float, k1: float, k2: float = 0.0):
    t2 = theta * theta
    return f * theta * (1.0 + t2 * (k1 + k2 * t2))


def kb_is_valid(f: float, k1: float, k2: float, r_max: float) -> bool:
    """r(theta) must rise monotonically until it covers the image radius r_max."""
    if f <= 0:
        return False
    th = np.linspace(0.0, THETA_MAX, 2001)
    t2 = th * th
    deriv = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2 * t2
    r = kb_radius(th, f, k1, k2)
    reach = np.nonzero(r >= r_max)[0]
    if len(reach) == 0:
        return False
    return bool(np.all(deriv[: reach[0] + 1] > 0.05))


def kb_theta(r, f: float, k1: float, k2: float = 0.0, iters: int = 12):
    """Invert r(theta) by Newton from the equidistant guess (valid lenses only)."""
    th = np.clip(r / f, 0.0, THETA_MAX)
    for _ in range(iters):
        t2 = th * th
        g = f * th * (1.0 + t2 * (k1 + k2 * t2)) - r
        dg = f * (1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t2 * t2)
        th = np.clip(th - g / np.maximum(dg, 1e-6 * f), 0.0, THETA_MAX)
    return th


def pixels_to_bearings(pts, f: float, k1: float, k2: float, c) -> np.ndarray:
    """(N,2) source pixels -> (N,3) unit rays (x right, y down, z forward)."""
    d = np.asarray(pts, dtype=np.float64) - np.asarray(c, dtype=np.float64)
    r = np.hypot(d[:, 0], d[:, 1])
    th = kb_theta(r, f, k1, k2)
    s = np.sin(th) / np.maximum(r, 1e-9)
    return np.stack([d[:, 0] * s, d[:, 1] * s, np.cos(th)], axis=1)


def rays_to_pixels(rays, f: float, k1: float, k2: float, c) -> np.ndarray:
    rays = np.asarray(rays, dtype=np.float64)
    rho = np.hypot(rays[..., 0], rays[..., 1])
    th = np.arctan2(rho, rays[..., 2])
    r = kb_radius(th, f, k1, k2)
    s = r / np.maximum(rho, 1e-12)
    return np.stack([c[0] + rays[..., 0] * s, c[1] + rays[..., 1] * s], axis=-1)


def virtual_pitch_R(pitch_deg: float) -> np.ndarray:
    """Virtual-camera ray -> source-camera ray for a virtual camera aimed ``pitch_deg`` further down
    (y down, z forward): the virtual optical axis (0, 0, 1) becomes (0, sin p, cos p) in the source."""
    p = math.radians(pitch_deg)
    c, s = math.cos(p), math.sin(p)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def build_lens_remap(K_virtual: np.ndarray, out_size: tuple[int, int], lens: dict,
                     src_size: tuple[int, int] | None = None, pitch_deg: float = 0.0,
                     src_max_row: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """cv2.remap tables: virtual pinhole pixel -> source fisheye pixel (-1 outside the source).

    ``pitch_deg`` re-aims the virtual camera downward (negative: upward) inside the fisheye view.
    ``src_max_row`` marks source rows below it as invalid (e.g. a burned-in overlay bar)."""
    w, h = out_size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pix = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3)
    rays = (np.linalg.inv(K_virtual) @ pix.T).T
    if pitch_deg:
        rays = rays @ virtual_pitch_R(pitch_deg).T
    src = rays_to_pixels(rays, lens["f"], lens["k1"], lens.get("k2", 0.0), (lens["cx"], lens["cy"]))
    map_x = src[:, 0].reshape(h, w).astype(np.float32)
    map_y = src[:, 1].reshape(h, w).astype(np.float32)
    if src_size is not None:
        sw, sh = src_size
        bad = (map_x < 0) | (map_x > sw - 1) | (map_y < 0) | (map_y > sh - 1)
        if src_max_row is not None:
            bad |= map_y > src_max_row
        map_x[bad] = -1.0
        map_y[bad] = -1.0
    return map_x, map_y


# --------------------------------------------------------------------------- #
# Edge chains
# --------------------------------------------------------------------------- #
def edge_chains(gray: np.ndarray, valid: np.ndarray | None = None, min_len: int = 80, k: int = 6,
                max_local_turn_deg: float = 25.0, max_total_turn_deg: float = 70.0, n_resample: int = 24,
                canny=(60, 160)) -> np.ndarray:
    """Smooth edge chains (no corners) as (C, n_resample, 2) pixel arrays."""
    g = cv2.GaussianBlur(gray, (5, 5), 1.2)
    e = cv2.Canny(g, canny[0], canny[1])
    if valid is not None:
        e[~valid] = 0
    contours, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    used = np.zeros(e.shape, dtype=bool)
    out = []
    thr = np.deg2rad(max_local_turn_deg)
    for cnt in contours:
        P = cnt[:, 0, :]
        n = len(P)
        if n < min_len + 2 * k:
            continue
        d = (P[2 * k:] - P[:-2 * k]).astype(np.float64)       # direction centred at index i + k
        a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        good = np.ones(n, dtype=bool)
        good[:k] = False
        good[n - k:] = False
        sharp = np.nonzero(np.abs(a[k:] - a[:-k]) > thr)[0]   # turn across [i, i + k] in `a`
        for j in sharp:
            good[j: j + 3 * k] = False                        # drop the corner neighbourhood
        idx = np.nonzero(good)[0]
        if len(idx) == 0:
            continue
        runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
        for run in runs:
            if len(run) < min_len:
                continue
            Q = P[run]
            ai = a[np.clip(run - k, 0, len(a) - 1)]
            if abs(ai[-1] - ai[0]) > np.deg2rad(max_total_turn_deg):
                continue
            hit = used[Q[:, 1], Q[:, 0]]
            if hit.mean() > 0.5:                              # the return pass of a thin contour
                continue
            used[Q[:, 1], Q[:, 0]] = True
            sel = np.linspace(0, len(Q) - 1, n_resample).round().astype(int)
            out.append(Q[sel].astype(np.float64))
    if not out:
        return np.zeros((0, n_resample, 2), dtype=np.float64)
    return np.stack(out)


# --------------------------------------------------------------------------- #
# Plumb-line fit
# --------------------------------------------------------------------------- #
def chain_errors(chains: np.ndarray, f: float, k1: float, k2: float, c) -> np.ndarray:
    """Per-chain out-of-great-circle RMS / angular extent (dimensionless)."""
    C, m, _ = chains.shape
    B = pixels_to_bearings(chains.reshape(-1, 2), f, k1, k2, c).reshape(C, m, 3)
    s = np.linalg.svd(B, compute_uv=False)[:, 2] / np.sqrt(m)
    ext = np.arccos(np.clip(np.einsum("ij,ij->i", B[:, 0], B[:, -1]), -1.0, 1.0))
    return s / np.maximum(ext, 1e-6)


def _trimmed(E: np.ndarray, keep: float) -> np.ndarray:
    n = max(1, int(np.ceil(keep * E.shape[-1])))
    return np.partition(E, n - 1, axis=-1)[..., :n].mean(axis=-1)


def _error_table(chains, f_grid, k1_grid, k2, c, r_max):
    E = np.full((len(f_grid), len(k1_grid), len(chains)), np.inf)
    for i, f in enumerate(f_grid):
        for j, k1 in enumerate(k1_grid):
            if kb_is_valid(f, k1, k2, r_max):
                E[i, j] = chain_errors(chains, f, k1, k2, c)
    return E


def fit_lens_valley(chains: np.ndarray, c, r_max: float, f_range=(500.0, 1800.0), k1_range=(-0.35, 0.35),
                    n_f: int = 41, n_k1: int = 57, keep_tau: float = 0.012, keep: float = 0.5, k2: float = 0.0) -> dict:
    """Straightness pins the lens up to a scale (tan(theta) -> s*tan(theta) keeps lines straight),
    so the result is a valley: the best k1 for every focal. Pick the focal with a metric reference
    (rotation vs GPS course, ``lens_on_valley``)."""
    f_grid = np.geomspace(f_range[0], f_range[1], n_f)
    k1_grid = np.linspace(k1_range[0], k1_range[1], n_k1)
    E = _error_table(chains, f_grid, k1_grid, k2, c, r_max)
    finite = np.where(np.isfinite(E), E, np.nan).reshape(-1, len(chains))
    sel = np.nanmin(finite, axis=0) < keep_tau
    if sel.sum() < 20:
        raise ValueError(f"only {int(sel.sum())} chains are straight under any lens in range; need >= 20")
    ch = chains[sel]
    cost = _trimmed(E[..., sel], keep)
    dk = k1_grid[1] - k1_grid[0]
    rows = []
    for i, f in enumerate(f_grid):
        j = int(np.argmin(cost[i]))
        if not np.isfinite(cost[i, j]) or j in (0, len(k1_grid) - 1):
            continue                                   # no interior optimum: outside the valley
        kg = k1_grid[j] + np.linspace(-1.0, 1.0, 41) * dk
        ck = _trimmed(_error_table(ch, np.array([f]), kg, k2, c, r_max)[0], keep)
        b = int(np.argmin(ck))
        rows.append((float(f), float(kg[b]), float(ck[b])))
    if len(rows) < 3:
        raise ValueError("no focal in range has an interior k1 optimum")
    v = np.array(rows)
    best = float(v[:, 2].min())
    return {
        "model": "kannala_brandt", "k2": float(k2), "cx": float(c[0]), "cy": float(c[1]),
        "valley_f": v[:, 0].round(2).tolist(), "valley_k1": v[:, 1].round(5).tolist(), "valley_cost": v[:, 2].round(7).tolist(),
        "cost_min": best, "cost_spread_rel": round(float(v[:, 2].max() / best - 1.0), 4),
        "n_chains": int(len(chains)), "n_chains_used": int(sel.sum()), "keep_tau": keep_tau, "keep": keep,
        "selected": sel,
    }


def lens_on_valley(shape: dict, f: float) -> dict:
    vf, vk = np.asarray(shape["valley_f"]), np.asarray(shape["valley_k1"])
    if not (vf[0] <= f <= vf[-1]):
        raise ValueError(f"focal {f:.1f} outside the fitted valley [{vf[0]:.1f}, {vf[-1]:.1f}]")
    return {"model": "kannala_brandt", "f": float(f), "k1": float(np.interp(f, vf, vk)), "k2": shape.get("k2", 0.0),
            "cx": shape["cx"], "cy": shape["cy"]}


def lens_fov_deg(lens: dict, width: int, height: int) -> dict:
    f, k1, k2 = lens["f"], lens["k1"], lens.get("k2", 0.0)
    cx, cy = lens["cx"], lens["cy"]
    half_w = max(cx, width - 1 - cx)
    half_h = max(cy, height - 1 - cy)
    th = lambda r: float(np.rad2deg(kb_theta(np.array([r]), f, k1, k2)[0]))
    return {"h": round(2 * th(half_w), 1), "v": round(2 * th(half_h), 1), "diag": round(2 * th(np.hypot(half_w, half_h)), 1)}
