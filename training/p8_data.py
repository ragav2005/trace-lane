"""P8 / P9 training set: ego + road auto-labels (P4 / P6) as one frame list, balanced per epoch, with the unusable labels
left out of their own channel only.

  * A frame without any ego pixel, or on the list of broken ego strips (results/p6_ego_exclude.csv), gives no ego
    loss; a frame without any road pixel gives no road loss. An empty label there means "unknown", not "none".
  * Each epoch draws a fixed number of frames per condition group (clip tags: day / night / dusk). Within a
    group a clip's share grows with the square root of its frame count, and its frames are spread over the clip with
    a random offset, because neighbouring frames (0.2 s apart) are almost the same picture.
"""
from __future__ import annotations

import csv
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "labelling"))
from opposite_layout import lane_margin, layout_flags, opposite_label  # noqa: E402
from p1_model import to_tensor
from train_p1 import IGNORE, above_horizon, augment


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def frame_list(manifest: str, conditions: str, ego_exclude: str, layout: str | None = None, c: dict | None = None) -> list[dict]:
    """Rows: name, clip, group, ego_ok. With the road layout tags and their settings ``c`` (p9_layout) also layout,
    opposite (flags for the opposite-lane label), margin, horizon and the clip's weight in the epoch draw."""
    tags = {(r["dataset"], r["clip"]): r["condition"] for r in read_csv(conditions)}
    bad = {r["name"] for r in read_csv(ego_exclude)}
    rows = read_csv(manifest)
    missing = {(r["dataset"], r["clip"]) for r in rows} - set(tags)
    if missing:
        raise SystemExit(f"{len(missing)} clips without a condition tag: {sorted(missing)[:3]}")
    if bad - {r["name"] for r in rows}:
        raise SystemExit("the ego exclusion list names frames that are not in the manifest")
    out = [{"name": r["name"], "clip": f"{r['dataset']}_{r['clip']}",
             "group": f"{r['dataset']}_{tags[(r['dataset'], r['clip'])]}", "ego_ok": r["name"] not in bad} for r in rows]
    if layout:
        margin = lane_margin(c)  # reads the settings file: once, not per frame
        lay = {(r["dataset"], r["clip"]): r["layout"] for r in read_csv(layout)}
        for r, o in zip(rows, out):
            k = (r["dataset"], r["clip"])
            if k not in lay:
                raise SystemExit(f"clip without a layout tag: {k}")
            boost = r["dataset"] == "meteor" and lay[k] in c["positive_layouts"]
            o.update(layout=lay[k], opposite=layout_flags(lay[k], tags[k], c), margin=margin,
                     horizon=(float(r["hor_row_left"]), float(r["hor_row_right"])), weight=c["meteor_two_way_weight"] if boost else 1)
    return out


def allocate(n: int, weights: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Split ``n`` by ``weights`` into whole numbers, none above ``cap`` (largest remainders get the rest)."""
    if n > cap.sum():
        raise SystemExit(f"{n} frames asked from a group of {cap.sum()}")
    out = np.zeros(len(weights), int)
    while out.sum() < n:
        free = out < cap
        want = (n - out.sum()) * weights * free / (weights * free).sum()
        add = np.minimum(np.floor(want).astype(int), cap - out)
        if add.sum() == 0:
            order = np.argsort(-(want * free))[: n - out.sum()]
            add[order[free[order]]] = 1
        out += add
    return out


def epoch_sample(rows: list[dict], share: dict[str, float], n: int, seed: int, epoch: int) -> list[int]:
    """Row indices of one epoch, shuffled. Depends only on the seed and the epoch."""
    if abs(sum(share.values()) - 1) > 1e-6 or {r["group"] for r in rows} != set(share):
        raise SystemExit(f"group_share {share} does not match the groups {sorted({r['group'] for r in rows})}")
    rng = np.random.default_rng([seed, epoch])
    by: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        by[r["group"]][r["clip"]].append(i)
    groups = sorted(share)
    quota = allocate(n, np.array([share[g] for g in groups]), np.array([sum(map(len, by[g].values())) for g in groups]))
    out: list[int] = []
    for g, q in zip(groups, quota):
        clips = [by[g][c] for c in sorted(by[g])]
        size = np.array([len(c) for c in clips])
        weight = np.array([rows[c[0]].get("weight", 1) for c in clips])
        for idx, k in zip(clips, allocate(int(q), np.sqrt(size) * weight, size)):
            if k:
                step, off = len(idx) / k, rng.random()  # one offset per clip: step >= 1, so no frame comes twice
                out += [idx[int((j + off) * step)] for j in range(k)]
    rng.shuffle(out)
    return out


def pack(*labels: np.ndarray) -> np.ndarray:
    """All labels in one image (so one warp moves them): base-3 digits with ignore = 2; 255 = all ignored."""
    return sum(3 ** i * np.where(x == IGNORE, 2, x).astype(np.uint8) for i, x in enumerate(labels)).astype(np.uint8)


def unpack(code: np.ndarray, n: int = 2) -> tuple[np.ndarray, ...]:
    digits = [code // 3 ** i % 3 for i in range(n)]
    return tuple(np.where((code == IGNORE) | (d == 2), IGNORE, d).astype(np.uint8) for d in digits)


def boundary_target(ego: np.ndarray, road: np.ndarray, width: int = 4) -> np.ndarray:
    """1 where class 0 meets class 1 (ego or road edge), 0 elsewhere, 255 where a labelled area meets an ignored one:
    the road labels stop at block-shaped undecided areas, and those borders are not real edges."""
    k = np.ones((width, width), np.uint8)
    edge, unknown = np.zeros(ego.shape, bool), np.zeros(ego.shape, bool)
    for lab in (ego, road):
        near = [cv2.dilate((lab == v).astype(np.uint8), k) > 0 for v in (0, 1, IGNORE)]
        edge |= near[0] & near[1] & (lab != IGNORE)
        unknown |= (near[2] & near[1]) | (lab == IGNORE)
    out = np.zeros(ego.shape, np.float32)
    out[unknown] = IGNORE
    out[edge] = 1
    return out


class EgoRoad(Dataset):
    """Items: image, label (C, H, W) int64 [ego, road, and opposite lane if the rows have layout tags], boundary target."""

    def __init__(self, images: str, ego: str, road: str, rows: list[dict], size: tuple[int, int], seed: int):
        self.images, self.ego, self.road, self.rows, self.size, self.seed = images, ego, road, rows, size, seed
        self.epoch, self.index = 0, list(range(len(rows)))

    def __len__(self) -> int:
        return len(self.index)

    def labels(self, r: dict) -> tuple[np.ndarray, ...]:
        ego = cv2.imread(os.path.join(self.ego, r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
        road = cv2.imread(os.path.join(self.road, r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
        if not r["ego_ok"] or not (ego == 1).any():
            ego = np.full_like(ego, IGNORE)
        if not (road == 1).any():
            road = np.full_like(road, IGNORE)
        if "layout" not in r:
            return ego, road
        if r["opposite"] is None:
            return ego, road, np.full_like(ego, IGNORE)
        return ego, road, opposite_label(ego, road, above_horizon(ego.shape, *r["horizon"]), *r["opposite"], r["margin"])

    def __getitem__(self, k: int):
        r = self.rows[self.index[k]]
        img = cv2.imread(os.path.join(self.images, r["name"] + ".jpg"))
        labels = self.labels(r)
        img, code = augment(img, pack(*labels), random.Random(self.seed * 1_000_003 + self.epoch * 100_003 + k))
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_LINEAR)
        out = unpack(cv2.resize(code, self.size, interpolation=cv2.INTER_NEAREST), len(labels))
        return to_tensor(img), torch.from_numpy(np.stack(out).astype(np.int64)), torch.from_numpy(boundary_target(*out[:2]))
