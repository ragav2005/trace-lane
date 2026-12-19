"""P8 version C labels: a linear classifier on DINOv2 patch features fills road pixels that P6 left undecided.

P6 asks "how similar is this patch to the driven path"; a dirt shoulder is similar enough to stay undecided. The
classifier also learns from P6's confident not-road patches, over all drives. It is trained on P6's automatic labels of
the training frames only: no hand label is used, the validation frames only check the result.

  python labelling/road_probe.py fit      # GPU: classifier -> runs/labels_p8c/probe.npz
  python labelling/road_probe.py check    # label quality on the 50 validation frames -> results/p8.json; stops on FAIL
  python labelling/road_probe.py build    # GPU: filled road labels -> runs/labels_p8c/road (can be restarted)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import road_labels as L  # noqa: E402

sys.path[:0] = [os.path.join(L.ROOT, d) for d in ("training", "eval")]
from p8_data import epoch_sample, frame_list, read_csv  # noqa: E402
from train_p1 import above_horizon  # noqa: E402

IGNORE = L.IGNORE


def confident_patches(road: np.ndarray, ground: np.ndarray, grid: tuple[int, int], cover: float) -> tuple[np.ndarray, np.ndarray]:
    """Patches almost fully labelled road / not road, below the horizon (sky would be an easy, useless negative)."""
    g = L.patch_fraction(ground, grid).ravel() > 0.5
    return tuple((L.patch_fraction(road == v, grid).ravel() > cover) & g for v in (1, 0))


class Ridge:
    """Least squares to +1 (road) / -1 (not road), both classes weighing the same; fed batch by batch."""

    def __init__(self, dim: int):
        self.A, self.b, self.n = np.zeros((2, dim + 1, dim + 1)), np.zeros((2, dim + 1)), np.zeros(2, int)

    def add(self, x: np.ndarray, cls: int) -> None:
        x = np.c_[x, np.ones(len(x))].astype(np.float64)
        self.A[cls] += x.T @ x
        self.b[cls] += (1 if cls == 0 else -1) * x.sum(0)
        self.n[cls] += len(x)

    def solve(self, lam: float) -> np.ndarray:
        if self.n.min() == 0:
            raise SystemExit(f"no patches of one class: {self.n}")
        A = sum(self.A[k] / (2 * self.n[k]) for k in (0, 1))
        return np.linalg.solve(A + lam * np.eye(len(A)), sum(self.b[k] / (2 * self.n[k]) for k in (0, 1)))


def score_map(tokens: np.ndarray, w: np.ndarray, grid: tuple[int, int], hw: tuple[int, int]) -> np.ndarray:
    s = (tokens @ w[:-1] + w[-1]).reshape(grid).astype(np.float32)
    return cv2.resize(s, (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR)


def fill(road: np.ndarray, usable: np.ndarray, score: np.ndarray, hi: float, lo: float) -> np.ndarray:
    """Only undecided pixels of ordinary image change; a frame without any road label stays as it is."""
    out = road.copy()
    if (road == 1).any():
        free = (road == IGNORE) & usable
        out[free & (score >= hi)] = 1
        out[free & (score <= lo)] = 0
    return out


def loader(names: list[str], a, hw: tuple[int, int], batch: int):
    from torch.utils.data import DataLoader, Dataset

    class Frames(Dataset):
        def __len__(self):
            return len(names)

        def __getitem__(self, k):
            img = cv2.imread(os.path.join(a.images, names[k] + ".jpg"))
            lab = [cv2.imread(os.path.join(d, names[k] + ".png"), cv2.IMREAD_UNCHANGED) for d in (a.ego, a.road)]
            return names[k], cv2.resize(img, (hw[1], hw[0]), interpolation=cv2.INTER_AREA), *lab
    return DataLoader(Frames(), batch_size=batch, num_workers=a.workers, collate_fn=lambda x: list(zip(*x)))


def cmd_fit(a, c: dict, g: dict) -> None:
    if os.path.exists(os.path.join(a.out, "probe.npz")):
        print("classifier exists: kept")  # a refit would differ slightly and invalidate labels already built
        return
    p6 = L.cfg()
    rows = frame_list(a.manifest, a.conditions, a.ego_exclude)
    names = [rows[i]["name"] for i in epoch_sample(rows, g["group_share"], a.frames or c["fit_frames"], g["seed"], 0)]
    hor = {r["name"]: (float(r["hor_row_left"]), float(r["hor_row_right"])) for r in read_csv(a.manifest)}
    dino, r, t0, done = L.Dino(p6["model"], p6["input_hw"]), None, time.time(), 0
    for ns, imgs, _, roads in loader(names, a, dino.hw, p6["batch"]):
        tok = dino(list(imgs)).cpu().numpy()
        r = r or Ridge(tok.shape[2])
        for n, f, road in zip(ns, tok, roads):
            for cls, m in enumerate(confident_patches(road, ~above_horizon(road.shape, *hor[n]), dino.grid, c["patch_min_cover"])):
                r.add(f[m], cls)
        done += len(ns)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, "probe.npz"), w=r.solve(c["ridge"]), patches=r.n, frames=len(names))
    rate = done / (time.time() - t0)
    print(f"{done} frames, {r.n[0]} road and {r.n[1]} not-road patches; {rate:.1f} frames/s, "
          f"so the build takes roughly {len(rows) / rate / 60:.0f} min")


def cmd_check(a, c: dict, g: dict) -> None:
    import torch
    import p8_eval as V
    from ego_labels import load_label_gates
    from p4_labels import update_results
    p6, w = L.cfg(), np.load(os.path.join(a.out, "probe.npz"))["w"]
    dino, width = L.Dino(p6["model"], p6["input_hw"]), load_label_gates()["ego_width_m"]
    t = {"p6": np.zeros(6), "filled": np.zeros(6)}
    for n, _, img, _, hand, ok, _ in V.val_frames(a.val):
        z = np.load(os.path.join(a.val, n + ".npz"))
        geo, (H, W) = (z["K"], z["n_up"], float(z["h"])), hand.shape
        ground, f = L.below_horizon(z["horizon"], H), dino([img])
        foot = L.straight_corridor(*geo, H, W, width) & ok  # the seed uses no hand label
        seed = L.seed_mask(foot, L.ground_distance(*geo, H, W), p6["seed_range_m"], p6["seed_central_fraction"])
        sd, gp = (torch.from_numpy(L.patch_fraction(m, dino.grid).ravel() >= 0.5)[None].to(f.device) for m in (seed, ground & ok))
        sim, info = L.clip_similarity(f, sd, gp, {**p6, "min_seed_patches": 1})
        lab = (np.where(foot, 1, IGNORE).astype(np.uint8) if sim is None else
               L.road_label(sim.reshape(dino.grid), info["t_hi"], info["t_lo"], img, ground, ~ok, p6))
        new = fill(lab, ok & ground, score_map(f[0].cpu().numpy(), w, dino.grid, (H, W)), c["road_min_score"], c["not_road_max_score"])
        m = ok & ground
        for k, o in (("p6", lab), ("filled", new)):
            t[k] += [((o == 1) & hand & m).sum(), ((o == 1) & m).sum(), (hand & m).sum(), ((o == 0) & hand & m).sum(),
                     ((o == 0) & ~hand & m).sum(), (~hand & m).sum()]
    res = {k: {"precision": round(v[0] / max(v[1], 1), 4), "recall": round(v[0] / max(v[2], 1), 4),
               "road_marked_not_road": round(v[3] / max(v[2], 1), 4), "not_road_kept": round(v[4] / max(v[5], 1), 4)}
           for k, v in t.items()}
    q = res["filled"]
    good = (q["precision"] >= c["min_precision"] and q["recall"] >= c["min_recall"]
            and q["road_marked_not_road"] <= c["max_road_marked_not_road"])
    res["result"] = "PASS" if good else "FAIL"
    update_results(a.results, {"labels_c": res})
    print(json.dumps(res, indent=1))
    if not good:
        raise SystemExit("version C labels fail their check: do not build or train")


def cmd_build(a, c: dict, g: dict) -> None:
    p6, path = L.cfg(), os.path.join(a.out, "probe.npz")
    with open(path, "rb") as fh:
        made = {"probe_sha256": hashlib.sha256(fh.read()).hexdigest(), "hi": c["road_min_score"], "lo": c["not_road_max_score"]}
    w, out, stamp = np.load(path)["w"], os.path.join(a.out, "road"), os.path.join(a.out, "made_with.json")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(stamp):
        with open(stamp, encoding="utf-8") as fh:
            if json.load(fh) != made:
                raise SystemExit(f"{a.out} was built with another classifier or limits: use another --out")
    else:
        with open(stamp, "w", encoding="utf-8") as fh:
            json.dump(made, fh, indent=1)
    names = [r["name"] for r in read_csv(a.manifest)]

    def missing() -> list[str]:  # a VM that stops suddenly leaves empty files behind: they count as missing
        size = {e.name: e.stat().st_size for e in os.scandir(out)}
        return [n for n in names if not size.get(n + ".png")]
    todo = missing()
    dino, t0, done = L.Dino(p6["model"], p6["input_hw"]), time.time(), 0

    def write(item) -> None:
        n, f, ego, road = item
        ok, buf = cv2.imencode(".png", fill(road, ego != IGNORE, score_map(f, w, dino.grid, road.shape), made["hi"], made["lo"]))
        if not ok:
            raise SystemExit(f"could not encode {n}")
        with open(os.path.join(out, n + ".part"), "wb") as fh:
            fh.write(buf.tobytes())
            fh.flush()
            os.fsync(fh.fileno())  # on disk before it gets its final name
        os.replace(os.path.join(out, n + ".part"), os.path.join(out, n + ".png"))
    with ThreadPoolExecutor(4) as pool:
        for ns, imgs, egos, roads in loader(todo, a, dino.hw, p6["batch"]):
            list(pool.map(write, zip(ns, dino(list(imgs)).cpu().numpy(), egos, roads)))
            done += len(ns)
            if done % 1600 < len(ns) or done == len(todo):
                print(f"[{done}/{len(todo)}] {done / (time.time() - t0):.1f} frames/s", flush=True)
    if missing():
        raise SystemExit(f"{len(missing())} labels are missing or empty: run build again")
    sample = names[:: max(1, len(names) // 1000)]
    share = np.mean([[(cv2.imread(os.path.join(d, n + ".png"), cv2.IMREAD_UNCHANGED) == v).mean()
                      for d in (a.road, out) for v in (1, 0, IGNORE)] for n in sample], 0).round(3)
    print(f"{len(names)} frames; road / not road / ignore before {share[:3]} after {share[3:]}")


def main() -> None:
    at = lambda *p: os.path.join(L.ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "check", "build"])
    ap.add_argument("--out", default=at("runs", "labels_p8c"))
    ap.add_argument("--images", default=at("runs", "labels_p4", "images"))
    ap.add_argument("--ego", default=at("runs", "labels_p6", "ego"))
    ap.add_argument("--road", default=at("runs", "labels_p6", "road"))
    ap.add_argument("--manifest", default=at("runs", "labels_p4", "manifest.csv"))
    ap.add_argument("--conditions", default=at("results", "clip_conditions.csv"))
    ap.add_argument("--ego-exclude", default=at("results", "p6_ego_exclude.csv"))
    ap.add_argument("--val", default=at("data", "p5_val"))
    ap.add_argument("--results", default=at("results", "p8.json"))
    ap.add_argument("--frames", type=int, default=None, help="fit: number of frames (default: configs/gates.yaml)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    g = L.load_gates()["p8_ego_road"]
    {"fit": cmd_fit, "check": cmd_check, "build": cmd_build}[a.cmd](a, g["version_c"], g)


if __name__ == "__main__":
    main()
