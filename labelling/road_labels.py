"""P6: road labels from DINOv2 patch similarity to the driven-path seed.

Per clip: the road-core seed is the central half of the ego footprint at 4-15 m. Its mean DINOv2 patch
feature is compared (cosine) with every patch; the mean is re-estimated once from the patches that pass;
the similarity map is thresholded relative to the seed's own similarities (road / ignore / not road),
smoothed over SLIC superpixels so edges follow the image (in place of a dense CRF), and cut by the
geometric negatives (nothing above the horizon is road; road users, bonnet and invalid pixels stay ignore).
Footprint pixels that fail the road test become ignore in both channels.

  python labelling/road_labels.py val                         # gate on data/p5_val (CPU is fine) -> results/p6.json
  python labelling/road_labels.py features --shard K N        # GPU: similarity maps -> runs/labels_p6/sims
  python labelling/road_labels.py build --shard K N           # CPU: road + demoted ego PNGs -> runs/labels_p6
  python labelling/road_labels.py report                      # label statistics -> results/p6.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from ego_labels import IGNORE, horizon_rows, load_gates, load_label_gates  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GEO = ["runs/p3_geometry_meteor/*_geometry.npz", "runs/p1_geometry_bengaluru/*_geometry.npz"]


def cfg() -> dict:
    return load_gates()["p6_road_labels"]


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def ground_distance(K: np.ndarray, n_up: np.ndarray, h: float, H: int, W: int) -> np.ndarray:
    """Horizontal distance (m) from the camera's foot to where each pixel's ray meets the road plane
    (inf at and above the horizon)."""
    n = np.asarray(n_up, float) / np.linalg.norm(n_up)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T
    d = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d < -1e-6, -h / d, np.inf)
    P = rays * t[..., None]
    out = np.linalg.norm(P + h * n, axis=-1)
    return np.where(np.isfinite(t), out, np.inf)


def below_horizon(hor: np.ndarray, H: int) -> np.ndarray:
    """Pixels below the horizon line (``hor``: its row at each column)."""
    return np.arange(H)[:, None] > np.asarray(hor)[None, :]


def seed_mask(ego: np.ndarray, dist: np.ndarray, rng: tuple[float, float], frac: float) -> np.ndarray:
    """Central ``frac`` of the ego strip, row by row, where the ground is ``rng`` metres away."""
    m = ego & (dist >= rng[0]) & (dist <= rng[1])
    out = np.zeros_like(m)
    for r in np.where(m.any(1))[0]:
        cols = np.where(m[r])[0]
        lo, hi = cols.min(), cols.max()
        cut = (hi - lo) * (1 - frac) / 2
        a, b = int(np.ceil(lo + cut)), int(np.floor(hi - cut))
        out[r, a:b + 1] = m[r, a:b + 1]
    return out


def bonnet_mask(dataset: str, clip: str, c: dict, H: int = 544, W: int = 960) -> tuple[np.ndarray, list]:
    """The car's own bonnet / dashboard as (mask, polygon). METEOR's lies below the cropped rows; every
    Bengaluru drive must have an entry in the config, so an unchecked drive cannot slip through."""
    m = np.zeros((H, W), np.uint8)
    if dataset != "bengaluru":
        return m.astype(bool), []
    drive = clip.split("_")[0]
    if drive not in c["bonnet_polygons"]:
        raise SystemExit(f"no bonnet_polygons entry for Bengaluru drive {drive} (configs/gates.yaml)")
    poly = c["bonnet_polygons"][drive]
    if poly:
        cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    return m.astype(bool), poly


def patch_fraction(mask: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Share of each patch covered by ``mask`` (grid = rows, cols)."""
    return cv2.resize(mask.astype(np.float32), (grid[1], grid[0]), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# features and similarity
# --------------------------------------------------------------------------- #
class Dino:
    """DINOv2 patch features (L2-normalised), one row per patch."""

    def __init__(self, name: str, input_hw: tuple[int, int], device: str | None = None):
        import timm
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = timm.create_model(name, pretrained=True, num_classes=0, img_size=tuple(input_hw))
        self.model.eval().to(self.device)
        if self.device == "cuda":
            self.model.half()
        self.hw = tuple(input_hw)
        self.grid = (input_hw[0] // 14, input_hw[1] // 14)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def __call__(self, frames_bgr: list[np.ndarray]):
        torch = self.torch
        x = np.stack([cv2.cvtColor(cv2.resize(f, (self.hw[1], self.hw[0]), interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB) for f in frames_bgr]).astype(np.float32) / 255.0
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            if self.device == "cuda":
                x = x.half()
            tok = self.model.forward_features(x)[:, self.model.num_prefix_tokens:]
            tok = torch.nn.functional.normalize(tok.float(), dim=-1)
        return tok  # (B, rows*cols, C)


def clip_similarity(feats, seeds, ground, c: dict):
    """Similarity of every patch to the clip's road appearance.

    feats (N, P, C) L2-normalised torch tensor; seeds, ground (N, P) bool tensors (seed patches; patches below
    the horizon and not ignored). Returns (sim (N, P) float numpy, info) or (None, info) when the clip has
    fewer than ``min_seed_patches`` seed patches."""
    import torch
    n_seed = int(seeds.sum())
    info = {"n_seed_patches": n_seed}
    if n_seed < c["min_seed_patches"]:
        return None, info
    m0 = torch.nn.functional.normalize(feats[seeds].mean(0), dim=0)
    sim0 = feats @ m0
    t0 = torch.quantile(sim0[seeds], c["thr_seed_percentile"] / 100.0)
    keep = (sim0 >= t0) & ground
    m1 = torch.nn.functional.normalize(feats[keep | seeds].mean(0), dim=0)  # re-estimated once
    sim = feats @ m1
    t_hi = float(torch.quantile(sim[seeds], c["thr_seed_percentile"] / 100.0))
    info.update({"t_hi": round(t_hi, 4), "t_lo": round(t_hi - c["thr_margin"], 4),
                 "seed_sim_median": round(float(sim[seeds].median()), 4)})
    return sim.cpu().numpy(), info


# --------------------------------------------------------------------------- #
# label image
# --------------------------------------------------------------------------- #
def road_label(sim_grid: np.ndarray, t_hi: float, t_lo: float, frame: np.ndarray, ground: np.ndarray,
               ignore: np.ndarray, c: dict) -> np.ndarray:
    """0 not road / 1 road / 255 ignore. ``sim_grid`` (rows, cols) patch similarities; ``ground`` pixels below
    the horizon; ``ignore`` pixels never labelled (road users, bonnet, invalid, cropped rows)."""
    from skimage.segmentation import slic
    H, W = frame.shape[:2]
    up = cv2.resize(sim_grid.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    seg = slic(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), n_segments=c["slic_segments"],
               compactness=c["slic_compactness"], start_label=0)
    area = np.bincount(seg.ravel())
    mean = np.bincount(seg.ravel(), up.ravel()) / np.maximum(area, 1)
    # a superpixel far above the nominal size (flat or noisy image) would smear one score over a large area:
    # keep the per-pixel similarity there
    s = np.where(area[seg] <= 8 * H * W / c["slic_segments"], mean[seg], up)
    lab = np.full((H, W), IGNORE, np.uint8)
    lab[s >= t_hi] = 1
    lab[s < t_lo] = 0
    lab[~ground] = 0  # geometric negative: nothing above the horizon is road
    lab[ignore] = IGNORE
    return lab


def demote(ego: np.ndarray, road: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Footprint pixels the road test calls not-road become ignore in both channels."""
    bad = (ego == 1) & (road == 0)
    ego, road = ego.copy(), road.copy()
    ego[bad] = IGNORE
    road[bad] = IGNORE
    return ego, road, int(bad.sum())


# --------------------------------------------------------------------------- #
# validation gate (hand labels)
# --------------------------------------------------------------------------- #
def straight_corridor(K: np.ndarray, n_up: np.ndarray, h: float, H: int, W: int, width_m: float) -> np.ndarray:
    """Strip of ``width_m`` straight ahead of the car on the road plane: a seed that uses no hand label."""
    n = np.asarray(n_up, float) / np.linalg.norm(n_up)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T
    d = rays @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d < -1e-6, -h / d, np.nan)
    P = rays * t[..., None]
    fwd = np.array([0.0, 0.0, 1.0]) - n[2] * n
    fwd /= np.linalg.norm(fwd)
    lat = np.cross(n, fwd)
    x = (P + h * n) @ lat
    return np.isfinite(t) & (np.abs(x) <= width_m / 2)


def shoulder_band(road: np.ndarray, ground: np.ndarray, band: tuple[int, int]) -> np.ndarray:
    """Non-road ground ``band`` px outside the hand-labelled road (the leakage proxy)."""
    outside = (~road).astype(np.uint8)
    dist = cv2.distanceTransform(outside, cv2.DIST_L2, 5)
    return (~road) & ground & (dist > band[0]) & (dist <= band[1])


def val_scores(frames_dir: str, seed_kind: str, dino: Dino, c: dict, overlay_dir: str | None = None,
               surface: dict | None = None) -> dict:
    """Road-label quality on the hand-labelled validation frames, with the seed taken from the hand ego
    strip (``hand_ego``, standing in for the auto footprint) or a straight corridor (``corridor``)."""
    from hand_label_p5 import decode
    from p5_testset import scored_mask
    import torch
    log = json.load(open(os.path.join(frames_dir, "hand", "log.json"), encoding="utf-8"))
    width = load_label_gates()["ego_width_m"]
    per = {}
    for name, v in sorted(log.items()):
        if v["status"] != "labelled":
            continue
        z = np.load(os.path.join(frames_dir, name + ".npz"))
        frame = cv2.imread(os.path.join(frames_dir, name + ".jpg"))
        hand = decode(cv2.imread(os.path.join(frames_dir, "hand", name + ".png"), cv2.IMREAD_UNCHANGED))
        H, W = frame.shape[:2]
        K, n_up, h = z["K"], z["n_up"], float(z["h"])
        ground = below_horizon(z["horizon"], H)
        sm = scored_mask(z)
        ignore = ~sm
        dist = ground_distance(K, n_up, h, H, W)
        foot = hand["ego"] if seed_kind == "hand_ego" else straight_corridor(K, n_up, h, H, W, width)
        seed = seed_mask(foot & sm, dist, c["seed_range_m"], c["seed_central_fraction"])
        grid = dino.grid
        f = dino([frame])
        seeds = torch.from_numpy(patch_fraction(seed, grid).ravel() >= c["seed_patch_min_cover"])[None]
        gp = torch.from_numpy((patch_fraction(ground & sm, grid).ravel() >= 0.5))[None]
        sim, info = clip_similarity(f.cpu(), seeds, gp, {**c, "min_seed_patches": 1})
        if sim is None:
            lab = np.where(foot & sm, 1, IGNORE).astype(np.uint8)
        else:
            lab = road_label(sim.reshape(grid), info["t_hi"], info["t_lo"], frame, ground, ignore, c)
        road = hand["road"] & sm
        band = shoulder_band(hand["road"], ground, tuple(c["shoulder_band_px"])) & sm
        r = {"tp": int(((lab == 1) & road).sum()), "fp": int(((lab == 1) & sm & ~hand["road"]).sum()),
             "road": int(road.sum()), "fp_band": int(((lab == 1) & band).sum()), "band": int(band.sum()),
             "ign_road": int(((lab == IGNORE) & road).sum()), "neg_road": int(((lab == 0) & road).sum()),
             "nonroad": int((~hand["road"] & sm & ground).sum()),
             "neg_nonroad": int(((lab == 0) & ~hand["road"] & sm & ground).sum()),
             "foot_tp": int((foot & road).sum()),
             "seed_patches": info["n_seed_patches"], "condition": v["condition"]}
        per[name] = r
        if overlay_dir:
            os.makedirs(overlay_dir, exist_ok=True)
            o = frame.copy()
            o[lab == 1] = (0.55 * o[lab == 1] + 0.45 * np.array([255, 120, 0])).astype(np.uint8)
            o[lab == IGNORE] = (0.6 * o[lab == IGNORE]).astype(np.uint8)
            edge = cv2.morphologyEx(hand["road"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            o[edge] = (0, 255, 255)
            o[seed] = (0, 255, 0)
            cv2.imwrite(os.path.join(overlay_dir, f"{seed_kind}_{name}.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 85])

    def summary(rows: dict) -> dict:
        s = {k: sum(r[k] for r in rows.values()) for k in ("tp", "fp", "road", "fp_band", "band", "ign_road", "foot_tp",
                                                  "neg_road", "nonroad", "neg_nonroad")}
        return {"frames": len(rows),
                "precision": round(s["tp"] / max(s["tp"] + s["fp"], 1), 4),
                "recall": round(s["tp"] / max(s["road"], 1), 4),
                "footprint_only_recall": round(s["foot_tp"] / max(s["road"], 1), 4),
                "road_marked_ignore": round(s["ign_road"] / max(s["road"], 1), 4),
                "road_marked_not_road": round(s["neg_road"] / max(s["road"], 1), 4),
                "not_road_kept": round(s["neg_nonroad"] / max(s["nonroad"], 1), 4),
                "shoulder_leakage": round(s["fp_band"] / max(s["band"], 1), 4)}
    out = {"seed": seed_kind, **summary(per),
           "by_condition": {cnd: summary({k: r for k, r in per.items() if r["condition"] == cnd})
                            for cnd in sorted({r["condition"] for r in per.values()})}}
    if surface:
        unp = {k: r for k, r in per.items() if surface.get(k) == "unpaved"}
        out["unpaved"] = summary(unp) if unp else {"frames": 0}
    prec = {k: (r["tp"] / (r["tp"] + r["fp"]) if r["tp"] + r["fp"] else None) for k, r in per.items()}
    out["frames_without_road_pred"] = sorted(k for k, v in prec.items() if v is None)
    out["lowest_precision_frames"] = {k: {"precision": round(v, 3), "road_pred_px": per[k]["tp"] + per[k]["fp"]}
                                      for k, v in sorted(((k, v) for k, v in prec.items() if v is not None),
                                                         key=lambda x: x[1])[:5]}
    return out


def cmd_val(a) -> None:
    c = cfg()
    dino = Dino(c["model"], c["input_hw"], a.device)
    surface = {}
    if os.path.exists(a.surface):
        with open(a.surface, encoding="utf-8-sig") as fh:
            surface = {r["name"]: r["surface"].strip() for r in csv.DictReader(fh)}
    res = {k: val_scores(a.frames, k, dino, c, a.overlays, surface) for k in ("hand_ego", "corridor")}
    g = res["hand_ego"]
    res["gate"] = {
        "precision": {"value": g["precision"], "min": c["min_precision"],
                      "result": "PASS" if g["precision"] >= c["min_precision"] else "FAIL"},
        "shoulder_leakage": {"value": g["shoulder_leakage"], "max": c["max_shoulder_leakage"],
                             "result": "PASS" if g["shoulder_leakage"] < c["max_shoulder_leakage"] else "FAIL"},
        "recall_vs_footprint": {"recall": g["recall"], "footprint_only": g["footprint_only_recall"],
                                "result": "PASS" if g["recall"] >= g["footprint_only_recall"] + 0.10 else "FAIL"},
        "road_marked_not_road": {"value": g["road_marked_not_road"], "max": c["max_road_marked_not_road"],
                                 "result": "PASS" if g["road_marked_not_road"] <= c["max_road_marked_not_road"] else "FAIL"},
        "not_road_kept": {"value": g["not_road_kept"], "min": c["min_not_road_kept"],
                          "result": "PASS" if g["not_road_kept"] >= c["min_not_road_kept"] else "FAIL"},
        "unpaved_recall": {"value": g["unpaved"]["recall"], "frames": g["unpaved"]["frames"], "result": "REPORTED"}
        if g.get("unpaved", {}).get("frames") else {"value": None, "frames": 0, "result": "NA"},
        "measured_on": f"{os.path.relpath(a.frames, ROOT)} ({g['frames']} frames); seed from the hand ego strip"}
    from p4_labels import update_results
    update_results(a.results, {"val_gate": res})
    print(json.dumps(res, indent=1))


# --------------------------------------------------------------------------- #
# training set: features (GPU), build (CPU), report
# --------------------------------------------------------------------------- #
def read_manifest(path: str) -> dict[str, list[dict]]:
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["clip"]), []).append(r)
    return by


def geometry_index(patterns: list[str]) -> dict[tuple[str, str], str]:
    out = {}
    for p in patterns:
        for f in glob.glob(p):
            z = np.load(f, allow_pickle=False)
            ds = str(z["dataset"])
            clip = os.path.basename(f).replace("_geometry.npz", "").replace(f"{ds}_", "", 1)
            out[(ds, clip)] = f
    return out


def clip_planes(rows: list[dict], bonnet: np.ndarray, K: np.ndarray, n_up: np.ndarray, H: int = 544, W: int = 960) -> dict:
    """Below-horizon mask and ground distance per camera height (one height per clip in practice)."""
    ground = below_horizon(horizon_rows(n_up, K, W), H)
    return {"ground": ground, "bonnet": bonnet, "dist": {h: ground_distance(K, n_up, h, H, W) for h in {float(r["height_m"]) for r in rows}}}


def frame_inputs(out: str, r: dict, planes: dict, c: dict):
    """Image, P4 ego label, below-horizon mask, ignore mask and seed for one manifest row."""
    frame = cv2.imread(os.path.join(out, "images", r["name"] + ".jpg"))
    ego = cv2.imread(os.path.join(out, "labels", r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
    ego[planes["bonnet"]] = IGNORE
    seed = seed_mask(ego == 1, planes["dist"][float(r["height_m"])], c["seed_range_m"], c["seed_central_fraction"])
    return frame, ego, planes["ground"], ego == IGNORE, seed


def cmd_features(a) -> None:
    import torch
    c = cfg()
    dino = Dino(c["model"], c["input_hw"], a.device)
    clips = sorted(read_manifest(os.path.join(a.labels, "manifest.csv")).items())
    geo = geometry_index(a.geometry)
    os.makedirs(os.path.join(a.out, "sims"), exist_ok=True)
    k, n = a.shard
    mine = [x for j, x in enumerate(clips) if j % n == k]
    for j, ((ds, clip), rows) in enumerate(mine, 1):
        dst = os.path.join(a.out, "sims", f"{ds}_{clip}.npz")
        bonnet, poly = bonnet_mask(ds, clip, c)
        if os.path.exists(dst) and json.loads(str(np.load(dst, allow_pickle=False)["info"])).get("bonnet", []) == poly:
            continue
        z = np.load(geo[(ds, clip)], allow_pickle=False)
        planes = clip_planes(rows, bonnet, z["K_virtual"], z["n_mount"])
        feats, seeds, ground = [], [], []
        for b in range(0, len(rows), c["batch"]):
            batch = rows[b:b + c["batch"]]
            ins = [frame_inputs(a.labels, r, planes, c) for r in batch]
            feats.append(dino([x[0] for x in ins]).half())
            seeds += [patch_fraction(x[4], dino.grid).ravel() >= c["seed_patch_min_cover"] for x in ins]
            ground += [patch_fraction(x[2] & ~x[3], dino.grid).ravel() >= 0.5 for x in ins]
        f = torch.cat(feats).float()
        sim, info = clip_similarity(f, torch.from_numpy(np.stack(seeds)).to(f.device),
                                    torch.from_numpy(np.stack(ground)).to(f.device), c)
        info.update({"clip": clip, "dataset": ds, "frames": len(rows), "bonnet": poly})
        np.savez_compressed(dst + ".part.npz", names=np.array([r["name"] for r in rows]),
                            sim=(np.zeros((0,), np.float16) if sim is None else
                                 sim.reshape(len(rows), *dino.grid).astype(np.float16)),
                            info=json.dumps(info))
        os.replace(dst + ".part.npz", dst)
        print(f"[{j}/{len(mine)}] {ds}_{clip}: {len(rows)} frames, {info['n_seed_patches']} seed patches"
              + ("" if sim is not None else " -> footprint-only (too few seed patches)"), flush=True)


def cmd_build(a) -> None:
    c = cfg()
    clips = read_manifest(os.path.join(a.labels, "manifest.csv"))
    geo = geometry_index(a.geometry)
    for sub in ("road", "ego", "clips"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    k, n = a.shard
    sims = sorted(f for f in glob.glob(os.path.join(a.out, "sims", "*.npz")) if not f.endswith(".part.npz"))
    if len(sims) != len(clips):
        raise SystemExit(f"{len(sims)} similarity maps for {len(clips)} clips in the manifest; run `features` first")
    mine = [s for j, s in enumerate(sims) if j % n == k]
    for j, s in enumerate(mine, 1):
        zz = np.load(s, allow_pickle=False)
        info = json.loads(str(zz["info"]))
        done = os.path.join(a.out, "clips", f"{info['dataset']}_{info['clip']}.json")
        bonnet, poly = bonnet_mask(info["dataset"], info["clip"], c)
        if info.get("bonnet", []) != poly:
            raise SystemExit(f"{s}: similarity map made with another bonnet mask; run `features` again")
        if "t_hi" in info:
            info["t_lo"] = round(info["t_hi"] - c["thr_margin"], 4)  # the margin is applied here, not in `features`
        made_with = {"thr_margin": c["thr_margin"], "bonnet": poly}
        if os.path.exists(done):
            with open(done, encoding="utf-8") as fh:
                old = json.load(fh)
            if all(old.get(x) == v for x, v in made_with.items()):
                continue
        rows = {r["name"]: r for r in clips[(info["dataset"], info["clip"])]}
        z = np.load(geo[(info["dataset"], info["clip"])], allow_pickle=False)
        planes = clip_planes(list(rows.values()), bonnet, z["K_virtual"], z["n_mount"])
        st = {"frames": 0, "road_px": 0, "ignore_px": 0, "ego_px_before": 0, "ego_px_demoted": 0,
              "footprint_only": zz["sim"].size == 0}
        for i, name in enumerate(zz["names"]):
            frame, ego, ground, ignore, _ = frame_inputs(a.labels, rows[str(name)], planes, c)
            if st["footprint_only"]:
                road = np.where(ego == 1, 1, IGNORE).astype(np.uint8)
                road[~ground] = 0
                road[ignore] = IGNORE
            else:
                road = road_label(zz["sim"][i].astype(np.float32), info["t_hi"], info["t_lo"], frame, ground,
                                  ignore, c)
            st["ego_px_before"] += int((ego == 1).sum())
            ego2, road, nd = demote(ego, road)
            st["frames"] += 1
            st["road_px"] += int((road == 1).sum())
            st["ignore_px"] += int((road == IGNORE).sum())
            st["ego_px_demoted"] += nd
            for sub, img in (("road", road), ("ego", ego2)):
                if not cv2.imwrite(os.path.join(a.out, sub, f"{name}.png"), img):
                    raise SystemExit(f"could not write {sub}/{name}.png (disk full?)")
        with open(done + ".part", "w", encoding="utf-8") as fh:
            json.dump({**info, **made_with, **st}, fh, indent=1)
        os.replace(done + ".part", done)
        print(f"[{j}/{len(mine)}] {info['dataset']}_{info['clip']}: {st['frames']} frames", flush=True)


def cmd_report(a) -> None:
    stats = [json.load(open(f, encoding="utf-8")) for f in glob.glob(os.path.join(a.out, "clips", "*.json"))]
    if not stats:
        raise SystemExit("no built clips")
    stale = [s["clip"] for s in stats if s.get("thr_margin") != cfg()["thr_margin"]]
    if stale:
        raise SystemExit(f"{len(stats) - len(stale)} clips built, {len(stale)} still carry labels from older settings")
    tot = {k: sum(s[k] for s in stats) for k in ("frames", "road_px", "ignore_px", "ego_px_before", "ego_px_demoted")}
    px = tot["frames"] * 544 * 960
    rep = {"clips": len(stats), "frames": tot["frames"],
           "footprint_only_clips": sorted(f"{s['dataset']}_{s['clip']}" for s in stats if s["footprint_only"]),
           "clips_without_road": sorted(f"{s['dataset']}_{s['clip']}" for s in stats if s["road_px"] == 0),
           "thr_margin": cfg()["thr_margin"],
           "road_share_of_pixels": round(tot["road_px"] / px, 4),
           "ignore_share_of_pixels": round(tot["ignore_px"] / px, 4),
           "ego_px_demoted_share": round(tot["ego_px_demoted"] / max(tot["ego_px_before"], 1), 4)}
    from p4_labels import update_results
    update_results(a.results, {"train_labels": rep})
    print(json.dumps(rep, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("val")
    v.add_argument("--frames", default=os.path.join(ROOT, "data", "p5_val"))
    v.add_argument("--surface", default=os.path.join(ROOT, "results", "p6_val_surface.csv"))
    v.add_argument("--overlays", default=os.path.join(ROOT, "runs", "p6", "val"))
    v.add_argument("--results", default=os.path.join(ROOT, "results", "p6.json"))
    v.add_argument("--device", default=None)
    for name in ("features", "build"):
        p = sub.add_parser(name)
        p.add_argument("--labels", default="runs/labels_p4")
        p.add_argument("--out", default="runs/labels_p6")
        p.add_argument("--geometry", nargs="+", default=GEO)
        p.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("K", "N"))
        if name == "features":
            p.add_argument("--device", default=None)
    r = sub.add_parser("report")
    r.add_argument("--out", default="runs/labels_p6")
    r.add_argument("--results", default=os.path.join(ROOT, "results", "p6.json"))
    a = ap.parse_args()
    {"val": cmd_val, "features": cmd_features, "build": cmd_build, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
