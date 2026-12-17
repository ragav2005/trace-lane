"""P7: IDD Segmentation (Part I) -> the 960 x 544 virtual camera, as road labels.

  python labelling/idd_prep.py check     # image / annotation counts per split (expected 6,993 train, 981 val)
  python labelling/idd_prep.py calib     # GPU: focal length per image size (GeoCalib, pinhole, pooled over drives)
  python labelling/idd_prep.py build     # CPU: remapped images + label PNGs + manifest.csv; resumes
  python labelling/idd_prep.py sheet     # sheet.jpg: random remapped frames with the labels drawn

Label PNG values: 0 other, 1 road, 2 drivable fallback or parking, 3 road user, 255 ignore (unlabelled, own
vehicle, outside the source image). The headline row uses "road" against everything else; 2 is ignored in the
sensitivity row and 3 in the extra row (road users are ignored in our own labels).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import random
from collections import defaultdict
from multiprocessing import Pool

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from camera_norm import build_pinhole_remap

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IGNORE = 255
EXPECTED = {"train": 6993, "val": 981}
FALLBACK = {"parking", "drivable fallback"}
USERS = {"person", "animal", "rider", "motorcycle", "bicycle", "autorickshaw", "car", "truck", "bus", "caravan",
         "trailer", "train", "vehicle fallback", "license plate"}
VOID = {"unlabeled", "ego vehicle", "rectification border", "out of roi"}
OTHER = {"sidewalk", "rail track", "non-drivable fallback", "curb", "wall", "fence", "guard rail", "billboard",
         "traffic sign", "traffic light", "pole", "polegroup", "obs-str-bar-fallback", "building", "bridge", "tunnel",
         "vegetation", "sky", "fallback background"}


def gates() -> dict:
    with open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def code(label: str) -> int:
    """Label PNG value of an IDD class name. An unknown name stops the run."""
    known = USERS | FALLBACK | VOID | OTHER | {"road"}
    if label not in known and label.endswith("group"):  # "cargroup" etc., as in the official tools
        label = label[:-len("group")]
    if label == "road":
        return 1
    if label in FALLBACK:
        return 2
    if label in USERS:
        return 3
    if label in VOID:
        return IGNORE
    if label in OTHER:
        return 0
    raise ValueError(f"unknown IDD class {label!r}")


def draw_labels(ann: dict) -> np.ndarray:
    """Polygons drawn in file order, later over earlier, as in the official createLabels.py."""
    im = Image.new("L", (int(ann["imgWidth"]), int(ann["imgHeight"])), IGNORE)
    d = ImageDraw.Draw(im)
    for o in ann["objects"]:
        if o.get("deleted") or len(o["polygon"]) < 3:
            continue
        d.polygon([tuple(p) for p in o["polygon"]], fill=code(o["label"]))
    return np.array(im)


def index(root: str) -> list[dict]:
    """One row per annotated image: split, drive, name, image, ann."""
    rows = []
    for split in EXPECTED:
        for ann in sorted(glob.glob(os.path.join(root, "gtFine", split, "*", "*_gtFine_polygons.json"))):
            drive = os.path.basename(os.path.dirname(ann))
            stem = os.path.basename(ann)[:-len("_gtFine_polygons.json")]
            base = os.path.join(root, "leftImg8bit", split, drive, stem + "_leftImg8bit")
            img = next((base + e for e in (".png", ".jpg") if os.path.exists(base + e)), None)
            rows.append({"split": split, "drive": drive, "name": f"{split}_{drive}_{stem}", "image": img, "ann": ann})
    return rows


def checked_index(root: str) -> list[dict]:
    rows = index(root)
    missing = [r["ann"] for r in rows if r["image"] is None]
    if not rows or missing:
        raise SystemExit(f"{root}: {len(rows)} annotations, {len(missing)} without an image {missing[:3]}")
    both = {r["drive"] for r in rows if r["split"] == "train"} & {r["drive"] for r in rows if r["split"] == "val"}
    if both:
        raise SystemExit(f"drives in both train and val: {sorted(both)[:5]}")
    return rows


def cmd_check(a) -> None:
    rows = checked_index(a.root)
    for s, n in EXPECTED.items():
        sub = [r for r in rows if r["split"] == s]
        print(f"{s}: {len(sub)} images (expected {n}), {len({r['drive'] for r in sub})} drives"
              + ("" if len(sub) == n else "  <-- DIFFERENT"))


def camera_groups(rows: list[dict]) -> dict[str, list[dict]]:
    """Images that share a camera: same drive and same image size."""
    g = defaultdict(list)
    for r in rows:
        with Image.open(r["image"]) as im:
            r["size"] = im.size
        g[f"{r['split']}/{r['drive']}/{r['size'][0]}x{r['size'][1]}"].append(r)
    return dict(g)


def spread(xs: list, n: int) -> list:
    return [xs[i] for i in sorted({round(k) for k in np.linspace(0, len(xs) - 1, min(n, len(xs)))})]


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)])


def pool_focals(per_drive: dict[str, dict], min_drives: int, n_boot: int = 1000) -> dict[str, dict]:
    """Focal length / image width per image size. One image's estimate is too uncertain to calibrate a drive, so
    all drives of a size are pooled: median of log(f / width) weighted by 1 / (relative uncertainty)^2, with
    the same maximum number of images per drive. Interval: bootstrap over drives. A size seen in fewer
    than ``min_drives`` drives takes the value of the nearest size that has enough."""
    by = defaultdict(list)
    for v in per_drive.values():
        f, u = np.array(v["focal_px"]), np.array(v["uncertainty_px"])
        ok = np.isfinite(f) & np.isfinite(u) & (f > 0)
        by[tuple(v["size"])].append((np.log(f[ok] / v["size"][0]), 1 / np.maximum(u[ok] / f[ok], 0.02) ** 2))

    def est(parts):
        return weighted_median(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    rng, out = np.random.default_rng(0), {}
    for size, parts in by.items():
        if len(parts) >= min_drives:
            b = [est([parts[k] for k in rng.integers(0, len(parts), len(parts))]) for _ in range(n_boot)]
            out[size] = {"f_over_width": float(np.exp(est(parts))),
                         "ci95": [float(np.exp(q)) for q in np.percentile(b, [2.5, 97.5])], "drives": len(parts)}
    if not out:
        raise SystemExit(f"no image size has {min_drives} drives")
    full = list(out)
    for size, parts in by.items():
        if size not in out:
            near = min(full, key=lambda s: abs(s[0] - size[0]) + abs(s[1] - size[1]))
            out[size] = {"f_over_width": out[near]["f_over_width"], "taken_from": "x".join(map(str, near)),
                         "drives": len(parts)}
    res = {}
    for size, v in sorted(out.items()):
        hfov = [round(float(np.degrees(2 * np.arctan(0.5 / q))), 1) for q in (v["f_over_width"], *v.pop("ci95", []))]
        res["x".join(map(str, size))] = {**v, "focal_px": round(v["f_over_width"] * size[0], 1), "hfov_deg": hfov[0],
                                         "hfov_ci95": sorted(hfov[1:])}
    return res


def cmd_calib(a) -> None:
    import torch
    from geocalib import GeoCalib
    c = gates()["p7_baselines"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeoCalib(weights="pinhole").to(device).eval()
    groups = camera_groups(checked_index(a.root))
    per = {}
    for i, (k, rs) in enumerate(sorted(groups.items()), 1):
        f, u = [], []
        for r in spread(rs, c["calib_images"]):
            rgb = cv2.cvtColor(cv2.imread(r["image"]), cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
            with torch.no_grad():
                res = model.calibrate(x[None], camera_model="pinhole")
            f.append(round(float(res["camera"].f.mean()), 1))
            u.append(round(float(res["focal_uncertainty"].mean()), 1))
        per[k] = {"size": list(rs[0]["size"]), "focal_px": f, "uncertainty_px": u}
        if i % 20 == 0 or i == len(groups):
            print(f"[{i}/{len(groups)}] drives", flush=True)
    sizes = pool_focals(per, c["calib_min_drives"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "calib.json"), "w", encoding="utf-8") as fh:
        json.dump({"sizes": sizes, "per_drive": per}, fh, indent=1)
    for s, v in sizes.items():
        print(f"{s}: {v['drives']} drives, hfov {v['hfov_deg']} deg, 95% {v['hfov_ci95']}"
              + (f", taken from {v['taken_from']}" if "taken_from" in v else ""))


def maps_for(size: tuple[int, int], focal: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remap tables to the virtual camera and the pixels that fall inside the source image."""
    v = gates()["virtual_camera"]
    w, h = size
    K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    Kv = np.array([[v["focal_px"], 0, v["cx"]], [0, v["focal_px"], v["cy"]], [0, 0, 1.0]])
    mx, my = build_pinhole_remap(K, np.zeros(5), Kv, (v["width"], v["height"]))
    return mx, my, (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)


def write(path: str, img: np.ndarray, *params) -> None:
    ok, buf = cv2.imencode(os.path.splitext(path)[1], img, *params)
    if not ok:
        raise RuntimeError(f"could not encode {path}")
    with open(path + ".part", "wb") as fh:
        fh.write(buf.tobytes())
    os.replace(path + ".part", path)


def convert(job: tuple) -> dict:
    r, focal, out, quality = job
    ip, lp = (os.path.join(out, d, r["name"] + e) for d, e in (("images", ".jpg"), ("labels", ".png")))
    if os.path.exists(ip) and os.path.exists(lp):  # the label is written last
        lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
    else:
        img = cv2.imread(r["image"])
        with open(r["ann"], encoding="utf-8") as fh:
            src = draw_labels(json.load(fh))
        if src.shape != img.shape[:2]:
            raise ValueError(f"{r['name']}: image {img.shape[:2]} but annotation {src.shape}")
        mx, my, valid = maps_for((img.shape[1], img.shape[0]), focal)
        lab = cv2.remap(src, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
        lab[~valid] = IGNORE
        write(ip, cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
              [cv2.IMWRITE_JPEG_QUALITY, quality])
        write(lp, lab)
    return {"name": r["name"], "split": r["split"], "drive": r["drive"], "focal_px": focal,
            "road_frac": round(float((lab == 1).mean()), 4), "ignore_frac": round(float((lab == IGNORE).mean()), 4)}


def cmd_build(a) -> None:
    with open(os.path.join(a.out, "calib.json"), "rb") as fh:
        raw = fh.read()
    calib, tag = json.loads(raw), hashlib.sha256(raw).hexdigest()
    for d in ("images", "labels"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    stamp = os.path.join(a.out, "calib.sha256")
    if os.path.exists(stamp) and open(stamp, encoding="utf-8").read() != tag:
        raise SystemExit(f"calib.json changed since {a.out}/images was built: delete images/, labels/ and calib.sha256")
    with open(stamp, "w", encoding="utf-8") as fh:
        fh.write(tag)
    q = gates()["p7_baselines"]["jpeg_quality"]
    jobs = [(r, calib["sizes"]["x".join(map(str, r["size"]))]["focal_px"], a.out, q)
            for rs in camera_groups(checked_index(a.root)).values() for r in rs]
    rows = []
    with Pool(a.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(convert, jobs, chunksize=8), 1):
            rows.append(row)
            if i % 500 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}]", flush=True)
    rows.sort(key=lambda r: r["name"])
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in EXPECTED:
        sub = [r for r in rows if r["split"] == s]
        if sub:
            print(f"{s}: {len(sub)} frames, road {np.mean([r['road_frac'] for r in sub]):.3f}, ignore "
                  f"{np.mean([r['ignore_frac'] for r in sub]):.3f}, no road in {sum(r['road_frac'] == 0 for r in sub)}")


def cmd_sheet(a) -> None:
    with open(os.path.join(a.out, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tiles = []
    for r in random.Random(0).sample(rows, min(24, len(rows))):
        o = cv2.imread(os.path.join(a.out, "images", r["name"] + ".jpg"))
        lab = cv2.imread(os.path.join(a.out, "labels", r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
        for val, col in ((1, (0, 200, 0)), (2, (0, 200, 255)), (3, (255, 120, 0)), (IGNORE, (80, 80, 80))):
            o[lab == val] = (0.6 * o[lab == val] + 0.4 * np.array(col)).astype(np.uint8)
        o = cv2.resize(o, (480, 272))
        cv2.putText(o, r["name"], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        tiles.append(o)
    while len(tiles) % 4:
        tiles.append(np.zeros((272, 480, 3), np.uint8))
    cv2.imwrite(os.path.join(a.out, "sheet.jpg"), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "calib", "build", "sheet"])
    ap.add_argument("--root", default="data/raw/idd/IDD_Segmentation", help="folder with gtFine/ and leftImg8bit/")
    ap.add_argument("--out", default="data/virtual/idd")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"check": cmd_check, "calib": cmd_calib, "build": cmd_build, "sheet": cmd_sheet}[a.cmd](a)


if __name__ == "__main__":
    main()
