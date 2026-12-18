"""P8 second round (version B): version A fills the road pixels that P6 left undecided. No human label is used.

A pixel is filled only if P6 marked it ignore although it is ordinary image (P4's ego label is not ignore there, so
it is no road user, bonnet, cropped row or area outside the source): probability >= fill_road_min_prob becomes road,
<= fill_not_road_max_prob becomes not road, the rest stays ignored. P6's own 0 / 1 pixels are never changed. Frames
without any road label stay unlabelled. Resumes; stops if the folder was started with another model or thresholds.

  python training/p8_relabel.py --model runs/p8/a/final.pt --out runs/labels_p8b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

import track
from p1_model import build_model, to_tensor
from p8_data import read_csv
from train_p1 import IGNORE


def fill(road: np.ndarray, ego: np.ndarray, prob: np.ndarray, hi: float, lo: float) -> np.ndarray:
    out = road.copy()
    if (road == 1).any():
        free = (road == IGNORE) & (ego != IGNORE)
        out[free & (prob >= hi)] = 1
        out[free & (prob <= lo)] = 0
    return out


class Frames(Dataset):
    def __init__(self, names, images, ego, road, size):
        self.names, self.images, self.ego, self.road, self.size = names, images, ego, road, size

    def __len__(self):
        return len(self.names)

    def __getitem__(self, k):
        n = self.names[k]
        img = cv2.resize(cv2.imread(os.path.join(self.images, n + ".jpg")), self.size, interpolation=cv2.INTER_LINEAR)
        lab = [torch.from_numpy(cv2.imread(os.path.join(d, n + ".png"), cv2.IMREAD_UNCHANGED)) for d in (self.ego, self.road)]
        return n, to_tensor(img), *lab


def main() -> None:
    with open(os.path.join(track.ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    c, size = g["p8_ego_road"]["second_round"], tuple(g["p7_baselines"]["input_hw"][::-1])
    at = lambda *p: os.path.join(track.ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", default=at("runs", "labels_p4", "images"))
    ap.add_argument("--ego", default=at("runs", "labels_p6", "ego"))
    ap.add_argument("--road", default=at("runs", "labels_p6", "road"))
    ap.add_argument("--manifest", default=at("runs", "labels_p4", "manifest.csv"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with open(a.model, "rb") as fh:
        made = {"model_sha256": hashlib.sha256(fh.read()).hexdigest(), "hi": c["fill_road_min_prob"],
                "lo": c["fill_not_road_max_prob"]}
    out = os.path.join(a.out, "road")
    os.makedirs(out, exist_ok=True)
    stamp = os.path.join(a.out, "made_with.json")
    if os.path.exists(stamp):
        with open(stamp, encoding="utf-8") as fh:
            if json.load(fh) != made:
                raise SystemExit(f"{a.out} was started with another model or thresholds: use another --out")
    with open(stamp, "w", encoding="utf-8") as fh:
        json.dump(made, fh, indent=1)
    names = [r["name"] for r in read_csv(a.manifest)]
    todo = [n for n in names if not os.path.exists(os.path.join(out, n + ".png"))]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(augment=True)
    model.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True)["model"])
    model.to(device).eval()
    done = 0
    for ns, x, ego, road in DataLoader(Frames(todo, a.images, a.ego, a.road, size), batch_size=16, num_workers=a.workers):
        with torch.no_grad():
            z = F.interpolate(model(x.to(device))[1], size=road.shape[1:], mode="bilinear", align_corners=False)
            prob = torch.sigmoid(z[:, 1]).cpu().numpy()
        for n, e, r, p in zip(ns, ego.numpy(), road.numpy(), prob):
            ok, buf = cv2.imencode(".png", fill(r, e, p, made["hi"], made["lo"]))
            if not ok:
                raise SystemExit(f"could not encode {n}")
            with open(os.path.join(out, n + ".part"), "wb") as fh:
                fh.write(buf.tobytes())
            os.replace(os.path.join(out, n + ".part"), os.path.join(out, n + ".png"))
        done += len(ns)
        if done % 4800 < 16 or done == len(todo):
            print(f"[{done}/{len(todo)}]", flush=True)
    share = np.zeros(6)
    for n in names[:: max(1, len(names) // 2000)]:
        for k, d in ((0, a.road), (3, out)):
            lab = cv2.imread(os.path.join(d, n + ".png"), cv2.IMREAD_UNCHANGED)
            share[k:k + 3] += [(lab == v).mean() for v in (1, 0, IGNORE)]
    share /= len(names[:: max(1, len(names) // 2000)])
    print(f"{len(names)} frames; road / not road / ignore before {share[:3].round(3)} after {share[3:].round(3)}")


if __name__ == "__main__":
    main()
