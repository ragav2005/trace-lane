"""P7 upper bound: PIDNet-S on IDD's human road labels (road vs not road), remapped to the virtual camera.

The P1 recipe (train_p1.py: loss, SGD, augmentation, ImageNet initialisation, last epoch is the model) with only
the labels changed, so the comparison with our self-labelled model is about the labels. Training target: road 1;
everything else 0, drivable fallback and road users included; 255 ignored. IDD val is scored each epoch for the
log only: nothing is picked on it. A checkpoint is written every epoch and a restart continues from it.

  python training/train_idd.py --data data/virtual/idd --pretrained weights/PIDNet_S_ImageNet.pth.tar --out runs/p7/idd_supervised
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

import track
from p1_model import build_model, load_imagenet, to_tensor
from train_p1 import IGNORE, OhemCE, augment, boundary_gt, pidnet_loss, set_seed


def target(lab: np.ndarray) -> np.ndarray:
    """IDD label PNG -> 1 road, 0 not road, 255 ignore (the headline definition)."""
    return np.where(lab == IGNORE, IGNORE, (lab == 1).astype(np.uint8)).astype(np.uint8)


class IddRoad(Dataset):
    def __init__(self, root: str, rows: list[dict], size: tuple[int, int], train: bool, seed: int):
        self.root, self.rows, self.size, self.train, self.seed = root, rows, size, train, seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k: int):
        n = self.rows[k]["name"]
        img = cv2.imread(os.path.join(self.root, "images", n + ".jpg"))
        lab = target(cv2.imread(os.path.join(self.root, "labels", n + ".png"), cv2.IMREAD_UNCHANGED))
        if self.train:
            img, lab = augment(img, lab, random.Random(self.seed * 1_000_003 + self.epoch * 100_003 + k))
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_LINEAR)
        lab = cv2.resize(lab, self.size, interpolation=cv2.INTER_NEAREST)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64)), torch.from_numpy(boundary_gt(lab))


@torch.no_grad()
def road_iou(model, loader, device) -> float:
    model.eval()
    inter = union = 0
    for x, lab, _ in loader:
        lab = lab.to(device)
        out = F.interpolate(model(x.to(device))[1], size=lab.shape[1:], mode="bilinear", align_corners=False)
        pred, gt, ok = out.argmax(1) == 1, lab == 1, lab != IGNORE
        inter += int((pred & gt).sum())
        union += int(((pred | gt) & ok).sum())
    model.train()
    return inter / max(union, 1)


def save(obj: dict, path: str) -> None:
    torch.save(obj, path + ".part")  # a preemption during the write must not destroy the last checkpoint
    os.replace(path + ".part", path)


def main() -> None:
    with open(os.path.join(track.ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        c = yaml.safe_load(fh)["p7_baselines"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pretrained", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=c["epochs"])
    ap.add_argument("--batch", type=int, default=c["batch"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=0, help="stop each epoch after this many steps (smoke tests)")
    ap.add_argument("--tracking-uri", default=None)
    a = ap.parse_args()
    seed, lr0, size = c["seed"], c["lr"], tuple(c["input_hw"][::-1])
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(a.data, "manifest.csv"), "rb") as fh:
        raw = fh.read()
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "val")}
    if len(parts["train"]) < a.batch or not parts["val"]:
        raise SystemExit(f"need train and val frames ({len(parts['train'])}, {len(parts['val'])})")
    os.makedirs(a.out, exist_ok=True)
    tr, va = IddRoad(a.data, parts["train"], size, True, seed), IddRoad(a.data, parts["val"], size, False, seed)
    g = torch.Generator()
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, generator=g,
                    pin_memory=device == "cuda")
    vl = DataLoader(va, batch_size=a.batch, num_workers=a.workers)
    steps = min(a.max_steps, len(tl)) if a.max_steps else len(tl)
    model = build_model(augment=True)
    n_loaded = load_imagenet(model, a.pretrained)
    model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=0.9, weight_decay=5e-4)
    ohem, ce = OhemCE(), nn.CrossEntropyLoss(ignore_index=IGNORE)
    info = {"epochs": a.epochs, "batch": a.batch, "lr": lr0, "seed": seed, "input_size": f"{size[0]}x{size[1]}",
            "steps_per_epoch": steps, "train_frames": len(parts["train"]), "val_frames": len(parts["val"]),
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "pretrained": os.path.basename(a.pretrained),
            "imagenet_tensors": n_loaded, "torch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    ck_path, run_json, start = os.path.join(a.out, "last.pt"), os.path.join(a.out, "run.json"), 0
    if os.path.exists(ck_path):
        with open(run_json, encoding="utf-8") as fh:
            old = json.load(fh)
        diff = [k for k in ("epochs", "batch", "lr", "seed", "input_size", "steps_per_epoch", "manifest_sha256")
                if old.get(k) != info[k]]
        if diff:
            raise SystemExit(f"{a.out} holds a run with different {diff}: use another --out")
        ck = torch.load(ck_path, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["epoch"] + 1
        print(f"resumed after epoch {ck['epoch']}", flush=True)
    else:
        with open(run_json, "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=1)
    ml = track.start("p7_baselines", a.out, info, a.tracking_uri)
    print(f"train {len(tr)}, val {len(va)} frames; {steps} steps per epoch; device {info['device']}", flush=True)
    total = a.epochs * steps
    for ep in range(start, a.epochs):
        tr.epoch = ep
        g.manual_seed(seed * 100_003 + ep)  # the epoch's order does not depend on a restart
        t0, run = time.time(), 0.0
        for i, (x, lab, bd) in enumerate(tl):
            if i >= steps:
                break
            lr = lr0 * (1 - (ep * steps + i) / total) ** 0.9
            for pg in opt.param_groups:
                pg["lr"] = lr
            loss = pidnet_loss(model(x.to(device)), lab.to(device), bd.to(device), ohem, ce)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item()
            if i == 0 or (i + 1) % 100 == 0:
                print(f"  epoch {ep} step {i + 1}/{steps} loss {run / (i + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        if not np.isfinite(run):
            raise SystemExit(f"loss is not finite in epoch {ep}; last good checkpoint kept")
        m = {"loss": run / steps, "idd_val_road_iou": road_iou(model, vl, device), "lr": lr, "sec": time.time() - t0}
        ml.log_metrics(m, step=ep)
        print(f"epoch {ep} " + " ".join(f"{k} {v:.4g}" for k, v in m.items()), flush=True)
        save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep}, ck_path)
    save({"model": model.state_dict(), "epoch": a.epochs - 1}, os.path.join(a.out, "final.pt"))
    ml.end_run()
    print(f"final model -> {os.path.join(a.out, 'final.pt')}")


if __name__ == "__main__":
    main()
