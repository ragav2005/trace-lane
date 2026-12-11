"""P1 Test 3: train PIDNet-S on Bengaluru ego auto-labels (one channel: ego vs not ego, 255 ignored).

Recipe (fixed before any test frame is scored; nothing here is tuned on METEOR):
  * PIDNet-S, ImageNet initialisation, official loss: 0.4 x CE (P head) + OHEM CE (main, thresh 0.9,
    keep 131072) + 20 x weighted BCE boundary loss + boundary-aware CE (pixels with boundary prob > 0.8).
  * SGD lr 0.01, momentum 0.9, wd 5e-4, poly decay (power 0.9); input 768 x 448 (the deployment size).
  * Augmentation: brightness / contrast / saturation jitter, blur, darkening ("night-like") and a small
    affine jitter (scale 0.9-1.1, shift up to 40 px vertically and 30 px horizontally at 960 x 544) so the
    model does not tie the lane to one horizon row (METEOR's virtual horizon sits elsewhere). No flips:
    traffic keeps left.
  * Validation: every 5th chunk of the drive (time blocks, not random frames), scored against its own
    auto-labels; the last epoch is the model (no checkpoint picking).
  * Collapse alarm on validation (plan P8): predicted / labelled ego area > 2.0, or > 1% of pixels above
    the ground horizon predicted ego. Reported each epoch.

  python training/train_p1.py --data data/labels/p1_bengaluru --pretrained weights/PIDNet_S_ImageNet.pth.tar \
      --out runs/p1_train/bengaluru_ego
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from p1_model import build_model, load_imagenet, to_tensor

IGNORE = 255


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def chunk_index(clip: str) -> int | None:
    m = re.search(r"_c(\d+)$", clip)
    return int(m.group(1)) if m else None


def split_rows(rows: list[dict], val_every: int) -> tuple[list[dict], list[dict]]:
    """Chunk k is validation when k % val_every == val_every - 1; clips without a chunk index train."""
    val = [r for r in rows if (k := chunk_index(r["clip"])) is not None and k % val_every == val_every - 1]
    names = {r["name"] for r in val}
    return [r for r in rows if r["name"] not in names], val


def boundary_gt(lab: np.ndarray, width: int = 4) -> np.ndarray:
    """1 on the ego / not-ego boundary (``width`` px band), 0 elsewhere, never on ignore pixels."""
    ego = (lab == 1).astype(np.uint8)
    k = np.ones((width, width), np.uint8)
    edge = (cv2.dilate(ego, k) != cv2.erode(ego, k)) & (lab != IGNORE)
    return edge.astype(np.float32)


def above_horizon(shape: tuple[int, int], row_left: float, row_right: float) -> np.ndarray:
    H, W = shape
    hor = np.linspace(row_left, row_right, W)
    return np.arange(H)[:, None] < hor[None, :]


def augment(img: np.ndarray, lab: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    H, W = lab.shape
    s = rng.uniform(0.9, 1.1)
    tx, ty = rng.uniform(-30, 30), rng.uniform(-40, 40)
    M = np.array([[s, 0, (1 - s) * W / 2 + tx], [0, s, (1 - s) * H / 2 + ty]], dtype=np.float32)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lab = cv2.warpAffine(lab, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    x = img.astype(np.float32)
    x = (x - x.mean()) * rng.uniform(0.7, 1.3) + x.mean() * rng.uniform(0.7, 1.3)  # contrast, brightness
    hsv = cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    x = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    if rng.random() < 0.15:  # night-like: dark, gamma, sensor noise
        x = 255.0 * (x / 255.0) ** rng.uniform(1.5, 2.5) * rng.uniform(0.3, 0.6)
        x += np.random.default_rng(rng.randrange(1 << 30)).normal(0, 4, x.shape)
    if rng.random() < 0.2:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.5))
    return np.clip(x, 0, 255).astype(np.uint8), lab


class EgoSet(Dataset):
    def __init__(self, root: str, rows: list[dict], size: tuple[int, int], train: bool, seed: int):
        self.root, self.rows, self.size, self.train, self.seed = root, rows, size, train, seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, k: int):
        r = self.rows[k]
        img = cv2.imread(os.path.join(self.root, "images", r["name"] + ".jpg"))
        lab = cv2.imread(os.path.join(self.root, "labels", r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
        sky = above_horizon(lab.shape, float(r["hor_row_left"]), float(r["hor_row_right"]))
        if self.train:
            img, lab = augment(img, lab, random.Random(self.seed * 1_000_003 + self.epoch * 100_003 + k))
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_LINEAR)
        lab = cv2.resize(lab, self.size, interpolation=cv2.INTER_NEAREST)
        sky = cv2.resize(sky.astype(np.uint8), self.size, interpolation=cv2.INTER_NEAREST).astype(bool)
        return to_tensor(img), torch.from_numpy(lab.astype(np.int64)), torch.from_numpy(boundary_gt(lab)), torch.from_numpy(sky)


class OhemCE(nn.Module):
    """Official PIDNet OHEM cross-entropy."""

    def __init__(self, thresh: float = 0.9, min_kept: int = 131072):
        super().__init__()
        self.thresh, self.min_kept = thresh, max(1, min_kept)
        self.ce = nn.CrossEntropyLoss(ignore_index=IGNORE, reduction="none")

    def forward(self, score: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pix = self.ce(score, target).view(-1)
        mask = target.view(-1) != IGNORE
        if mask.sum() == 0:
            return score.sum() * 0.0
        tmp = target.clone()
        tmp[tmp == IGNORE] = 0
        pred = F.softmax(score, dim=1).gather(1, tmp.unsqueeze(1)).view(-1)[mask]
        pred, ind = pred.sort()
        thr = max(float(pred[min(self.min_kept, pred.numel() - 1)].detach()), self.thresh)
        return pix[mask][ind][pred < thr].mean() if (pred < thr).any() else pix[mask].mean()


def weighted_bce(bd: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    log_p, t = bd.reshape(1, -1), gt.reshape(1, -1)
    pos, neg = t == 1, t == 0
    n_pos, n_neg = pos.sum(), neg.sum()
    w = torch.zeros_like(log_p)
    w[pos] = n_neg.float() / (n_pos + n_neg)
    w[neg] = n_pos.float() / (n_pos + n_neg)
    return F.binary_cross_entropy_with_logits(log_p, t, w, reduction="mean")


def pidnet_loss(outs: list[torch.Tensor], lab: torch.Tensor, bd_gt: torch.Tensor, ohem: OhemCE,
                ce: nn.CrossEntropyLoss) -> torch.Tensor:
    h, w = lab.shape[1:]
    p, main, d = [F.interpolate(o, size=(h, w), mode="bilinear", align_corners=False) for o in outs]
    loss_s = 0.4 * ce(p, lab) + 1.0 * ohem(main, lab)
    loss_b = 20.0 * weighted_bce(d, bd_gt)
    sb_lab = torch.where(torch.sigmoid(d[:, 0]) > 0.8, lab, torch.full_like(lab, IGNORE))
    loss_sb = ohem(main, sb_lab)
    return loss_s + loss_b + loss_sb


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    inter = union = pred_a = lab_a = sky_pos = sky_n = 0
    for x, lab, _, sky in loader:
        x, lab, sky = x.to(device), lab.to(device), sky.to(device)
        out = model(x)[1]
        out = F.interpolate(out, size=lab.shape[1:], mode="bilinear", align_corners=False)
        pred = out.argmax(1) == 1
        valid = lab != IGNORE
        gt = lab == 1
        inter += int((pred & gt & valid).sum())
        union += int(((pred | gt) & valid).sum())
        pred_a += int((pred & valid).sum())
        lab_a += int((gt & valid).sum())
        sky_pos += int((pred & sky).sum())
        sky_n += int(sky.sum())
    model.train()
    return {"iou": inter / max(union, 1), "area_ratio": pred_a / max(lab_a, 1), "sky_pos_frac": sky_pos / max(sky_n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder from ego_labels.py build (images/, labels/, manifest.csv)")
    ap.add_argument("--pretrained", required=True, help="PIDNet_S_ImageNet.pth.tar")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--size", default="768x448")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    a = ap.parse_args()
    set_seed(a.seed)
    size = tuple(int(v) for v in a.size.split("x"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(os.path.join(a.data, "manifest.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tr_rows, va_rows = split_rows(rows, a.val_every)
    if not tr_rows or not va_rows:
        raise SystemExit(f"need train and validation frames (train {len(tr_rows)}, val {len(va_rows)})")
    os.makedirs(a.out, exist_ok=True)
    tr = EgoSet(a.data, tr_rows, size, True, a.seed)
    va = EgoSet(a.data, va_rows, size, False, a.seed)
    g = torch.Generator()
    g.manual_seed(a.seed)
    tl = DataLoader(tr, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True, generator=g,
                    pin_memory=device == "cuda")
    vl = DataLoader(va, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    model = build_model(augment=True)
    n_loaded = load_imagenet(model, a.pretrained)
    model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=5e-4, nesterov=False)
    ohem, ce = OhemCE(), nn.CrossEntropyLoss(ignore_index=IGNORE)
    total = a.epochs * len(tl)
    ck_path, start, step = os.path.join(a.out, "last.pt"), 0, 0
    if os.path.exists(ck_path):  # resume after a session timeout
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, step = ck["epoch"] + 1, ck["step"]
        print(f"resumed after epoch {ck['epoch']}")
    else:
        with open(os.path.join(a.out, "run.json"), "w", encoding="utf-8") as fh:
            json.dump({"args": vars(a), "train_frames": len(tr_rows), "val_frames": len(va_rows),
                       "val_clips": sorted({r["clip"] for r in va_rows}), "imagenet_tensors": n_loaded,
                       "device": device, "torch": torch.__version__}, fh, indent=1)
    print(f"train {len(tr_rows)} frames, val {len(va_rows)} frames; ImageNet tensors {n_loaded}; device {device}")
    log = os.path.join(a.out, "metrics.csv")
    for ep in range(start, a.epochs):
        tr.epoch = ep
        t0, run = time.time(), 0.0
        for x, lab, bd, _ in tl:
            lr = a.lr * (1 - step / total) ** 0.9
            for pg in opt.param_groups:
                pg["lr"] = lr
            x, lab, bd = x.to(device), lab.to(device), bd.to(device)
            loss = pidnet_loss(model(x), lab, bd, ohem, ce)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item()
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        m = evaluate(model, vl, device)
        alarm = m["area_ratio"] > 2.0 or m["sky_pos_frac"] > 0.01
        row = {"epoch": ep, "loss": round(run / max(len(tl), 1), 4), "val_iou": round(m["iou"], 4),
               "val_area_ratio": round(m["area_ratio"], 3), "val_sky_pos_frac": round(m["sky_pos_frac"], 5),
               "collapse_alarm": int(alarm), "lr": round(lr, 6), "sec": round(time.time() - t0, 1)}
        new = not os.path.exists(log)
        with open(log, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow(row)
        print(" ".join(f"{k} {v}" for k, v in row.items()) + ("  COLLAPSE ALARM" if alarm else ""))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep, "step": step}, ck_path)
        if a.max_steps and step >= a.max_steps:
            break
    torch.save({"model": model.state_dict(), "epoch": ep}, os.path.join(a.out, "final.pt"))
    print(f"final model -> {os.path.join(a.out, 'final.pt')}")


if __name__ == "__main__":
    main()
