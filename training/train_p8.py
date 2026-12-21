"""P8 / P9: PIDNet-S with independent outputs (ego lane, road, and the opposite lane with --layout) on our own labels.

Same architecture, optimiser, schedule, number of steps, augmentation and ImageNet weights as the IDD-supervised
baseline (train_idd.py). Loss: the official PIDNet loss for each channel (a channel's logit z is scored as the two-
class pair [0, z], so a sigmoid replaces the softmax), one boundary loss on the real ego / road edges, and a
hierarchy loss that keeps ego and opposite lane inside road. No hand-drawn road or lane label is used for training. The 50 validation frames
are scored every epoch for the log and the collapse alarm only; the last epoch is the model.

  python training/train_p8.py --road runs/labels_p6/road --out runs/p8/a
  python training/train_p8.py --road runs/labels_p8c/road --layout results/clip_layout.csv --out runs/p9/opposite
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

import track
from p1_model import build_model, load_imagenet
from p8_data import EgoRoad, epoch_sample, frame_list
from train_idd import save
from train_p1 import IGNORE, OhemCE, set_seed, weighted_bce

sys.path.insert(0, os.path.join(track.ROOT, "eval"))
from p8_eval import quick_scores  # noqa: E402

OUTPUTS = ("ego", "road", "opposite")
RESUME_KEYS = ("epochs", "steps_per_epoch", "batch", "lr", "seed", "input_size", "hierarchy_weight", "group_share",
               "manifest_sha256", "road_labels", "layout_sha256")


def pair(z: torch.Tensor) -> torch.Tensor:
    """One-channel logits (B, H, W) -> two-class scores whose softmax is the sigmoid."""
    return torch.stack([torch.zeros_like(z), z], 1)


def p8_loss(outs: list[torch.Tensor], lab: torch.Tensor, bd: torch.Tensor, w_hier: float, ohem: OhemCE,
            ce: nn.CrossEntropyLoss) -> tuple[torch.Tensor, dict]:
    p, main, d = [F.interpolate(o, size=lab.shape[2:], mode="bilinear", align_corners=False) for o in outs]
    near_edge = torch.sigmoid(d[:, 0]) > 0.8
    part = {}
    for c, name in enumerate(OUTPUTS[:main.shape[1]]):
        t = lab[:, c].contiguous()  # the official OHEM loss uses view()
        if not (t != IGNORE).any():
            part[name] = main.sum() * 0.0
            continue
        s = pair(main[:, c])
        part[name] = (0.4 * ce(pair(p[:, c]), t) + ohem(s, t)
                      + ohem(s, torch.where(near_edge, t, torch.full_like(t, IGNORE))))
    part["boundary"] = 20.0 * weighted_bce(d, bd)
    prob = torch.sigmoid(main)
    part["hierarchy"] = w_hier * sum(F.relu(prob[:, c] - prob[:, 1]).mean() for c in range(main.shape[1]) if c != 1)
    return sum(part.values()), {k: float(v.detach()) for k, v in part.items()}


def main() -> None:
    with open(os.path.join(track.ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    c, alarms, size = g["p8_ego_road"], g["training_alarms"], tuple(g["p7_baselines"]["input_hw"][::-1])
    at = lambda *p: os.path.join(track.ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--road", required=True, help="road label folder (P6's, or version C's)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ego", default=at("runs", "labels_p6", "ego"))
    ap.add_argument("--images", default=at("runs", "labels_p4", "images"))
    ap.add_argument("--manifest", default=at("runs", "labels_p4", "manifest.csv"))
    ap.add_argument("--conditions", default=at("results", "clip_conditions.csv"))
    ap.add_argument("--ego-exclude", default=at("results", "p6_ego_exclude.csv"))
    ap.add_argument("--layout", default=None, help="road layout tags: adds the opposite-lane output (P9)")
    ap.add_argument("--val", default=at("data", "p5_val"))
    ap.add_argument("--pretrained", default=at("weights", "PIDNet_S_ImageNet.pth.tar"))
    ap.add_argument("--epochs", type=int, default=c["epochs"])
    ap.add_argument("--steps", type=int, default=c["steps_per_epoch"])
    ap.add_argument("--batch", type=int, default=c["batch"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tracking-uri", default=None)
    a = ap.parse_args()
    seed = c["seed"]
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = frame_list(a.manifest, a.conditions, a.ego_exclude, a.layout, g["p9_layout"])
    data = EgoRoad(a.images, a.ego, a.road, rows, size, seed)
    model = build_model(augment=True, outputs=3 if a.layout else 2)
    n_loaded = load_imagenet(model, a.pretrained)
    model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=c["lr"], momentum=0.9, weight_decay=5e-4)
    ohem, ce = OhemCE(), nn.CrossEntropyLoss(ignore_index=IGNORE)
    sha, sha_layout = (None if p is None else hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (a.manifest, a.layout))
    info = {"epochs": a.epochs, "steps_per_epoch": a.steps, "batch": a.batch, "lr": c["lr"], "seed": seed,
            "input_size": f"{size[0]}x{size[1]}", "hierarchy_weight": c["hierarchy_weight"],
            "group_share": json.dumps(c["group_share"], sort_keys=True), "manifest_sha256": sha,
            "road_labels": os.path.relpath(a.road, track.ROOT), "layout_sha256": sha_layout, "frames": len(rows),
            "ego_excluded": sum(not r["ego_ok"] for r in rows), "imagenet_tensors": n_loaded,
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    os.makedirs(a.out, exist_ok=True)
    ck_path, run_json, start = os.path.join(a.out, "last.pt"), os.path.join(a.out, "run.json"), 0
    if os.path.exists(ck_path):
        with open(run_json, encoding="utf-8") as fh:
            old = json.load(fh)
        diff = [k for k in RESUME_KEYS if old.get(k) != info[k]]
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
    ml = track.start("p9_opposite" if a.layout else "p8_ego_road", a.out, info, a.tracking_uri)
    print(f"{len(rows)} frames, {a.steps} steps per epoch; device {info['device']}", flush=True)
    total = a.epochs * a.steps
    for ep in range(start, a.epochs):
        data.epoch, data.index = ep, epoch_sample(rows, c["group_share"], a.steps * a.batch, seed, ep)
        loader = DataLoader(data, batch_size=a.batch, shuffle=False, num_workers=a.workers, drop_last=True,
                            pin_memory=device == "cuda")
        t0, run, parts = time.time(), 0.0, {}
        for i, (x, lab, bd) in enumerate(loader):
            lr = c["lr"] * (1 - (ep * a.steps + i) / total) ** 0.9
            for pg in opt.param_groups:
                pg["lr"] = lr
            loss, part = p8_loss(model(x.to(device)), lab.to(device), bd.to(device), c["hierarchy_weight"], ohem, ce)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is not finite (epoch {ep} step {i}); last good checkpoint kept")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run += loss.item()
            for k, v in part.items():
                parts[k] = parts.get(k, 0.0) + v
            if i == 0 or (i + 1) % 100 == 0:
                print(f"  epoch {ep} step {i + 1}/{a.steps} loss {run / (i + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        model.eval()
        v = quick_scores(model, a.val, (size[1], size[0]), device)
        model.train()
        m = {"loss": run / a.steps, **{f"loss_{k}": x / a.steps for k, x in parts.items()},
             **{f"val_{k}": x for k, x in v.items()}, "lr": lr, "sec": time.time() - t0}
        alarm = (v["ego_area_ratio"] > alarms["max_pred_to_label_area_ratio"]
                 or v["sky_positive"] > alarms["max_sky_positive_fraction"])
        ml.log_metrics({**m, "collapse_alarm": int(alarm)}, step=ep)
        print(f"epoch {ep} " + " ".join(f"{k} {x:.4g}" for k, x in m.items()) + ("  COLLAPSE ALARM" if alarm else ""),
              flush=True)
        save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep}, ck_path)
    save({"model": model.state_dict(), "epoch": a.epochs - 1}, os.path.join(a.out, "final.pt"))
    ml.end_run()
    print(f"final model -> {os.path.join(a.out, 'final.pt')}")


if __name__ == "__main__":
    main()
