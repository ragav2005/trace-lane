"""PIDNet-S for the ego channel (P1 Test 3): construction, ImageNet initialisation, pre-processing, inference."""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from pidnet import PIDNet  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NUM_CLASSES = 2  # 0 not ego, 1 ego (255 ignore in labels)


def build_model(augment: bool = True, outputs: int = NUM_CLASSES) -> PIDNet:
    """PIDNet-S exactly as in the official repo (m=2, n=3, planes 32, ppm 96, head 128)."""
    return PIDNet(m=2, n=3, num_classes=outputs, planes=32, ppm_planes=96, head_planes=128, augment=augment)


def load_imagenet(model: PIDNet, path: str, min_loaded: int = 300) -> int:
    """Official ImageNet initialisation: copy every checkpoint tensor whose name and shape match. The
    PIDNet-S ImageNet file has 302 such tensors (I and P branches); fewer means a wrong file."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    md = model.state_dict()
    ok = {k: v for k, v in sd.items() if k in md and v.shape == md[k].shape}
    if len(ok) < min_loaded:
        raise SystemExit(f"{path}: only {len(ok)} tensors match PIDNet-S (expected >= {min_loaded})")
    md.update(ok)
    model.load_state_dict(md)
    return len(ok)


def to_tensor(bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1).copy())


@torch.no_grad()
def predict_prob(model: PIDNet, bgr: np.ndarray, size: tuple[int, int], device: str = "cpu") -> np.ndarray:
    """Ego probability at the input image's resolution. ``size`` = (width, height) the model runs at."""
    H, W = bgr.shape[:2]
    x = to_tensor(cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR))[None].to(device)
    out = model(x)
    out = out[1] if isinstance(out, (list, tuple)) else out
    out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
    return torch.softmax(out, dim=1)[0, 1].cpu().numpy()
