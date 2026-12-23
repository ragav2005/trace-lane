"""camera frame to ego lane and road masks with onnx runtime."""
from __future__ import annotations

import time

import cv2
import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


class LanePipeline:
    stages = ("camera", "input", "model", "masks")

    def __init__(self, onnx: str, maps: tuple[np.ndarray, np.ndarray] | None, thresholds: tuple[float, float], threads: int = 8) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.net = ort.InferenceSession(onnx, so, providers=["CPUExecutionProvider"])
        i = self.net.get_inputs()[0]
        self.name, (self.h, self.w) = i.name, i.shape[2:]
        self.maps = None if maps is None else cv2.convertMaps(*(m.astype(np.float32) for m in maps), cv2.CV_16SC2)
        self.thresholds = thresholds
        self.scale, self.shift = (1 / STD)[:, None, None], (-MEAN / STD)[:, None, None]

    # must match the training pre-processing
    def prepare(self, view: np.ndarray) -> np.ndarray:
        x = cv2.resize(view, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        return np.stack([x[..., c].astype(np.float32) * s + b
                         for c, s, b in zip((2, 1, 0), self.scale.ravel(), self.shift.ravel())])[None].astype(np.float32)

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
        t = [time.perf_counter()]
        view = frame if self.maps is None else cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)
        t.append(time.perf_counter())
        x = self.prepare(view)
        t.append(time.perf_counter())
        prob = self.net.run(None, {self.name: x})[0][0]
        t.append(time.perf_counter())
        size = (view.shape[1], view.shape[0])
        masks = [cv2.resize(p, size, interpolation=cv2.INTER_LINEAR) >= th for p, th in zip(prob, self.thresholds)]
        t.append(time.perf_counter())
        return view, masks, [1e3 * (b - a) for a, b in zip(t, t[1:])]
