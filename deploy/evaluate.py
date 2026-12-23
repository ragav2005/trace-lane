"""score the onnx model on the hand-labelled validation frames. no gpu or pytorch needed."""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
from labelling.handlabel.frame_tool import decode
from labelling.handlabel.test_set import scored_mask
from deploy.pipeline import LanePipeline

OUTPUTS = ("ego", "road")


def score(pipe: LanePipeline, folder: str) -> tuple[list[str], np.ndarray]:
    with open(os.path.join(folder, "hand", "log.json"), encoding="utf-8") as fh:
        log = {n: v for n, v in sorted(json.load(fh).items()) if v["status"] == "labelled"}
    counts = []
    for n in log:
        img = cv2.imread(os.path.join(folder, n + ".jpg"))
        if img is None:
            raise SystemExit(f"missing image {n}.jpg in {folder}")
        hand = decode(cv2.imread(os.path.join(folder, "hand", n + ".png"), cv2.IMREAD_UNCHANGED))
        with np.load(os.path.join(folder, n + ".npz")) as z:
            ok = scored_mask(z)
        counts.append([[(m & hand[o] & ok).sum(), (m & ~hand[o] & ok).sum(), (~m & hand[o] & ok).sum()]
                       for o, m in zip(OUTPUTS, pipe(img)[1])])
    return [v["condition"] for v in log.values()], np.array(counts)


def main() -> None:
    at = lambda *p: os.path.join(ROOT, *p)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=at("models", "trace_lane_int8.onnx"))
    ap.add_argument("--frames", default=at("data", "p5_val"))
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args()
    with open(at("configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    m = g["p8_test"]["models"][g["p10_deploy"]["model"]]
    cond, c = score(LanePipeline(a.model, None, (m["ego"], m["road"]), a.threads), a.frames)
    with open(at("results", "p10_deploy.json"), encoding="utf-8") as fh:
        want = json.load(fh)["export_768x448"]["int8_against_fp32_val"]
    print(f"{'output':<8}{'frames':<8}{'n':>4}{'IoU':>8}{'prec.':>8}{'recall':>8}{'recorded':>10}")
    for k, o in enumerate(OUTPUTS):
        for group in ("all", "day", "night"):
            use = [group in ("all", x) for x in cond]
            tp, fp, fn = c[use, k].sum(0)
            rec = f"{want[o]['second']:>10.3f}" if group == "all" else ""
            print(f"{o:<8}{group:<8}{sum(use):>4}{tp / (tp + fp + fn):>8.3f}{tp / (tp + fp):>8.3f}{tp / (tp + fn):>8.3f}{rec}")


if __name__ == "__main__":
    main()
