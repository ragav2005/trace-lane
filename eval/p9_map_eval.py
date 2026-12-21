"""P9: opposite lane from the ego + road model and the road map, on the hand-labelled METEOR frames.

  python eval/p9_map_eval.py --split val      # 50 validation frames -> results/p9.json, key map_val
  python eval/p9_map_eval.py --split test     # 197 test frames      -> results/p9_map_test.json, run once

The road right of the ego lane is the opposite lane unless the map says the road is one-way (labelling/road_map.py).
Compared with the same rule in every frame. Model weights and thresholds are those of configs/gates.yaml (p8_test);
the method, its limits and the main model are fixed in configs/gates.yaml (p9_map).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p8_eval as V  # noqa: E402
import p8_test as T  # noqa: E402
from p9_eval import rule_prediction, tp_fp_fn  # noqa: E402
from road_map import load_map, needed_tiles, read_tracks  # noqa: E402
from track import revision  # noqa: E402

E = V.E
FPS = 30.0


def clip_time(name: str) -> tuple[str, float]:
    return re.search(r"REC_[\d_]+_F", name)[0], int(name[-6:]) / FPS


def row(c: np.ndarray, n_boot: int) -> dict:
    """Pooled scores of per-frame (tp, fp, fn) with a 95% bootstrap interval over frames."""
    d = np.random.default_rng(0).integers(0, len(c), (n_boot, len(c)))
    s = c.sum(0)
    tp, fp, fn = (float(x) for x in s)
    return {"frames": len(c), "iou": round(tp / max(s.sum(), 1), 4),
            "iou_ci95": [round(float(x), 4) for x in np.percentile(T.ious(c[d].sum(1)), [2.5, 97.5])],
            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4)}


def summary(rule: np.ndarray, empty: np.ndarray, layout: np.ndarray, has: np.ndarray, cond: np.ndarray, day: np.ndarray,
            c: dict, n_boot: int) -> dict:
    """``rule`` and ``empty``: counts with the rule on and off in every frame."""
    two_way = (layout == "two_way") | ((layout == "unknown") & (c["when_unknown"] == "two_way"))
    got = np.where(two_way[:, None], rule, empty)
    known = layout != "unknown"
    groups = {"all": np.ones(len(has), bool), "with_opposite_lane": has, "map_answered": known, **{x: cond == x for x in sorted(set(cond))}}
    return {"rule_with_map": {k: row(got[m], n_boot) for k, m in groups.items() if m.any()},
            "rule_everywhere": {k: row(rule[m], n_boot) for k, m in groups.items() if m.any()},
            "rule_with_hand_labelled_layout": row(np.where(has[:, None], rule, empty), n_boot),
            "false_lane_frames": {k: int((x[~has][:, 1] > 0).sum()) for k, x in (("rule_with_map", got), ("rule_everywhere", rule))},
            "against_rule_everywhere": T.compare(rule, got, day, n_boot)}


def run(folder: str, g: dict, tracks_path: str, osm: str) -> dict:
    c, p8, hw = g["p9_map"], g["p8_test"], tuple(g["p7_baselines"]["input_hw"])
    tracks = read_tracks(tracks_path, c["offset_east_north_m"])
    clips = {clip_time(f[:-4])[0] for f in os.listdir(folder) if re.search(r"_F_\d{6}\.npz$", f)}
    tiles = needed_tiles({k: v for k, v in tracks.items() if k in clips})
    m = load_map(osm, tiles, c)
    absent = [k for k in clips if k not in tracks]
    if absent or len(m.tiles) < len(tiles):
        raise SystemExit(f"{len(absent)} clips without a GPS entry, {len(tiles) - len(m.tiles)} of {len(tiles)} map tiles missing: "
                         "finish labelling/road_map.py gps and tiles first")
    models = {k: T.load(p8["models"][k])[0] for k in c["models"]}
    rule, empty, has, cond, where = {k: [] for k in models}, [], [], [], []
    for name, cnd, img, _, _, ok, _ in V.val_frames(folder):
        opp = V.hand_opposite(folder, name)
        for k, net in models.items():
            p = V.probs(net, img, hw, "cpu")
            rule[k].append(tp_fp_fn(rule_prediction(p[0] >= p8["models"][k]["ego"], p[1] >= p8["models"][k]["road"]), opp, ok))
        empty.append(tp_fp_fn(np.zeros_like(opp, bool), opp, ok))
        has.append(bool((opp & ok).any()))
        cond.append(cnd)
        where.append(clip_time(name))
    layout, has, cond = np.array([m.layout(tracks.get(k, np.zeros((0, 3))), t) for k, t in where]), np.array(has), np.array(cond)
    day = np.array([re.search(r"REC_\d+_\d+_\d+", k)[0] for k, _ in where])
    res = {"frames": len(has), "frames_with_opposite_lane": int(has.sum()),
           "map_answer": {f"{'opposite lane' if h else 'no opposite lane'} / {x}": n for (h, x), n in sorted(Counter(zip(has.tolist(), layout.tolist())).items())},
           "models": {k: summary(np.array(v, float), np.array(empty, float), layout, has, cond, day, c, p8["bootstrap"]) for k, v in rule.items()}}
    main = res["models"][c["models"][0]]
    checks = {"opposite_iou": main["rule_with_map"]["all"]["iou"] >= c["min_iou"],
              "beats_rule_everywhere": main["against_rule_everywhere"]["ci95"][0] > 0}
    return {**res, "main_model": c["models"][0], "checks": {k: "PASS" if v else "FAIL" for k, v in checks.items()},
            "result": "PASS" if all(checks.values()) else "FAIL"}


def main() -> None:
    at = lambda *p: os.path.join(E.ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--tracks", default=at("runs", "p9_map", "tracks.json"))
    ap.add_argument("--osm", default=at("data", "raw", "osm", "tiles"))
    a = ap.parse_args()
    dst = at("results", "p9_map_test.json")
    if a.split == "test" and os.path.exists(dst):
        raise SystemExit(f"{dst} already exists")
    with open(at("configs", "gates.yaml"), encoding="utf-8") as fh:
        g = yaml.safe_load(fh)
    res = run(T.test_folder() if a.split == "test" else at("data", "p5_val"), g, a.tracks, a.osm)
    if a.split == "val":
        from p4_labels import update_results
        update_results(at("results", "p9.json"), {"map_val": res})
    else:
        with open(dst, "w", encoding="utf-8") as fh:
            json.dump({**res, "revision": revision()}, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
