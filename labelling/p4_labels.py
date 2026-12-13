"""P4 ego-label set: rejection report, horizon check over every label, and the stratified audit.

  report: python labelling/p4_labels.py report --out runs/labels_p4
  audit:  python labelling/p4_labels.py audit  --out runs/labels_p4 --geometry 'runs/p3_geometry_meteor/*_geometry.npz' ...
  score:  python labelling/p4_labels.py score  --out runs/labels_p4

The label set itself is written by ``ego_labels.py build`` (then ``merge``). ``report`` and ``score`` write
their parts of ``results/p4.json``.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from ego_labels import IGNORE, ClipGeometry, load_gates, load_label_gates, overlay  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FRAME_REASONS = ["path_not_in_clip", "too_slow", "outside_usable", "no_scale", "unreadable", "uphill_above_horizon"]


def read_manifest(out: str) -> list[dict]:
    with open(os.path.join(out, "manifest.csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def update_results(path: str, part: dict) -> None:
    res = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            res = json.load(fh)
    res.update(part)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    os.replace(path + ".part", path)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def above_horizon_px(label: np.ndarray, hor_left: float, hor_right: float) -> int:
    """Ego pixels (value 1) above the ground horizon, a straight line through the two end rows."""
    h, w = label.shape
    hor = hor_left + (hor_right - hor_left) * np.arange(w) / max(w - 1, 1)
    return int(((label == 1) & (np.arange(h)[:, None] < hor[None, :])).sum())


def clip_rejections(rows: list[dict]) -> dict:
    """Share of candidate time failing each check (a clip can fail several), per dataset."""
    out = {}
    for ds in sorted({r["dataset"] for r in rows}):
        rs = [r for r in rows if r["dataset"] == ds]
        tot = sum(float(r["seconds"]) for r in rs)
        by = {}
        for r in rs:
            for f in filter(None, r["failed"].split(",")):
                by[f] = by.get(f, 0.0) + float(r["seconds"])
        acc = [r for r in rs if r["accepted"] == "True"]
        out[ds] = {"candidate_hours": round(tot / 3600, 2), "clips": len(rs), "accepted_clips": len(acc),
                   "accepted_share": round(sum(float(r["seconds"]) for r in acc) / tot, 3) if tot else None,
                   "failing_share_by_check": {k: round(v / tot, 3) for k, v in sorted(by.items(), key=lambda x: -x[1])}}
    return out


def cmd_report(a) -> None:
    rows = read_manifest(a.out)
    stats = []
    for p in sorted(glob.glob(os.path.join(a.out, "clips", "*.json"))):
        with open(p, encoding="utf-8") as fh:
            stats.append(json.load(fh))
    names = {r["clip"] for r in rows}
    frames = {}
    for ds in sorted({s["dataset"] for s in stats}) + ["all"]:
        ss = [s for s in stats if ds in ("all", s["dataset"])]
        n = sum(s["frames_at_stride"] for s in ss)
        frames[ds] = {"clips": len(ss), "frames_at_stride": n, "written": sum(s["written"] for s in ss),
                      "written_share": round(sum(s["written"] for s in ss) / n, 3) if n else None,
                      "dropped_share_by_reason": {k: round(sum(s[k] for s in ss) / n, 3) if n else None
                                                  for k in FRAME_REASONS},
                      "written_without_ego_px": sum(s["written_no_ego_px"] for s in ss)}
    # automated horizon check over every label written
    bad, px = [], 0
    for r in rows:
        lab = cv2.imread(os.path.join(a.out, "labels", r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
        if lab is None:
            bad.append((r["name"], -1))
            continue
        n_up = above_horizon_px(lab, float(r["hor_row_left"]), float(r["hor_row_right"]))
        if n_up:
            bad.append((r["name"], n_up))
            px += n_up
    with open(a.clips_csv, encoding="utf-8") as fh:
        crow = list(csv.DictReader(fh))
    by_cond = {c: sum(r["condition"] == c for r in rows) for c in ("day", "night")}
    part = {"label_set": {"frames": len(rows), "by_condition": by_cond,
                          "by_dataset": {d: sum(r["dataset"] == d for r in rows) for d in sorted({r["dataset"] for r in rows})},
                          "clips": len(names), "recordings": len({r["recording"] for r in rows}),
                          "stride_fps": 5},
            "rejection_report": {"clip_level_from_p3": clip_rejections(crow), "frame_level_in_accepted_clips": frames},
            "gate_no_label_above_horizon": {"frames_checked": len(rows), "frames_with_ego_above_horizon":
                                            sum(n > 0 for _, n in bad), "unreadable_labels": sum(n < 0 for _, n in bad),
                                            "pixels": px, "examples": [b for b, _ in bad[:10]],
                                            "result": "PASS" if not bad else "FAIL"}}
    update_results(a.results, part)
    print(json.dumps(part, indent=1))


# --------------------------------------------------------------------------- #
# audit
# --------------------------------------------------------------------------- #
def draw_main(rows: list[dict], n: int, rng: random.Random, min_gap_s: float = 1.0) -> list[dict]:
    """``n`` frames from ``rows``: clips take turns in a shuffled order, frames >= min_gap_s apart in a clip."""
    by = {}
    for r in rows:
        by.setdefault(r["clip"], []).append(r)
    clips = sorted(by)
    rng.shuffle(clips)
    for c in clips:
        rng.shuffle(by[c])
    out, taken = [], {c: [] for c in clips}
    while len(out) < n and any(by[c] for c in clips):
        for c in clips:
            while by[c]:
                r = by[c].pop()
                if all(abs(float(r["t_s"]) - t) >= min_gap_s for t in taken[c]):
                    taken[c].append(float(r["t_s"]))
                    out.append(r)
                    break
            if len(out) >= n:
                break
    return out


def draw_extreme(rows: list[dict], key: str, n: int, exclude: set) -> list[dict]:
    """The ``n`` frames with the largest |key|, at most one per clip."""
    out, clips = [], set()
    for r in sorted(rows, key=lambda r: -abs(float(r[key]))):
        if r["name"] in exclude or r["clip"] in clips:
            continue
        out.append(r)
        clips.add(r["clip"])
        if len(out) >= n:
            break
    return out


def draw_audit(rows: list[dict], cfg: dict, seed: int) -> list[tuple[str, dict]]:
    rng = random.Random(seed)
    main = []
    for cond in ("day", "night"):
        main += draw_main([r for r in rows if r["condition"] == cond], cfg[f"frames_{cond}"], rng)
    rng.shuffle(main)
    used = {r["name"] for r in main}
    slope = draw_extreme(rows, "path_rise_m", cfg["slope_frames"], used)
    used |= {r["name"] for r in slope}
    bump = draw_extreme(rows, "pitch_rate_dps", cfg["bump_frames"], used)
    return [("main", r) for r in main] + [("slope", r) for r in slope] + [("bump", r) for r in bump]


def cmd_audit(a) -> None:
    cfg = load_gates()["p4_label_audit"]
    lg = load_label_gates()
    rows = read_manifest(a.out)
    picks = draw_audit(rows, cfg, a.seed)
    npz = {}
    for p in sorted(set(sum((glob.glob(x) for x in a.geometry), []))):
        npz[os.path.basename(p).replace("_geometry.npz", "").split("_", 1)[1]] = p
    detector = None
    odir = os.path.join(a.out, "audit")
    os.makedirs(os.path.join(odir, "frames"), exist_ok=True)
    out_rows, tiles = [], {"main": [], "extra": []}
    geo_cache = {}
    for k, (kind, r) in enumerate(picks, 1):
        c = r["clip"]
        if c not in geo_cache:
            geo_cache.clear()
            geo_cache[c] = ClipGeometry(npz[c])
        g = geo_cache[c]
        g.h = float(r["height_m"])  # the recording median the label was built with
        i = int(np.where(g.frame_idx == int(r["frame"]))[0][0])
        if g.boxes is None and detector is None:
            from ego_labels import YoloRoadUsers
            detector = YoloRoadUsers(a.detector, a.det_conf)
        frame = cv2.imread(os.path.join(a.out, "images", r["name"] + ".jpg"))
        lab = g.label(i, lg["ego_width_m"], lg["ego_path_m"], lg["ego_max_path_s"], frame=frame, detector=detector)
        saved = cv2.imread(os.path.join(a.out, "labels", r["name"] + ".png"), cv2.IMREAD_UNCHANGED)
        same = lab is not None and bool(((lab["label"] == 1) == (saved == 1)).mean() > 0.999)
        lab = lab or {"label": saved, "raw": saved == 1, "polys": [], "hor": np.full(saved.shape[1], np.nan)}
        lab["label"] = saved  # draw exactly what training will read
        txt = f"#{k} {kind} {c} f{r['frame']} {r['condition']}"
        if kind != "main":
            txt += f" rise {float(r['path_rise_m']):+.2f}m pitch {float(r['pitch_rate_dps']):+.1f}d/s"
        img = overlay(frame, lab, txt)
        cv2.imwrite(os.path.join(odir, "frames", f"{k:03d}_{r['name']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles["main" if kind == "main" else "extra"].append(img)
        out_rows.append({"id": k, "set": kind, "name": r["name"], "dataset": r["dataset"], "clip": c,
                         "frame": r["frame"], "condition": r["condition"], "ego_px": r["ego_px"],
                         "path_rise_m": r["path_rise_m"], "pitch_rate_dps": r["pitch_rate_dps"],
                         "rebuilt_matches_saved": same,
                         "on_road": "", "on_vehicle": "", "follows_road": "", "note": ""})
    n_sheet = 0
    for kind in ("main", "extra"):
        ts = tiles[kind]
        for s in range(0, len(ts), 20):
            sheet = [cv2.resize(t, (t.shape[1] // 2, t.shape[0] // 2), interpolation=cv2.INTER_AREA) for t in ts[s:s + 20]]
            while len(sheet) % 4:
                sheet.append(np.zeros_like(sheet[0]))
            n_sheet += 1
            cv2.imwrite(os.path.join(odir, f"sheet_{n_sheet:02d}_{kind}.jpg"),
                        np.vstack([np.hstack(sheet[q:q + 4]) for q in range(0, len(sheet), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(odir, "audit.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    m = [r for r in out_rows if r["set"] == "main"]
    print(f"{len(m)} main frames ({sum(r['condition'] == 'day' for r in m)} day / "
          f"{sum(r['condition'] == 'night' for r in m)} night, {len({r['clip'] for r in m})} clips), "
          f"{len(out_rows) - len(m)} slope/bump frames -> {odir}")
    print(f"rebuilt label differs from the saved one on {sum(not r['rebuilt_matches_saved'] for r in out_rows)} frames "
          "(METEOR: expect 0; Bengaluru can differ slightly, YOLO reruns on the saved JPEG)")
    print("Fill on_road / on_vehicle (main) and follows_road (slope, bump) with 1/0, then run score.")


# --------------------------------------------------------------------------- #
# score
# --------------------------------------------------------------------------- #
def score(rows: list[dict], lg: dict, cfg: dict) -> dict:
    def val(r, k):
        return r[k].strip()
    main = [r for r in rows if r["set"] == "main"]
    empty = [r["id"] for r in main if int(r["ego_px"]) == 0]
    unseen = [r["id"] for r in main if val(r, "on_road") == "-" and val(r, "on_vehicle") == "-"]
    judged = [r for r in main if r["id"] not in empty and r["id"] not in unseen]
    if any(val(r, "on_road") not in ("0", "1") or val(r, "on_vehicle") not in ("0", "1") for r in judged):
        raise ValueError("main rows need on_road / on_vehicle = 0 or 1 (or '-' in both: not judgeable)")
    n = len(judged)
    road = sum(val(r, "on_road") == "1" for r in judged)
    veh = sum(val(r, "on_vehicle") == "1" for r in judged)
    road_100, veh_100 = 100.0 * road / n, 100.0 * veh / n
    extra_all = [r for r in rows if r["set"] != "main"]
    extra_empty = [r["id"] for r in extra_all if int(r["ego_px"]) == 0]   # nothing to judge, as in the main set
    extra = [r for r in extra_all if r["id"] not in extra_empty]
    if any(val(r, "follows_road") not in ("0", "1") for r in extra):
        raise ValueError("slope / bump rows need follows_road = 0 or 1")
    fol = sum(val(r, "follows_road") == "1" for r in extra)
    by_cond = {c: {"frames": sum(r["condition"] == c for r in judged),
                   "on_road": sum(r["condition"] == c and val(r, "on_road") == "1" for r in judged),
                   "on_vehicle": sum(r["condition"] == c and val(r, "on_vehicle") == "1" for r in judged)}
               for c in ("day", "night")}
    main_ok = road_100 >= lg["min_ego_on_road_out_of_100"] and veh_100 <= lg["max_ego_on_obstacle_out_of_100"]
    ext_ok = bool(extra) and fol / len(extra) >= cfg["min_follows_road_fraction"]
    return {"gate_ego_on_road": {"judged": n, "on_road": road, "on_vehicle": veh, "on_road_per_100": round(road_100, 1),
                                 "on_vehicle_per_100": round(veh_100, 1), "by_condition": by_cond,
                                 "not_scored_no_ego_px": empty, "not_scored_unjudgeable": unseen,
                                 "min_on_road_per_100": lg["min_ego_on_road_out_of_100"],
                                 "max_on_vehicle_per_100": lg["max_ego_on_obstacle_out_of_100"],
                                 "result": "PASS" if main_ok else "FAIL"},
            "gate_slope_and_bump": {"frames": len(extra), "follows_road": fol,
                                    "slope": {"frames": sum(r["set"] == "slope" for r in extra),
                                              "follows_road": sum(r["set"] == "slope" and val(r, "follows_road") == "1" for r in extra)},
                                    "bump": {"frames": sum(r["set"] == "bump" for r in extra),
                                             "follows_road": sum(r["set"] == "bump" and val(r, "follows_road") == "1" for r in extra)},
                                    "not_scored_no_ego_px": extra_empty,
                                    "min_fraction": cfg["min_follows_road_fraction"],
                                    "result": "PASS" if ext_ok else "FAIL"}}


def cmd_score(a) -> None:
    with open(os.path.join(a.out, "audit", "audit.csv"), encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    try:
        part = score(rows, load_label_gates(), load_gates()["p4_label_audit"])
    except ValueError as e:
        raise SystemExit(str(e))
    update_results(a.results, part)
    print(json.dumps(part, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", default="runs/labels_p4")
    r.add_argument("--clips-csv", default=os.path.join(ROOT, "results", "p3_clips.csv"))
    r.add_argument("--results", default=os.path.join(ROOT, "results", "p4.json"))
    u = sub.add_parser("audit")
    u.add_argument("--out", default="runs/labels_p4")
    u.add_argument("--geometry", nargs="+", required=True)
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--detector", default="yolo11m.pt")
    u.add_argument("--det-conf", type=float, default=0.25)
    s = sub.add_parser("score")
    s.add_argument("--out", default="runs/labels_p4")
    s.add_argument("--results", default=os.path.join(ROOT, "results", "p4.json"))
    a = ap.parse_args()
    {"report": cmd_report, "audit": cmd_audit, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
