"""P5 hand-label set: held-out videos, day/night tags per clip, and the frame draw.

  fetch:  python labelling/p5_testset.py fetch             # held-out METEOR videos, by range reads from Hugging Face
  sheet:  python labelling/p5_testset.py sheet             # one thumbnail per clip -> runs/p5/conditions + results/clip_conditions.csv
  draw:   python labelling/p5_testset.py draw              # ordered frames for hand labelling -> data/p5_val, data/p5_test

Held-out clips are the P2 hold-out (within 20 min of an evaluation clip; never trained on). Most of them have
no geometry of their own. The mount is rigid within a session (P3), so a held-out clip is rendered and its
ground plane taken from its session's reference clip: the Plan C-accepted clip whose camera height is
nearest the session median; the height is the session median.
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
from ego_labels import ClipGeometry, MeteorBoxes, brightness, horizon_rows, load_gates, load_label_gates  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MET = "data/raw/meteor/extracted/METEOR_Dataset"
RAW = f"{MET}/Raw Videos"
XML = f"{MET}/Frame XML Annotations"
P1_GEOMETRY = ["runs/p1_geometry_labels/*_geometry.npz", "runs/p1_geometry_oncoming/*_geometry.npz",
               "runs/p1_geometry_evalnight/*_geometry.npz"]
P1_FRAME_SETS = ["data/p1_test3/order.csv", "data/p1_eval/order.csv", "data/p1_eval_night/order.csv"]
FPS = 30.0


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def heldout_clips(inventory: str) -> list[str]:
    """P2 hold-out METEOR clips that decode and have annotations (boxes are the ignore regions)."""
    return sorted(r["clip"] for r in read_csv(inventory)
                  if r["dataset"] == "meteor" and r["holdout"] == "True" and not r["error"]
                  and r["xml_frames"] not in ("", "0"))


# --------------------------------------------------------------------------- #
# fetch
# --------------------------------------------------------------------------- #
def cmd_fetch(a) -> None:
    from extract_meteor_split import chunk_sources, extract_clips
    clips = heldout_clips(a.inventory)
    res = extract_clips(chunk_sources(a.chunk_glob), clips, a.raw_dir, log=lambda m: print(m, flush=True))
    n = {k: sum(v == k for v in res.values()) for k in ("on_disk", "unpacked", "not_in_archive")}
    print(f"{len(clips)} held-out clips: {n}")


# --------------------------------------------------------------------------- #
# session view: a held-out clip seen through its session's reference geometry
# --------------------------------------------------------------------------- #
def session_refs(clips: list[str], geometry: list[str], gap_min: float) -> dict[str, tuple[str, float]]:
    """clip -> (reference geometry npz, session median height) for every clip whose session has an
    accepted geometry. Sessions as in P3 (start gaps <= gap_min)."""
    from p1_meteor_train_clips import sessions
    from p3_geometry import accepted
    acc = {}
    for p in sorted(set(sum((glob.glob(x) for x in geometry), []))):
        c = os.path.basename(p).replace("meteor_", "", 1).replace("_geometry.npz", "")
        rep_path = p.replace("_geometry.npz", "_p1_geometry_report.json")
        if c in acc or not os.path.exists(rep_path):
            continue
        with open(rep_path, encoding="utf-8") as fh:
            rep = json.load(fh)
        if accepted(rep)[0] and rep.get("cam_height_m") is not None:
            acc[c] = (p, float(rep["cam_height_m"]))
    out = {}
    for sess in sessions(sorted(set(clips) | set(acc)), gap_min):
        have = [c for c in sess if c in acc]
        if not have:
            continue
        h_med = float(np.median([acc[c][1] for c in have]))
        ref = min(have, key=lambda c: (abs(acc[c][1] - h_med), c))
        for c in sess:
            if c in clips:
                out[c] = (acc[ref][0], h_med)
    return out


def session_view(clip: str, ref_npz: str, height: float, raw_dir: str = RAW, xml_dir: str = XML) -> ClipGeometry:
    """ClipGeometry of ``clip`` built on the reference clip's lens remap, pitch and ground normal. Poses
    are not used: pose index = video frame number."""
    g = ClipGeometry(ref_npz)
    g.clip, g.h = clip, height
    g.video = os.path.join(raw_dir, clip + ".MP4")
    zp = os.path.join(xml_dir, clip + ".zip")
    g.boxes = MeteorBoxes(zp) if os.path.exists(zp) else None
    cap = cv2.VideoCapture(g.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    g.frame_idx = np.arange(n)
    g.ts = g.frame_idx / FPS
    g.ref_clip = os.path.basename(ref_npz).replace("meteor_", "", 1).replace("_geometry.npz", "")
    return g


def middle_frame(video: str, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray | None:
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ok, f = cap.read()
    cap.release()
    return cv2.remap(f, map_x, map_y, cv2.INTER_LINEAR) if ok else None


# --------------------------------------------------------------------------- #
# sheet: day/night by eye, one thumbnail per clip
# --------------------------------------------------------------------------- #
def tile(img: np.ndarray, text: str, w: int = 320) -> np.ndarray:
    t = cv2.resize(img, (w, int(round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (w, 20), (0, 0, 0), -1)
    cv2.putText(t, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def write_sheets(tiles: list[np.ndarray], out_dir: str, per_sheet: int = 30, cols: int = 5) -> int:
    n = 0
    for s in range(0, len(tiles), per_sheet):
        ts = tiles[s:s + per_sheet]
        while len(ts) % cols:
            ts.append(np.zeros_like(ts[0]))
        n += 1
        cv2.imwrite(os.path.join(out_dir, f"sheet_{n:02d}.jpg"),
                    np.vstack([np.hstack(ts[r:r + cols]) for r in range(0, len(ts), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return n


def cmd_sheet(a) -> None:
    if os.path.exists(a.csv):
        raise SystemExit(f"{a.csv} exists (it may hold your tags): move it away to regenerate")
    night = load_label_gates()["night_brightness_max"]
    rows, tiles = [], []
    # training clips: the middle labelled frame of each P4 clip (already in the virtual view)
    by = {}
    for r in read_csv(os.path.join(a.labels, "manifest.csv")):
        by.setdefault(r["clip"], []).append(r)
    for c in sorted(by):
        r = by[c][len(by[c]) // 2]
        img = cv2.imread(os.path.join(a.labels, "images", r["name"] + ".jpg"))
        b = brightness(img, np.ones(img.shape[:2], bool))
        rows.append({"id": len(rows) + 1, "dataset": r["dataset"], "clip": c, "set": "train",
                     "brightness_tag": "night" if b <= night else "day", "condition": ""})
        tiles.append((img, rows[-1]))
    # held-out clips: the middle video frame through the session view
    clips = [c for c in heldout_clips(a.inventory) if os.path.exists(os.path.join(a.raw_dir, c + ".MP4"))]
    gap = float(load_gates()["data_selection"]["meteor_recording_gap_min"])
    refs = session_refs(clips, a.geometry, gap)
    maps = {}
    for c in clips:
        if c not in refs:
            print(f"{c}: no accepted clip in its session; not used")
            continue
        ref = refs[c][0]
        if ref not in maps:
            z = np.load(ref)
            maps[ref] = (z["map_x"], z["map_y"], z["valid_mask"])
        mx, my, valid = maps[ref]
        img = middle_frame(os.path.join(a.raw_dir, c + ".MP4"), mx, my)
        if img is None:
            print(f"{c}: video unreadable; not used")
            continue
        b = brightness(img, valid)
        rows.append({"id": len(rows) + 1, "dataset": "meteor", "clip": c, "set": "heldout",
                     "brightness_tag": "night" if b <= night else "day", "condition": ""})
        tiles.append((img, rows[-1]))
    os.makedirs(a.out, exist_ok=True)
    n = write_sheets([tile(img, f"#{r['id']} {r['set']} {r['brightness_tag']}  {r['clip'][-24:]}") for img, r in tiles], a.out)
    for r in rows:
        r["condition"] = r["brightness_tag"]  # pre-filled: correct only the wrong ones
    with open(a.csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips ({sum(r['set'] == 'train' for r in rows)} train, {sum(r['set'] == 'heldout' for r in rows)} "
          f"held-out) on {n} sheets in {a.out}; tags pre-filled from brightness in {a.csv}")
    print("Fix the 'condition' column (day or night: what most of the clip looks like) where the tag is wrong.")


# --------------------------------------------------------------------------- #
# draw: the ordered frames for hand labelling
# --------------------------------------------------------------------------- #
def split_blocks(clips_by_cond: dict[str, list[str]], block: int, share: float, seed: int) -> dict[str, str]:
    """clip -> "val" | "test": per condition, time-ordered clips cut into blocks of ``block`` consecutive
    clips (smaller blocks when a condition has few clips, so it still has >= 5 blocks); a seeded ``share``
    of the blocks (at least one) goes to validation, so validation and test never share a clip and rarely
    a stretch of road."""
    rng = random.Random(seed)
    out = {}
    for cond in sorted(clips_by_cond):
        cs = sorted(clips_by_cond[cond])
        b = max(1, min(block, len(cs) // 5))
        blocks = [cs[k:k + b] for k in range(0, len(cs), b)]
        idx = list(range(len(blocks)))
        rng.shuffle(idx)
        n_val = max(1, int(round(share * len(blocks)))) if len(blocks) > 1 else 0
        for j, b in enumerate(blocks):
            for c in b:
                out[c] = "val" if j in idx[:n_val] else "test"
    return out


def candidates(duration_s: float, step: float, future_s: float, taken: list[float], gap: float) -> list[float]:
    """Candidate times in a clip: every ``step`` s, a future view inside the clip, ``gap`` s from taken times."""
    out, t = [], 1.0
    while t + future_s <= duration_s - 0.5:
        if all(abs(t - u) >= gap for u in taken):
            out.append(round(t, 2))
        t += step
    return out


def order_stratum(cands: dict[str, list[tuple[float, bool]]], n: int, per_clip: int, onc_share: float,
                  rng: random.Random) -> list[tuple[str, float, bool]]:
    """Up to ``n`` (clip, t, oncoming) in draw order: clips take turns (at most ``per_clip`` each); an
    oncoming-screened candidate is taken whenever the running oncoming share is below ``onc_share``."""
    clips = sorted(cands)
    rng.shuffle(clips)
    pools = {}
    for c in clips:
        on = [x for x in cands[c] if x[1]]
        off = [x for x in cands[c] if not x[1]]
        rng.shuffle(on)
        rng.shuffle(off)
        pools[c] = (on, off)
    used = {c: 0 for c in clips}
    out, n_on = [], 0
    while len(out) < n:
        progress = False
        for c in clips:
            if len(out) >= n or used[c] >= per_clip:
                continue
            on, off = pools[c]
            want_on = n_on < onc_share * (len(out) + 1)
            src = on if (want_on and on) or not off else off
            if not src:
                continue
            t, flag = src.pop()
            out.append((c, t, flag))
            n_on += flag
            used[c] += 1
            progress = True
        if not progress:
            break
    return out


def cmd_draw(a) -> None:
    cfg = load_gates()["p5_hand_labels"]
    from meteor_oncoming_screen import oncoming_tracks
    tags = {r["clip"]: r["condition"].strip() for r in read_csv(a.conditions) if r["set"] == "heldout"}
    inv = {r["clip"]: r for r in read_csv(a.inventory)}
    clips = [c for c in heldout_clips(a.inventory) if c in tags and os.path.exists(os.path.join(a.raw_dir, c + ".MP4"))]
    gap = float(load_gates()["data_selection"]["meteor_recording_gap_min"])
    refs = session_refs(clips, a.geometry, gap)
    clips = [c for c in clips if c in refs]
    taken: dict[str, list[float]] = {}
    for p in a.exclude_order:
        for r in read_csv(p):
            taken.setdefault(r["clip"], []).append(float(r["t_s"]))
    by_cond: dict[str, list[str]] = {}
    for c in clips:
        by_cond.setdefault(tags[c], []).append(c)
    split = split_blocks(by_cond, cfg["val_block_clips"], cfg["val_block_share"], cfg["seed"])
    cands: dict[tuple[str, str], dict[str, list[tuple[float, bool]]]] = {}
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        tracks = dict(zip(clips, pool.map(oncoming_tracks, [os.path.join(a.xml_dir, c + ".zip") for c in clips])))
    for c in clips:
        right = [(t0, t1) for t0, t1, x in (tracks[c] or []) if x > 0.9]  # keep-left: oncoming passes on the right
        ts = candidates(float(inv[c]["duration_s"]), cfg["frame_step_s"], cfg["future_s"], taken.get(c, []),
                        cfg["exclude_gap_s"])
        cands.setdefault((split[c], tags[c]), {})[c] = [(t, any(t0 <= t <= t1 for t0, t1 in right)) for t in ts]
    rng = random.Random(cfg["seed"])
    # 1) the draw order, fixed before any frame is read
    plan = []
    for sp in ("val", "test"):
        out = a.out_prefix + sp
        if os.path.exists(os.path.join(out, "order.csv")):
            raise SystemExit(f"{out}/order.csv exists: the draw is fixed once made")
        k = 0
        for cond, quota in cfg["quotas"][sp].items():
            pool = cands.get((sp, cond), {})
            # few clips (dusk): allow just enough frames per clip to fill the reserve
            per_clip = max(cfg["per_clip"], -(-cfg["reserve"] * quota // max(1, len(pool))))
            got = order_stratum(pool, cfg["reserve"] * quota, per_clip, cfg["oncoming_share_in_order"], rng)
            if len(got) < quota:
                print(f"{sp} {cond}: only {len(got)} candidates for a quota of {quota}")
            for c, t, flag in got:
                k += 1
                plan.append({"order": k, "split": sp, "clip": c, "t_s": t, "condition": cond, "oncoming_screen": int(flag)})
    # 2) frames, one decode per clip
    rows = []
    by_clip: dict[str, list[dict]] = {}
    for r in plan:
        by_clip.setdefault(r["clip"], []).append(r)
    for n_c, (c, rs) in enumerate(sorted(by_clip.items()), 1):
        ref, h = refs[c]
        g = session_view(c, ref, h, a.raw_dir, a.xml_dir)
        want = {}
        for r in rs:
            r["frame"] = int(round(r["t_s"] * FPS))
            want[r["frame"]] = None
            want[int(round((r["t_s"] + cfg["future_s"]) * FPS))] = None
        frames = dict(g.iter_frames(sorted(want)))
        for r in rs:
            i, j = r["frame"], int(round((r["t_s"] + cfg["future_s"]) * FPS))
            frame, fut = frames.get(i), frames.get(j)
            if frame is None or fut is None:
                print(f"{c} t={r['t_s']}: frame unreadable; not drawn")
                continue
            out = a.out_prefix + r["split"]
            os.makedirs(out, exist_ok=True)
            name = f"{r['split']}_{r['order']:03d}_{c}_{i:06d}"
            obst, hood, _ = g.obstacle_mask(i)
            cv2.imwrite(os.path.join(out, name + ".jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(out, name + "_future.jpg"), cv2.resize(fut, (g.W // 2, g.H // 2)),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            np.savez_compressed(os.path.join(out, name + ".npz"), K=g.K, n_up=g.n_up, h=np.float64(g.h),
                                valid=g.valid, obstacle=obst, hood=hood, rows=g.rows,
                                horizon=horizon_rows(g.n_up, g.K, g.W))
            rows.append({**r, "name": name, "brightness": round(brightness(frame, g.valid), 1),
                         "height_m": round(h, 3), "ref_clip": g.ref_clip})
        print(f"[{n_c}/{len(by_clip)}] {c}: {len(rs)} frames", flush=True)
    cols = ["order", "name", "split", "clip", "frame", "t_s", "condition", "oncoming_screen", "brightness",
            "height_m", "ref_clip"]
    for sp in ("val", "test"):
        rs = sorted((r for r in rows if r["split"] == sp), key=lambda r: r["order"])
        out = a.out_prefix + sp
        with open(os.path.join(out, "order.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rs)
        print(f"{sp}: {len(rs)} ordered frames ({ {c: sum(r['condition'] == c for r in rs) for c in cfg['quotas'][sp]} }, "
              f"{sum(r['oncoming_screen'] for r in rs)} oncoming-screened) from {len({r['clip'] for r in rs})} clips -> {out}")


# --------------------------------------------------------------------------- #
# check, agreement, lockbox
# --------------------------------------------------------------------------- #
def scored_mask(z) -> np.ndarray:
    """Pixels that count when comparing labels: valid source pixels above the cropped bottom band, not on
    road users or the bonnet (the same ignore regions as the auto-labels)."""
    m = z["valid"] & ~z["obstacle"] & ~z["hood"]
    m[int(z["rows"][1]):] = False
    return m


def iou(a: np.ndarray, b: np.ndarray) -> float | None:
    u = int((a | b).sum())
    return None if u == 0 else float((a & b).sum()) / u


def agreement(frames_dir: str) -> dict:
    from hand_label_p5 import decode
    first = json.load(open(os.path.join(frames_dir, "hand", "log.json"), encoding="utf-8"))
    second = json.load(open(os.path.join(frames_dir, "hand_repeat", "log.json"), encoding="utf-8"))
    order_p = os.path.join(frames_dir, "order.csv")
    order = {r["name"]: r["condition"] for r in read_csv(order_p)} if os.path.exists(order_p) else {}
    per = {"road": [], "ego": [], "opposite": []}
    by_cond: dict[str, dict[str, list[float]]] = {}
    both = [n for n, v in second.items() if v["status"] == "labelled" and first.get(n, {}).get("status") == "labelled"]
    for n in both:
        sm = scored_mask(np.load(os.path.join(frames_dir, n + ".npz")))
        a = decode(cv2.imread(os.path.join(frames_dir, "hand", n + ".png"), cv2.IMREAD_UNCHANGED))
        b = decode(cv2.imread(os.path.join(frames_dir, "hand_repeat", n + ".png"), cv2.IMREAD_UNCHANGED))
        for k in per:
            v = iou(a[k] & sm, b[k] & sm)
            if v is not None:  # opposite: only frames where either pass drew it
                per[k].append(v)
                by_cond.setdefault(order.get(n, "?"), {}).setdefault(k, []).append(v)
    cfg = load_gates()["p5_hand_labels"]["min_agreement_iou"]
    out = {"frames": len(both), "skipped_in_repeat": sum(v["status"] != "labelled" for v in second.values()),
           "oncoming_flag_agree": f"{sum(first[n]['oncoming'] == second[n]['oncoming'] for n in both)}/{len(both)}",
           "mean_iou_by_condition": {c: {k: {"frames": len(v), "mean_iou": round(float(np.mean(v)), 3)}
                                         for k, v in d.items()} for c, d in sorted(by_cond.items())},
           "kind": "self-agreement (one labeller, blind relabel in a later session)"}
    for k, v in per.items():
        out[k] = {"frames": len(v), "mean_iou": round(float(np.mean(v)), 3) if v else None,
                  "min_iou": round(float(np.min(v)), 3) if v else None, "threshold": cfg[k],
                  "result": ("PASS" if np.mean(v) >= cfg[k] else "FAIL") if v else "NA"}
    out["result"] = "PASS" if all(out[k]["result"] == "PASS" for k in per) else "FAIL"
    return out


def label_status(frames_dir: str, quotas: dict[str, int]) -> dict:
    log_p = os.path.join(frames_dir, "hand", "log.json")
    done = json.load(open(log_p, encoding="utf-8")) if os.path.exists(log_p) else {}
    lab = {n: v for n, v in done.items() if v["status"] == "labelled"}
    order_p = os.path.join(frames_dir, "order.csv")
    order = read_csv(order_p) if os.path.exists(order_p) else []
    # a condition is finished when its quota is labelled, or when every frame drawn for it has been seen
    # (labelled or skipped): the draw holds no more frames for it
    left = {c: sum(r["condition"] == c and r["name"] not in done for r in order) for c in quotas}
    n_lab = {c: sum(v["condition"] == c for v in lab.values()) for c in quotas}
    return {"labelled": n_lab, "quotas": quotas,
            "exhausted": sorted(c for c in quotas if n_lab[c] < quotas[c] and left[c] == 0),
            "complete": all(n_lab[c] >= q or left[c] == 0 for c, q in quotas.items()),
            "oncoming": sum(v["oncoming"] for v in lab.values()),
            "skipped": {n: v["reason"] for n, v in done.items() if v["status"] == "skipped"}}


def cmd_check(a) -> None:
    cfg = load_gates()["p5_hand_labels"]
    st = {sp: label_status(a.prefix + sp, cfg["quotas"][sp]) for sp in ("val", "test")}
    n_onc = st["val"]["oncoming"] + st["test"]["oncoming"]
    part = {"hand_labels": {**st, "oncoming_total": n_onc, "min_oncoming": cfg["min_oncoming_frames"],
                            "oncoming_ok": n_onc >= cfg["min_oncoming_frames"]}}
    if os.path.exists(os.path.join(a.prefix + "test", "hand_repeat", "log.json")):
        part["agreement"] = agreement(a.prefix + "test")
    from p4_labels import update_results
    update_results(a.results, part)
    print(json.dumps(part, indent=1))


def sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_lockbox(a) -> None:
    """Hash every test file (images, geometry, hand labels, order, log) and move the test set into the
    lockbox. The hashes go to results/p5_lockbox.json, which is committed."""
    import shutil
    cfg = load_gates()["p5_hand_labels"]
    src = a.prefix + "test"
    st = label_status(src, cfg["quotas"]["test"])
    if not st["complete"]:
        raise SystemExit(f"test labels incomplete: {st['labelled']} of {st['quotas']}")
    files = sorted(os.path.relpath(os.path.join(d, f), src) for d, _, fs in os.walk(src) for f in fs)
    hashes = {f: sha256(os.path.join(src, f)) for f in files}
    dst = os.path.join(a.lockbox, os.path.basename(src))
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists")
    os.makedirs(a.lockbox, exist_ok=True)
    shutil.move(src, dst)
    if {f: sha256(os.path.join(dst, f)) for f in files} != hashes:
        raise SystemExit("hashes changed during the move")
    with open(a.hashes, "w", encoding="utf-8") as fh:
        json.dump({"folder": os.path.relpath(dst, ROOT) if os.path.isabs(dst) else dst, "files": len(hashes),
                   "sha256": hashes}, fh, indent=1)
    print(f"{len(hashes)} test files hashed -> {a.hashes}; test set moved to {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--inventory", default=os.path.join(ROOT, "results", "p2_inventory.csv"))
    f.add_argument("--chunk-glob", default="remote")
    f.add_argument("--raw-dir", default=RAW)
    s = sub.add_parser("sheet")
    s.add_argument("--inventory", default=os.path.join(ROOT, "results", "p2_inventory.csv"))
    s.add_argument("--labels", default="runs/labels_p4")
    s.add_argument("--geometry", nargs="+", default=P1_GEOMETRY)
    s.add_argument("--raw-dir", default=RAW)
    s.add_argument("--out", default="runs/p5/conditions")
    s.add_argument("--csv", default=os.path.join(ROOT, "results", "clip_conditions.csv"))
    d = sub.add_parser("draw")
    d.add_argument("--inventory", default=os.path.join(ROOT, "results", "p2_inventory.csv"))
    d.add_argument("--conditions", default=os.path.join(ROOT, "results", "clip_conditions.csv"))
    d.add_argument("--geometry", nargs="+", default=P1_GEOMETRY)
    d.add_argument("--raw-dir", default=RAW)
    d.add_argument("--xml-dir", default=XML)
    d.add_argument("--exclude-order", nargs="*", default=P1_FRAME_SETS)
    d.add_argument("--out-prefix", default="data/p5_")
    d.add_argument("--workers", type=int, default=4)
    c = sub.add_parser("check")
    c.add_argument("--prefix", default="data/p5_")
    c.add_argument("--results", default=os.path.join(ROOT, "results", "p5.json"))
    lb = sub.add_parser("lockbox")
    lb.add_argument("--prefix", default="data/p5_")
    lb.add_argument("--lockbox", default="data/lockbox")
    lb.add_argument("--hashes", default=os.path.join(ROOT, "results", "p5_lockbox.json"))
    a = ap.parse_args()
    {"fetch": cmd_fetch, "sheet": cmd_sheet, "draw": cmd_draw, "check": cmd_check, "lockbox": cmd_lockbox}[a.cmd](a)


if __name__ == "__main__":
    main()
