"""One fixed lens for every METEOR clip (Thinkware F800 dashcams, 1920x1080).

  shape : straight edges pooled over a seeded clip sample -> the lens valley (best k1 per focal);
          straightness fixes the lens shape but not its scale (lens_model.py).
  scale : on turn-rich clips, image yaw vs GPS course change -> the focal (lens_scale.py),
          iterated until the focal stops moving; writes the final lens json.

Both write diagnostics next to their json. Runs on the VM from the repo root (.venv-geo; no GPU).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

from camera_norm import build_virtual_K
from lens_model import build_lens_remap, edge_chains, fit_lens_valley, lens_fov_deg, lens_on_valley
from lens_scale import clip_yaw_steps, clip_yaw_track, yaw_slope_vs_gps
from meteor_find_turn_clips import clip_gps, drop_glitches
from p1_metrics import ecef_course_fn, gps_track_from_positions

SRC_W, SRC_H = 1920, 1080
VALID_ROWS_FRAC = 0.80   # the bonnet of either car sits below ~0.83 H
CONVERGED_REL = 0.01     # the per-iteration focal jitters ~0.5% (synthetic); stop inside 1%


def list_clips(video_dir: str, clips: list[str], n: int, seed: int) -> list[str]:
    if clips:
        return clips
    pool = sorted(os.path.splitext(f)[0] for f in os.listdir(video_dir)
                  if f.endswith(".MP4") and not f.startswith("REC_1970"))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=min(n, len(pool)), replace=False).tolist())


def read_frames_at(video: str, frame_ids: list[int]) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video)
    out = []
    for fid in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
        ok, fr = cap.read()
        if ok:
            out.append(fr)
    cap.release()
    return out


def read_frames_fps(video: str, fps: float, max_sec: float) -> tuple[list[np.ndarray], np.ndarray]:
    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / fps)))
    frames, ts, i = [], [], 0
    while i < max_sec * src_fps:
        if i % step == 0:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
            ts.append(i / src_fps)
        elif not cap.grab():
            break
        i += 1
    cap.release()
    return frames, np.array(ts)


def valid_mask() -> np.ndarray:
    m = np.zeros((SRC_H, SRC_W), dtype=bool)
    m[8: int(SRC_H * VALID_ROWS_FRAC), 8: SRC_W - 8] = True
    return m


# --------------------------------------------------------------------------- #
def cmd_shape(a) -> None:
    clips = list_clips(a.video_dir, a.clips, a.n_clips, a.seed)
    mask = valid_mask()
    chains, owner, keep_frames = [], [], []
    for ci, c in enumerate(clips):
        video = os.path.join(a.video_dir, c + ".MP4")
        n_total = int(cv2.VideoCapture(video).get(cv2.CAP_PROP_FRAME_COUNT)) or 1800
        ids = np.linspace(0.12, 0.88, a.frames_per_clip) * (n_total - 1)
        frames = read_frames_at(video, ids.astype(int).tolist())
        for fr in frames:
            ch = edge_chains(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), mask)
            chains.append(ch)
            owner += [ci] * len(ch)
        if frames:
            keep_frames.append((c, frames[len(frames) // 2]))
        print(f"{c}: {len(frames)} frames, {sum(len(x) for x in chains[-len(frames):])} chains", flush=True)
    chains = np.concatenate(chains)
    owner = np.array(owner)
    c0 = ((SRC_W - 1) / 2.0, (SRC_H - 1) / 2.0)
    r_max = float(np.hypot(SRC_W, SRC_H) / 2.0)
    shape = fit_lens_valley(chains, c0, r_max)
    sel = shape.pop("selected")
    vf = np.array(shape["valley_f"])
    f_ref = float(np.clip(a.f_ref, vf[0], vf[-1]))
    ref = lens_on_valley(shape, f_ref)

    # Shape consistency: the per-clip best k1 at f_ref (two cars, one lens model -> one k1).
    from lens_model import _error_table, _trimmed  # noqa: PLC0415 - internal diagnostics
    kg = ref["k1"] + np.linspace(-0.08, 0.08, 81)
    per_clip = {}
    for ci, c in enumerate(clips):
        ch = chains[sel & (owner == ci)]
        if len(ch) < 15:
            continue
        cost = _trimmed(_error_table(ch, np.array([f_ref]), kg, 0.0, c0, r_max)[0], shape["keep"])
        per_clip[c] = {"k1_at_f_ref": round(float(kg[int(np.argmin(cost))]), 4), "chains": int(len(ch))}
    k1s = np.array([v["k1_at_f_ref"] for v in per_clip.values()])
    shape.update({
        "clips": clips, "frames_per_clip": a.frames_per_clip, "f_ref": f_ref, "k1_at_f_ref": round(ref["k1"], 5),
        "per_clip": per_clip,
        "per_clip_k1_median": round(float(np.median(k1s)), 4) if len(k1s) else None,
        "per_clip_k1_iqr": round(float(np.subtract(*np.percentile(k1s, [75, 25]))), 4) if len(k1s) else None,
    })
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "shape.json"), "w", encoding="utf-8") as fh:
        json.dump(shape, fh, indent=1)

    # Visual check: a wide pinhole view must show straight poles / building edges for any focal on the
    # valley (the scale only zooms it). Left: source with used (green) / rejected (red) chains.
    Kw = build_virtual_K(1280, 720, 110.0)
    mx, my = build_lens_remap(Kw, (1280, 720), ref, (SRC_W, SRC_H))
    for c, fr in keep_frames[: a.n_montage]:
        vis = fr.copy()
        ci = clips.index(c)
        for ch, s in zip(chains[owner == ci], sel[owner == ci]):
            cv2.polylines(vis, [ch.astype(np.int32)], False, (0, 220, 0) if s else (0, 0, 230), 2)
        left = cv2.resize(vis, (1280, 720))
        right = cv2.remap(fr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        cv2.imwrite(os.path.join(a.out_dir, f"shape_{c}.jpg"), np.hstack([left, right]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"valley f [{vf[0]:.0f}, {vf[-1]:.0f}] px, cost spread {shape['cost_spread_rel']}; chains used "
          f"{shape['n_chains_used']}/{shape['n_chains']}; k1 at f_ref={f_ref:.0f}: {ref['k1']:+.4f} "
          f"(per-clip median {shape['per_clip_k1_median']}, IQR {shape['per_clip_k1_iqr']}, {len(per_clip)} clips)")


# --------------------------------------------------------------------------- #
def clip_track(zip_path: str):
    t, xyz = clip_gps(zip_path)
    t, xyz, kept = drop_glitches(t, xyz)
    if len(t) < 10:
        return None, kept
    return gps_track_from_positions(t, xyz, course_fn=ecef_course_fn(t, xyz)), kept


def cmd_scale(a) -> None:
    with open(a.shape, encoding="utf-8") as fh:
        shape = json.load(fh)
    vf = shape["valley_f"]
    f_a = float(np.clip(a.f_start or shape.get("f_ref", 1000.0), vf[0], vf[-1]))
    Kv = build_virtual_K(960, 544, 60.0)
    mask = np.ones((544, 960), dtype=bool)
    mask[int(544 * 0.92):] = False
    data = {}
    for c in a.clips:
        zpath, video = os.path.join(a.xml_dir, c + ".zip"), os.path.join(a.video_dir, c + ".MP4")
        if not (os.path.exists(zpath) and os.path.exists(video)):
            print(f"{c}: skipped (xml {'ok' if os.path.exists(zpath) else 'missing'}, "
                  f"video {'ok' if os.path.exists(video) else 'missing'})")
            continue
        track, kept = clip_track(zpath)
        if track is None:
            print(f"{c}: skipped (gps kept {kept:.2f}, < 10 fixes)")
            continue
        data[c] = (track, video)  # frames are re-decoded per iteration: 12 cached clips would not fit in 15 GiB
    history, rows = [], {}
    for it in range(a.iters):
        lens = lens_on_valley(shape, f_a)
        mx, my = build_lens_remap(Kv, (960, 544), lens, (SRC_W, SRC_H))
        rows = {}
        for c, (track, video) in data.items():
            frames, ts = read_frames_fps(video, a.fps, a.max_sec)
            gv = [cv2.remap(g, mx, my, cv2.INTER_LINEAR) for g in frames]
            del frames
            te, steps, inl = clip_yaw_steps(gv, ts, Kv, mask, stride=int(round(a.fps)))
            tt, cum = clip_yaw_track(te, steps)
            r = yaw_slope_vs_gps(tt, cum, track, max_lag_s=a.max_lag)
            r["failed_pairs"] = int(sum(s is None for s in steps))
            r["pairs"] = len(steps)
            r["median_inliers"] = int(np.median(inl)) if inl else 0
            # A GPS course that wraps or jumps gives an absurd turn signal (17,000 deg in a minute was
            # accepted once); a car cannot average > 90 deg per 4 s turn window.
            per_win = r["turn_signal_deg"] / max(r["n_turn_windows"], 1)
            ok = (r["slope"] is not None and 0.5 <= r["slope"] <= 2.0 and per_win <= 90.0
                  and r["corr"] >= a.min_corr and r["n_turn_windows"] >= 3
                  and r["turn_signal_deg"] >= a.min_turn_signal and not r.get("lag_at_search_edge")
                  and r["failed_pairs"] <= 0.2 * r["pairs"])
            r["accepted"] = bool(ok)
            r["focal_px"] = round(r["slope"] * f_a, 1) if r["slope"] else None
            rows[c] = r
            print(f"iter {it} f_a={f_a:.1f} {c}: slope {r['slope']} -> F {r['focal_px']} lag {r['lag_s']} corr {r['corr']} "
                  f"turnWin {r['n_turn_windows']} signal {r['turn_signal_deg']} failed {r['failed_pairs']}/{r['pairs']} "
                  f"{'OK' if ok else 'rejected'}", flush=True)
        acc = np.array([r["focal_px"] for r in rows.values() if r["accepted"]])
        if len(acc) == 0:
            sys.exit("no clip passed the scale checks; see the lines above")
        f_new = float(np.clip(np.median(acc), vf[0], vf[-1]))
        history.append({"f_assumed": round(f_a, 1), "focal_median": round(f_new, 1), "n_accepted": int(len(acc)),
                        "focal_iqr_rel": round(float(np.subtract(*np.percentile(acc, [75, 25])) / f_new), 4)})
        print(f"iter {it}: median focal {f_new:.1f} px over {len(acc)} clips (IQR/median {history[-1]['focal_iqr_rel']})")
        converged = abs(f_new / f_a - 1.0) < CONVERGED_REL
        f_a = f_new
        if converged:
            break
    lens = lens_on_valley(shape, f_a)
    lens.update({
        "source": "plumb_line_valley + image_yaw_vs_gps_course",
        "fov_deg": lens_fov_deg(lens, SRC_W, SRC_H),
        "n_scale_clips": history[-1]["n_accepted"], "focal_iqr_rel": history[-1]["focal_iqr_rel"],
        "converged": bool(abs(history[-1]["focal_median"] / history[-1]["f_assumed"] - 1.0) < CONVERGED_REL),
        "history": history, "per_clip_last_iter": rows, "shape_file": a.shape,
    })
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(lens, fh, indent=1)
    print(f"lens: f={lens['f']:.1f} k1={lens['k1']:+.4f} fov {lens['fov_deg']} converged={lens['converged']} -> {a.out}")


def cmd_fixed(a) -> None:
    """Write a lens at a given focal on the plumb-line valley (focal taken from other evidence)."""
    with open(a.shape, encoding="utf-8") as fh:
        shape = json.load(fh)
    lens = lens_on_valley(shape, a.f)
    lens.update({"source": f"plumb_line_valley at fixed focal ({a.reason})",
                 "fov_deg": lens_fov_deg(lens, SRC_W, SRC_H), "shape_file": a.shape})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(lens, fh, indent=1)
    print(f"lens: f={lens['f']:.1f} k1={lens['k1']:+.4f} fov {lens['fov_deg']} -> {a.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shape")
    s.add_argument("--video-dir", required=True)
    s.add_argument("--clips", nargs="*", default=[])
    s.add_argument("--n-clips", type=int, default=24)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--frames-per-clip", type=int, default=4)
    s.add_argument("--f-ref", type=float, default=1000.0, help="Focal at which per-clip k1 is compared.")
    s.add_argument("--n-montage", type=int, default=6)
    s.add_argument("--out-dir", default="runs/meteor_lens")
    k = sub.add_parser("scale")
    k.add_argument("--shape", required=True)
    k.add_argument("--video-dir", required=True)
    k.add_argument("--xml-dir", required=True)
    k.add_argument("--clips", nargs="+", required=True)
    k.add_argument("--f-start", type=float, default=0.0)
    k.add_argument("--iters", type=int, default=3)
    k.add_argument("--fps", type=float, default=5.0)
    k.add_argument("--max-sec", type=float, default=60.0)
    k.add_argument("--max-lag", type=float, default=8.0)
    k.add_argument("--min-corr", type=float, default=0.8)
    k.add_argument("--min-turn-signal", type=float, default=60.0)
    k.add_argument("--out", default="runs/meteor_lens/lens.json")
    x = sub.add_parser("fixed")
    x.add_argument("--shape", required=True)
    x.add_argument("--f", type=float, required=True)
    x.add_argument("--reason", default="manual")
    x.add_argument("--out", required=True)
    a = ap.parse_args()
    {"shape": cmd_shape, "scale": cmd_scale, "fixed": cmd_fixed}[a.cmd](a)


if __name__ == "__main__":
    main()
