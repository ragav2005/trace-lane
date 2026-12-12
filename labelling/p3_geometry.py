"""P3: pose, scale and ground on every candidate clip, then the P3 gates.

  extract CLIP     unpack one METEOR clip from the split archive into Raw Videos (written as .part, size-checked,
                   then renamed: an interrupted unpack never looks like a video)
  accept REPORT    exit 0 if the clip passes the Plan C clip checks (the same rule labels use)
  dash             one dashboard image per clip: trajectory, scale vs GPS, camera height over time (VM; matplotlib)
  summary          P3 gates from the geometry reports -> results/p3.json, results/p3_clips.csv (laptop)

Gate 1 as run: the plan's "60% of candidate video passes" was replaced in P1 by Plan C (owner): usable hours
>= p1_kill_switches.geometry.plan_c.min_usable_hours, now counted on every candidate instead of estimated
from a sample. The share of candidate time that is usable is reported next to the plan's 60%.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
METEOR_RAW = "data/raw/meteor/extracted/METEOR_Dataset/Raw Videos"


def report_clip(path: str) -> tuple[str, str]:
    """'.../meteor_REC_..._F_p1_geometry_report.json' -> ('meteor', 'REC_..._F')."""
    m = re.match(r"(meteor|bengaluru)_(.+)_p1_geometry_report\.json$", os.path.basename(path))
    if not m:
        raise ValueError(path)
    return m.group(1), m.group(2)


# --------------------------------------------------------------------------- #
# extract / accept (called per clip by scripts/p3_geometry.sh)
# --------------------------------------------------------------------------- #
def cmd_extract(a) -> None:
    from extract_meteor_split import SplitArchiveReader
    dst = os.path.join(a.raw_dir, a.clip + ".MP4")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"{a.clip}: already on disk")
        return
    stream = SplitArchiveReader(sorted(glob.glob(a.chunk_glob)))
    try:
        with zipfile.ZipFile(stream) as zf:
            hits = [i for i in zf.infolist() if os.path.splitext(os.path.basename(i.filename))[0] == a.clip
                    and i.filename.lower().endswith(".mp4")]
            if not hits:
                raise SystemExit(f"{a.clip}: not in the archive")
            m = hits[0]
            os.makedirs(a.raw_dir, exist_ok=True)
            tmp = dst + ".part"
            with zf.open(m) as src, open(tmp, "wb") as out:
                for b in iter(lambda: src.read(1 << 22), b""):
                    out.write(b)
            if os.path.getsize(tmp) != m.file_size:
                os.remove(tmp)
                raise SystemExit(f"{a.clip}: unpacked size differs from the archive; removed")
            os.replace(tmp, dst)
    finally:
        stream.close()
    print(f"{a.clip}: unpacked ({m.file_size / 2**20:.0f} MiB)")


def accepted(rep: dict) -> tuple[bool, list[str]]:
    from p1_plan_c import clip_row, load_geometry_gates, load_plan_c_gates
    row = clip_row("", rep, load_plan_c_gates()["clip_accept_checks"], 60.0, 60.0,
                   geo_gates=load_geometry_gates("meteor"))
    return row["accepted"], row["failed_checks"]


def finished(report_path: str) -> bool:
    """A clip is finished only if its report parses and its geometry file is a complete npz: a hard stop
    can leave either half-written (the report is written before the npz)."""
    try:
        with open(report_path, encoding="utf-8") as fh:
            json.load(fh)
        npz = report_path.replace("_p1_geometry_report.json", "_geometry.npz")
        with zipfile.ZipFile(npz) as z:                      # an npz is a zip; a truncated one fails here
            return z.testzip() is None and "poses.npy" in z.namelist()
    except (OSError, ValueError, zipfile.BadZipFile):
        return False


def cmd_done(a) -> None:
    raise SystemExit(0 if finished(a.report) else 1)


def cmd_accept(a) -> None:
    with open(a.report, encoding="utf-8") as fh:
        ok, failed = accepted(json.load(fh))
    print("ACCEPTED" if ok else "REJECTED " + ",".join(failed))
    raise SystemExit(0 if ok else 1)


# --------------------------------------------------------------------------- #
# dashboards
# --------------------------------------------------------------------------- #
def cmd_dash(a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(a.out_dir, exist_ok=True)
    paths = sorted(set(sum((glob.glob(p) for p in a.reports), [])))
    n_new = 0
    for rp in paths:
        ds, clip = report_clip(rp)
        out = os.path.join(a.out_dir, f"{ds}_{clip}.png")
        npz = rp.replace("_p1_geometry_report.json", "_geometry.npz")
        if os.path.exists(out) or not finished(rp):
            continue
        with open(rp, encoding="utf-8") as fh:
            rep = json.load(fh)
        z = np.load(npz)
        s = float(rep.get("scale_gps_median") or np.nan)
        C = z["poses"][:, :3, 3] * s                                 # camera centres, GPS-scaled metres
        t = z["ts_rel"]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        use = np.zeros(len(t), bool)
        for t0, t1 in z["usable_s"]:
            use |= (t >= t0) & (t <= t1)
        ax[0].plot(C[:, 0], C[:, 2], color="0.75", lw=1, label="VO path")
        ax[0].scatter(C[use, 0], C[use, 2], s=2, color="tab:green", label="usable 3 s segments")
        ax[0].set_aspect("equal", adjustable="datalim")
        ax[0].set_title("trajectory (top view, m)")
        ax[0].legend(fontsize=7, loc="best")
        segs = rep.get("segments_3s") or []
        if segs:
            tm = [np.mean(g["t"]) for g in segs]
            ax[1].plot(tm, [g["err_pct"] for g in segs], ".-", ms=3, lw=0.8, label="segment VO/GPS error %")
            ax[1].plot(tm, [g["err_flank_pct"] for g in segs], ".-", ms=3, lw=0.8, label="flank error %")
            for g in segs:
                if g.get("usable"):
                    ax[1].axvspan(g["t"][0], g["t"][1], color="tab:green", alpha=0.06, lw=0)
            ax[1].set_ylim(0, 30)
            ax[1].legend(fontsize=7)
        ax[1].set_title("scale vs GPS (3 s segments; green = usable)")
        ax[1].set_xlabel("s")
        for key, lab in (("cam_height_unidepth", "UniDepthV2"), ("cam_height_vo_gps", "VO + GPS triangulation")):
            r = (rep.get(key) or {}).get("rolling_10s_medians_m") or []
            if r:
                ax[2].plot(np.arange(len(r)) * 10 + 5, r, "o-", label=lab)
        ax[2].axhline(float(rep.get("cam_height_m") or np.nan), color="k", lw=0.8, ls="--", label="clip height")
        ax[2].set_title("camera height (10 s medians, m)")
        ax[2].set_xlabel("s")
        ax[2].legend(fontsize=7)
        ok, failed = accepted(rep) if ds == "meteor" else (None, [])
        verdict = "" if ok is None else ("ACCEPTED" if ok else "REJECTED " + ",".join(failed))
        fig.suptitle(f"{ds} {clip}   usable {rep.get('usable_seg_count')} s   {verdict}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out + ".part.png", dpi=80)               # renamed when complete (hard stops)
        os.replace(out + ".part.png", out)
        plt.close(fig)
        n_new += 1
    print(f"{n_new} new dashboards in {a.out_dir} ({len(paths)} reports)")


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def height_by_recording(rows: list[dict], gap_min: float) -> dict:
    """Accepted METEOR clips grouped into recordings (sessions: start gaps > gap_min); spread of clip heights."""
    from p1_meteor_train_clips import sessions
    by = {r["clip"]: r for r in rows if r["dataset"] == "meteor" and r["accepted"]}
    out = {}
    for sess in sessions(list(by), gap_min):
        h = [by[c]["height_m"] for c in sess if by[c]["height_m"] is not None]
        if len(h) >= 2:
            boot = np.median(np.random.default_rng(0).choice(h, (2000, len(h))), axis=1)
            out[sess[0]] = {"clips": len(h), "median_m": round(float(np.median(h)), 3),
                            "std_m": round(float(np.std(h, ddof=1)), 3),
                            "median_se_m": round(float(np.std(boot, ddof=1)), 3)}   # clip bootstrap
    return out


def cmd_summary(a) -> None:
    import yaml
    from ego_labels import recording_ok
    from p1_meteor_train_clips import sessions
    from p1_metrics import evaluate_geometry_gates
    from p1_plan_c import load_geometry_gates
    with open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        gates = yaml.safe_load(fh)
    min_h = gates["p1_kill_switches"]["geometry"]["plan_c"]["min_usable_hours"]
    lab = gates["p1_kill_switches"]["labels"]["recording_rules"]["bengaluru"]
    with open(a.inventory, encoding="utf-8") as fh:
        inv = {r["clip"]: r for r in csv.DictReader(fh)}
    cand = {c for c, r in inv.items() if r["dataset"] == "meteor" and r["candidate"] == "True"}
    reports = {}
    for p in sorted(set(sum((glob.glob(x) for x in a.reports), []))):
        ds, clip = report_clip(p)
        with open(p, encoding="utf-8") as fh:
            reports[(ds, clip)] = json.load(fh)
    rows = []
    for c in sorted(cand):
        rep = reports.get(("meteor", c))
        secs = float(inv[c]["duration_s"])
        if rep is None:
            rows.append({"dataset": "meteor", "clip": c, "seconds": secs, "report": False, "accepted": False,
                         "usable_s": 0.0, "failed": "no_report", "height_m": None, "condition": inv[c]["condition"]})
            continue
        ok, failed = accepted(rep)
        rows.append({"dataset": "meteor", "clip": c, "seconds": secs, "report": True, "accepted": ok,
                     "usable_s": float(rep.get("usable_seg_count") or 0) if ok else 0.0, "failed": ",".join(failed),
                     "height_m": rep.get("cam_height_m"), "pitch_deg": rep.get("virtual_pitch_deg"),
                     "height_disagreement": rep.get("height_unidepth_vs_vo_gps_rel_diff"),
                     "condition": inv[c]["condition"]})
    # Bengaluru chunks, as the label builder decides: per-chunk path checks, then the per-recording height
    # rule over the chunks that passed them
    geo_b = load_geometry_gates("bengaluru")
    bchunks = {c: r for (ds, c), r in reports.items() if ds == "bengaluru"}
    path_failed, rec_h = {}, {}
    for c, rep in sorted(bchunks.items()):
        chk = evaluate_geometry_gates(rep, geo_b)["checks"]
        path_failed[c] = [k for k in lab["chunk_accept_checks"] if (chk.get(k) or {}).get("status") != "pass"]
        if not path_failed[c] and rep.get("cam_height_m") is not None:
            rec_h.setdefault(re.sub(r"_c\d+$", "", c), []).append(
                (rep["cam_height_m"], rep.get("height_unidepth_vs_vo_gps_rel_diff")))
    rec_ok, drives = {}, {}
    for rec, hv in sorted(rec_h.items()):
        rec_ok[rec], why = recording_ok("bengaluru", [x for x, _ in hv], [y for _, y in hv])
        dis = [y for _, y in hv if y is not None]
        drives[rec] = {"chunks_passing_path_checks": len(hv), "median_height_m": round(float(np.median([x for x, _ in hv])), 3),
                       "median_height_disagreement": round(float(np.median(dis)), 3) if dis else None,
                       "accepted": bool(rec_ok[rec]), "reason": why}
    for rec in {re.sub(r"_c\d+$", "", c) for c in bchunks} - set(drives):
        drives[rec] = {"chunks_passing_path_checks": 0, "accepted": False, "reason": "no chunk passes the path checks"}
    for c, rep in sorted(bchunks.items()):
        failed = list(path_failed[c])
        if not failed and not rec_ok.get(re.sub(r"_c\d+$", "", c), False):
            failed.append("recording_height_rule")
        ok = not failed
        rows.append({"dataset": "bengaluru", "clip": c, "seconds": 60.0, "report": True, "accepted": ok,
                     "usable_s": float(rep.get("usable_seg_count") or 0) if ok else 0.0, "failed": ",".join(failed),
                     "height_m": rep.get("cam_height_m"),
                     "height_disagreement": rep.get("height_unidepth_vs_vo_gps_rel_diff"), "condition": "day"})

    def agg(rs) -> dict:
        sec = sum(r["seconds"] for r in rs)
        use = sum(r["usable_s"] for r in rs)
        return {"clips": len(rs), "with_report": sum(r["report"] for r in rs),
                "accepted": sum(r["accepted"] for r in rs), "candidate_hours": round(sec / 3600, 2),
                "usable_hours": round(use / 3600, 2), "usable_share": round(use / sec, 3) if sec else 0.0}

    M = [r for r in rows if r["dataset"] == "meteor"]
    B = [r for r in rows if r["dataset"] == "bengaluru"]
    total_h = (sum(r["usable_s"] for r in rows)) / 3600
    gap = float(gates["data_selection"]["meteor_recording_gap_min"])
    rec = height_by_recording(rows, gap)
    stds = [v["std_m"] for v in rec.values()]
    pitch_groups = {}
    for r in M:
        if r["accepted"] and r.get("pitch_deg") is not None:
            pitch_groups.setdefault("tilted_mount" if r["pitch_deg"] > 5 else "level_mount", []).append(r["height_m"])
    res = {
        "meteor": {**agg(M), "by_condition": {k: agg([r for r in M if r["condition"] == k]) for k in ("day", "night")},
                   "missing_reports": sum(not r["report"] for r in M)},
        "bengaluru": {**agg(B), "drives": dict(sorted(drives.items()))},
        "gate_usable_hours": {"usable_hours": round(total_h, 2), "min_usable_hours": min_h,
                              "result": "PASS" if total_h >= min_h else "FAIL",
                              "plan_60pct_share": round(sum(r["usable_s"] for r in rows) / max(1.0, sum(r["seconds"] for r in rows)), 3)},
        "gate_height_per_recording": {
            "recordings_with_2plus_accepted_clips": len(rec),
            "std_le_0_10": sum(s <= 0.10 for s in stds), "std_median_m": round(float(np.median(stds)), 3) if stds else None,
            "result": ("PASS" if stds and all(s <= 0.10 for s in stds) else "FAIL") if stds else "NA",
            "labels_use_session_median": {   # owner's decision after this gate failed
                "median_se_max_m": max((v["median_se_m"] for v in rec.values()), default=None),
                "median_se_median_m": round(float(np.median([v["median_se_m"] for v in rec.values()])), 3) if rec else None,
                "single_clip_sessions": sum(len(s) == 1 for s in sessions([r["clip"] for r in M if r["accepted"]], gap))},
            "per_recording": rec,
            "mount_groups": {k: {"clips": len(v), "median_m": round(float(np.median(v)), 3),
                                 "iqr_m": [round(float(np.percentile(v, 25)), 3), round(float(np.percentile(v, 75)), 3)]}
                             for k, v in pitch_groups.items()}},
    }
    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    with open(a.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    cols = ["dataset", "clip", "seconds", "report", "accepted", "usable_s", "failed", "height_m", "pitch_deg",
            "height_disagreement", "condition"]
    with open(a.out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({k: v for k, v in res.items() if k != "gate_height_per_recording"}, indent=1))
    g = res["gate_height_per_recording"]
    print(json.dumps({k: v for k, v in g.items() if k != "per_recording"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("clip")
    e.add_argument("--chunk-glob", default="data/raw/meteor/chunk_*")
    e.add_argument("--raw-dir", default=METEOR_RAW)
    f = sub.add_parser("done")
    f.add_argument("report")
    c = sub.add_parser("accept")
    c.add_argument("report")
    d = sub.add_parser("dash")
    d.add_argument("--reports", nargs="+", default=["runs/p3_geometry_meteor/*_p1_geometry_report.json",
                                                     "runs/p1_geometry_bengaluru/*_p1_geometry_report.json"])
    d.add_argument("--out-dir", default="runs/p3_dash")
    s = sub.add_parser("summary")
    s.add_argument("--reports", nargs="+", required=True)
    s.add_argument("--inventory", default="results/p2_inventory.csv")
    s.add_argument("--out-json", default="results/p3.json")
    s.add_argument("--out-csv", default="results/p3_clips.csv")
    a = ap.parse_args()
    {"extract": cmd_extract, "done": cmd_done, "accept": cmd_accept, "dash": cmd_dash, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
