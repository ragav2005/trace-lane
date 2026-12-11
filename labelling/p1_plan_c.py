"""P1 Test 1, Plan C for METEOR (owner-approved): labels only from usable 3 s segments, only on clips
with 1 Hz GPS (30-frame cadence), and only on clips whose usable segments pass the accuracy checks.
The pass condition is a usable-hours target extrapolated from a fresh random sample of eligible clips.

  sample: python labelling/p1_plan_c.py sample --audit runs/meteor_audit/xml_all.csv --n 20 --exclude A B ...
  score:  python labelling/p1_plan_c.py score --audit runs/meteor_audit/xml_all.csv --clips A B ... \
              --report-dir runs/p1_geometry_planc --out runs/plan_c/plan_c.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random

import numpy as np
import yaml

from p1_metrics import evaluate_geometry_gates, geometry_gates_for

HERE = os.path.dirname(__file__)


def load_geometry_gates(dataset: str = "meteor", path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, "..", "configs", "gates.yaml"), encoding="utf-8") as fh:
        return geometry_gates_for(yaml.safe_load(fh)["p1_kill_switches"]["geometry"], dataset)


def load_plan_c_gates(path: str | None = None) -> dict:
    with open(path or os.path.join(HERE, "..", "configs", "gates.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["p1_kill_switches"]["geometry"]["plan_c"]


def read_audit(path: str) -> dict[str, dict]:
    """clip -> {"cadence": int | None, "seconds": float} from meteor_audit.py's XML CSV."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                cad = int(float(row.get("gps_cadence") or "nan"))
            except ValueError:
                cad = None
            frames = float(row.get("xml_frames") or 0)
            out[row["clip"]] = {"cadence": cad, "seconds": frames / 30.0}
    return out


def eligible(audit: dict[str, dict], cadence_range) -> list[str]:
    lo, hi = cadence_range
    return sorted(c for c, a in audit.items() if a["cadence"] is not None and lo <= a["cadence"] <= hi
                  and a["seconds"] > 0)


def draw_sample(audit: dict[str, dict], n: int, seed: int, exclude: set[str], cadence_range) -> list[str]:
    pool = [c for c in eligible(audit, cadence_range) if c not in exclude]
    rng = random.Random(seed)
    return sorted(rng.sample(pool, min(n, len(pool))))


def clip_row(clip: str, report: dict | None, accept_checks: list[str], max_sec: float, audit_s: float,
             geo_gates: dict | None = None) -> dict:
    """Per-clip Plan C outcome. A missing report counts as a clip that yields nothing. With ``geo_gates``
    the checks are re-evaluated from the report's values under the current thresholds (no rerun)."""
    secs = min(audit_s, max_sec)
    if report is None:
        return {"clip": clip, "seconds": secs, "report": False, "accepted": False, "usable_seg": 0,
                "moving_seg": 0, "failed_checks": ["no_report"], "usable_s": 0.0}
    if geo_gates is not None:
        checks = evaluate_geometry_gates(report, geo_gates)["checks"]
    else:
        checks = (report.get("gates") or {}).get("checks") or {}
    failed = [k for k in accept_checks if (checks.get(k) or {}).get("status") != "pass"]
    n_use = int(report.get("usable_seg_count") or 0)
    ok = not failed
    # Segments step by 1 s, so usable segments x 1 s is the labelled time (conservative: ignores the
    # 2 s each run of segments adds at its end).
    return {"clip": clip, "seconds": secs, "report": True, "accepted": ok, "usable_seg": n_use,
            "moving_seg": int(report.get("seg3s_count") or 0), "failed_checks": failed,
            "usable_s": float(n_use) if ok else 0.0}


def score(rows: list[dict], eligible_hours: float, min_hours: float, q: float = 0.05,
          n_boot: int = 5000, seed: int = 0) -> dict:
    use = np.array([r["usable_s"] for r in rows], dtype=float)
    secs = np.array([r["seconds"] for r in rows], dtype=float)
    rate = float(use.sum() / secs.sum()) if secs.sum() > 0 else 0.0
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):  # resample clips: the clip is the unit that succeeds or fails
        i = rng.integers(0, len(rows), len(rows))
        s = secs[i].sum()
        boots.append(use[i].sum() / s if s > 0 else 0.0)
    lo = float(np.quantile(boots, q))
    est_h, lo_h = rate * eligible_hours, lo * eligible_hours
    return {"n_clips": len(rows), "n_accepted": int(sum(r["accepted"] for r in rows)),
            "n_missing_report": int(sum(not r["report"] for r in rows)),
            "usable_rate_of_clip_time": round(rate, 4), "usable_rate_lower": round(lo, 4),
            "lower_quantile": q, "eligible_hours": round(eligible_hours, 2),
            "usable_hours_est": round(est_h, 2), "usable_hours_lower": round(lo_h, 2),
            "min_usable_hours": min_hours, "verdict": "PASS" if lo_h >= min_hours else "FAIL"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--audit", required=True)
    s.add_argument("--n", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--exclude", nargs="*", default=[])
    k = sub.add_parser("score")
    k.add_argument("--audit", required=True)
    k.add_argument("--clips", nargs="+", required=True)
    k.add_argument("--report-dir", required=True)
    k.add_argument("--max-sec", type=float, default=60.0)
    k.add_argument("--out", default="runs/plan_c/plan_c.json")
    a = ap.parse_args()
    g = load_plan_c_gates()
    audit = read_audit(a.audit)
    cad = tuple(g["eligible_gps_cadence_frames"])
    if a.cmd == "sample":
        print(" ".join(draw_sample(audit, a.n or g["sample_clips"], a.seed, set(a.exclude), cad)))
        return
    geo = load_geometry_gates("meteor")
    rows = []
    for c in a.clips:
        p = os.path.join(a.report_dir, f"meteor_{c}_p1_geometry_report.json")
        rep = None
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as fh:
                rep = json.load(fh)
        rows.append(clip_row(c, rep, g["clip_accept_checks"], a.max_sec, audit.get(c, {}).get("seconds", a.max_sec),
                             geo_gates=geo))
    elig = eligible(audit, cad)
    res = score(rows, sum(audit[c]["seconds"] for c in elig) / 3600.0, g["min_usable_hours"], g["bootstrap_quantile"])
    res.update({"eligible_clips": len(elig), "all_clips": len(audit)})
    print(f"{'clip':28s} {'acc':4s} {'useSeg':>6s} {'moving':>6s} {'use_s':>6s}  failed checks")
    for r in rows:
        print(f"{r['clip']:28s} {'yes' if r['accepted'] else 'no':4s} {r['usable_seg']:6d} {r['moving_seg']:6d} "
              f"{r['usable_s']:6.0f}  {','.join(r['failed_checks'])}")
    print(f"\nPlan C: {res['n_accepted']}/{res['n_clips']} sample clips accepted ({res['n_missing_report']} without a report); "
          f"usable share of clip time {res['usable_rate_of_clip_time']} (lower {res['usable_rate_lower']}); "
          f"eligible {res['eligible_clips']}/{res['all_clips']} clips = {res['eligible_hours']} h -> usable "
          f"{res['usable_hours_est']} h (lower {res['usable_hours_lower']} h) vs >= {res['min_usable_hours']} h: {res['verdict']}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump({**res, "clips": rows}, fh, indent=1)
    with open(os.path.join(os.path.dirname(a.out) or ".", "eligible_clips.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(elig) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
