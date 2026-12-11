"""Summarise P1 geometry reports as one table: python labelling/p1_summarize.py runs/p1_geometry/*_report.json"""
import json
import os
import sys

COLS = [
    ("run", lambda r, p: p.split("/")[-1].replace("_p1_geometry_report.json", "")),
    ("pose", lambda r, p: {"dpvo": "DPVO", "mast3r_slam": "MASt3R"}.get(r.get("pose_source"), "DPVO")),
    ("fwd", lambda r, p: r.get("pose_forward_fraction")),
    ("f_src", lambda r, p: r.get("source_focal_px")),
    ("f_impl", lambda r, p: r.get("implied_source_focal_px")),
    ("yawSlope", lambda r, p: r.get("yaw_slope")),
    ("yawSig", lambda r, p: r.get("yaw_signal_deg")),
    ("border", lambda r, p: r.get("black_border_fraction")),
    ("tracked", lambda r, p: r.get("dpvo_tracked_fraction")),
    ("scaleCV", lambda r, p: r.get("scale_gps_window_cv")),
    ("winErr%", lambda r, p: r.get("gps_window_err_median_pct")),
    ("looErr%", lambda r, p: r.get("gps_window_err_loo_median_pct")),
    ("seg3s%", lambda r, p: r.get("seg3s_err_median_pct")),
    ("flank%", lambda r, p: r.get("seg3s_err_flank_median_pct")),
    ("flankP90", lambda r, p: r.get("seg3s_err_flank_p90_pct")),
    ("usable", lambda r, p: r.get("usable_fraction")),
    ("uSeg", lambda r, p: r.get("usable_seg_count")),
    ("uErr%", lambda r, p: r.get("usable_flank_err_median_pct")),
    ("uP90%", lambda r, p: r.get("usable_flank_err_p90_pct")),
    ("uHdg", lambda r, p: r.get("usable_heading_err_median_deg")),
    ("uHdgP90", lambda r, p: r.get("usable_heading_err_p90_deg")),
    ("rejErr%", lambda r, p: r.get("rejected_flank_err_median_pct")),
    ("hdgMed", lambda r, p: r.get("heading_err_median_deg")),
    ("hdgMax", lambda r, p: r.get("heading_err_max_deg")),
    ("hSrc", lambda r, p: {"unidepth_v2": "UD", "vo_gps_triangulation": "VOGPS"}.get(r.get("cam_height_source"), "-")),
    ("h_m", lambda r, p: r.get("cam_height_m")),
    ("hUD", lambda r, p: (r.get("cam_height_unidepth") or {}).get("median_m")),
    ("hVOGPS", lambda r, p: (r.get("cam_height_vo_gps") or {}).get("median_m")),
    ("h10sStd", lambda r, p: r.get("cam_height_rolling_10s_std_m")),
    ("pitch", lambda r, p: r.get("virtual_pitch_deg")),
    ("horPx", lambda r, p: r.get("horizon_v_px_median")),
    ("foeDiff", lambda r, p: r.get("horizon_foe_vs_plane_px")),
    ("gpsLag", lambda r, p: (r.get("gps_time_offset") or {}).get("best_lag_s")),
    ("lagUsed", lambda r, p: r.get("gps_time_offset_applied_s")),
    ("roi", lambda r, p: {"foe_horizon": "hor", "fixed_trapezoid_fallback": "FIXED"}.get(r.get("road_roi_source"), "-")),
    ("GATE", lambda r, p: (r.get("gates") or {}).get("overall")),
]


def pooled_yield(paths):
    """Usable share of all moving 3 s segments, pooled per dataset (gate: min_usable_fraction_dataset)."""
    try:
        import yaml
        with open(os.path.join(os.path.dirname(__file__), "..", "configs", "gates.yaml"), encoding="utf-8") as f:
            need = yaml.safe_load(f)["p1_kill_switches"]["geometry"].get("min_usable_fraction_dataset")
    except Exception:  # noqa: BLE001 -- the table is still useful without the threshold
        need = None
    pooled = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        n_use, n_all = r.get("usable_seg_count"), r.get("seg3s_count")  # all moving 3 s segments
        if n_use is None or not n_all:
            continue
        ds = pooled.setdefault(r.get("dataset", "?"), [0, 0, 0])
        ds[0] += n_use
        ds[1] += n_all
        ds[2] += 1
    for ds, (n_use, n_all, n_clip) in sorted(pooled.items()):
        y = n_use / n_all if n_all else 0.0
        verdict = "" if need is None else ("  PASS" if y >= need else "  FAIL") + f" (need >= {need})"
        print(f"\npooled usable yield [{ds}]: {y:.3f} ({n_use}/{n_all} segments, {n_clip} reports){verdict}")


def main(paths):
    missing = [p for p in paths if not os.path.isfile(p)]
    if not paths or missing:
        sys.exit(f"usage: p1_summarize.py REPORT.json ...  (missing: {missing or 'no files given'})")
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        rows.append([str(fn(r, p)) for _, fn in COLS])
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, (h, _) in enumerate(COLS)]
    print("  ".join(h.ljust(w) for (h, _), w in zip(COLS, widths)))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    pooled_yield(paths)
    for p in paths:
        with open(p, encoding="utf-8") as f:
            g = json.load(f).get("gates") or {}
        if g.get("overall") != "PASS":
            print(f"\n{p}: required not passed {g.get('required_not_passed')}")
        if g.get("warnings"):
            print(f"{p}: warnings {g.get('warnings')}")


if __name__ == "__main__":
    main(sys.argv[1:])
