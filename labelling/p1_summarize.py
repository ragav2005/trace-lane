"""Summarise P1 geometry reports as one table: python labelling/p1_summarize.py runs/p1_geometry/*_report.json"""
import json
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
    ("hdgMed", lambda r, p: r.get("heading_err_median_deg")),
    ("hdgMax", lambda r, p: r.get("heading_err_max_deg")),
    ("hSrc", lambda r, p: {"unidepth_v2": "UD", "vo_gps_triangulation": "VOGPS"}.get(r.get("cam_height_source"), "-")),
    ("h_m", lambda r, p: r.get("cam_height_m")),
    ("hUD", lambda r, p: (r.get("cam_height_unidepth") or {}).get("median_m")),
    ("hVOGPS", lambda r, p: (r.get("cam_height_vo_gps") or {}).get("median_m")),
    ("h10sStd", lambda r, p: r.get("cam_height_rolling_10s_std_m")),
    ("horPx", lambda r, p: r.get("horizon_v_px_median")),
    ("foeDiff", lambda r, p: r.get("horizon_foe_vs_plane_px")),
    ("gpsLag", lambda r, p: (r.get("gps_time_offset") or {}).get("best_lag_s")),
    ("lagUsed", lambda r, p: r.get("gps_time_offset_applied_s")),
    ("roi", lambda r, p: {"foe_horizon": "hor", "fixed_trapezoid_fallback": "FIXED"}.get(r.get("road_roi_source"), "-")),
    ("GATE", lambda r, p: (r.get("gates") or {}).get("overall")),
]


def main(paths):
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        rows.append([str(fn(r, p)) for _, fn in COLS])
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, (h, _) in enumerate(COLS)]
    print("  ".join(h.ljust(w) for (h, _), w in zip(COLS, widths)))
    for row in rows:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    for p in paths:
        with open(p, encoding="utf-8") as f:
            g = json.load(f).get("gates") or {}
        if g.get("overall") != "PASS":
            print(f"\n{p}: required not passed {g.get('required_not_passed')}")
        if g.get("warnings"):
            print(f"{p}: warnings {g.get('warnings')}")


if __name__ == "__main__":
    main(sys.argv[1:])
