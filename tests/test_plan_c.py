"""Plan C scoring: clip eligibility, clip acceptance, usable-hours extrapolation with a lower bound."""
import csv
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
import p1_plan_c as P  # noqa: E402

CHECKS = ["usable_seg_count", "usable_heading_err_p90_deg"]


def report(n_use, n_mov, failed=()):
    checks = {k: {"status": "fail" if k in failed else "pass"} for k in CHECKS}
    return {"usable_seg_count": n_use, "seg3s_count": n_mov, "gates": {"checks": checks}}


def test_config_loads_and_names_real_checks():
    g = P.load_plan_c_gates()
    assert g["eligible_gps_cadence_frames"] == [29, 31]
    assert "usable_seg_count" in g["clip_accept_checks"]
    # median-height decision: bounds and source agreement gate acceptance, per-frame stability does not
    assert {"cam_height_min", "cam_height_max", "height_source_disagreement"} <= set(g["clip_accept_checks"])
    assert "cam_height_rolling_10s_std_m" not in g["clip_accept_checks"]


def test_eligibility_and_sample_exclude_tuning_clips(tmp_path):
    p = tmp_path / "a.csv"
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["clip", "xml_frames", "gps_cadence"])
        w.writeheader()
        for i, cad in enumerate([30, 30, 27, 6, 31, 30, ""]):
            w.writerow({"clip": f"C{i}", "xml_frames": 1800, "gps_cadence": cad})
    audit = P.read_audit(str(p))
    assert P.eligible(audit, (29, 31)) == ["C0", "C1", "C4", "C5"]
    s = P.draw_sample(audit, 10, 0, {"C1"}, (29, 31))
    assert s == ["C0", "C4", "C5"]
    assert P.draw_sample(audit, 2, 0, set(), (29, 31)) == P.draw_sample(audit, 2, 0, set(), (29, 31))


def test_clip_rows_reject_failed_checks_and_missing_reports():
    ok = P.clip_row("A", report(40, 57), CHECKS, 60, 60)
    bad = P.clip_row("B", report(40, 57, failed=["usable_heading_err_p90_deg"]), CHECKS, 60, 60)
    gone = P.clip_row("C", None, CHECKS, 60, 60)
    assert ok["accepted"] and ok["usable_s"] == 40
    assert not bad["accepted"] and bad["usable_s"] == 0 and bad["failed_checks"] == ["usable_heading_err_p90_deg"]
    assert not gone["accepted"] and gone["usable_s"] == 0 and gone["seconds"] == 60  # counts against the yield
    assert P.clip_row("D", report(5, 10), CHECKS, 60, 11.4)["seconds"] == pytest.approx(11.4)


def test_score_extrapolates_and_gates_on_lower_bound():
    rows = [P.clip_row(f"A{i}", report(30, 57), CHECKS, 60, 60) for i in range(10)]
    rows += [P.clip_row(f"B{i}", None, CHECKS, 60, 60) for i in range(10)]
    r = P.score(rows, eligible_hours=17.0, min_hours=2.5)
    assert r["usable_rate_of_clip_time"] == pytest.approx(0.25)
    assert r["usable_hours_est"] == pytest.approx(4.25)
    assert r["usable_hours_lower"] < r["usable_hours_est"]
    assert r["verdict"] == ("PASS" if r["usable_hours_lower"] >= 2.5 else "FAIL")
    # one good clip in twenty: estimate 0.2 h and a lower bound of 0 -> FAIL
    few = [P.clip_row("A", report(30, 57), CHECKS, 60, 60)] + [P.clip_row(f"B{i}", None, CHECKS, 60, 60) for i in range(19)]
    r2 = P.score(few, eligible_hours=17.0, min_hours=2.5)
    assert r2["verdict"] == "FAIL" and r2["usable_hours_lower"] == 0.0


def test_meteor_height_overrides_and_bengaluru_unchanged():
    geo_m = P.load_geometry_gates("meteor")
    geo_b = P.load_geometry_gates("bengaluru")
    assert (geo_m["min_cam_height_m"], geo_m["max_cam_height_m"]) == (1.2, 2.0)
    assert "cam_height_rolling_10s_std_m" not in geo_m["required_checks"]
    assert "height_source_disagreement" in geo_m["required_checks"]
    assert (geo_b["min_cam_height_m"], geo_b["max_cam_height_m"]) == (0.9, 1.8)
    assert "cam_height_rolling_10s_std_m" in geo_b["required_checks"]
    assert "dataset_overrides" not in geo_m


def test_rescoring_uses_current_thresholds_not_stored_checks():
    geo = P.load_geometry_gates("meteor")
    rep = report(40, 57)  # stored checks all pass
    rep.update({"cam_height_m": 1.158, "height_unidepth_vs_vo_gps_rel_diff": 0.39})
    row = P.clip_row("A", rep, ["cam_height_min", "height_source_disagreement"], 60, 60, geo_gates=geo)
    assert not row["accepted"] and set(row["failed_checks"]) == {"cam_height_min", "height_source_disagreement"}
    rep.update({"cam_height_m": 1.9, "height_unidepth_vs_vo_gps_rel_diff": 0.07})
    assert P.clip_row("A", rep, ["cam_height_max", "height_source_disagreement"], 60, 60, geo_gates=geo)["accepted"]
