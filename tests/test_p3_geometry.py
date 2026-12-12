import copy
import csv
import json
import os
import subprocess
import sys
import types
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
import p3_geometry as P  # noqa: E402

REPORT = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "meteor_report.json")))


def test_report_clip():
    assert P.report_clip("x/meteor_REC_2020_07_12_02_51_27_F_p1_geometry_report.json") == ("meteor",
                                                                                         "REC_2020_07_12_02_51_27_F")
    assert P.report_clip("bengaluru_1652937970859_c03_p1_geometry_report.json") == ("bengaluru", "1652937970859_c03")


def test_accept_real_report_and_a_failing_copy():
    assert P.accepted(REPORT) == (True, [])
    bad = copy.deepcopy(REPORT)
    bad["cam_height_m"] = 2.6                                     # above the METEOR height range
    ok, failed = P.accepted(bad)
    assert not ok and "cam_height_max" in failed


def test_extract_is_size_checked_and_atomic(tmp_path):
    src = tmp_path / "REC_2020_10_10_23_00_00_F.MP4"
    src.write_bytes(os.urandom(300_000))
    with zipfile.ZipFile(tmp_path / "all.zip", "w", zipfile.ZIP_STORED) as z:
        z.write(src, "METEOR_Dataset/Raw Videos/REC_2020_10_10_23_00_00_F.MP4")
    data = (tmp_path / "all.zip").read_bytes()
    for k in range(3):                                            # three split chunks
        (tmp_path / f"chunk_a{'abc'[k]}").write_bytes(data[k * 120_000:(k + 1) * 120_000])
    raw = tmp_path / "raw"
    a = types.SimpleNamespace(clip="REC_2020_10_10_23_00_00_F", chunk_glob=str(tmp_path / "chunk_*"), raw_dir=str(raw))
    P.cmd_extract(a)
    assert (raw / "REC_2020_10_10_23_00_00_F.MP4").read_bytes() == src.read_bytes()
    assert not list(raw.glob("*.part"))
    with pytest.raises(SystemExit):
        P.cmd_extract(types.SimpleNamespace(**{**vars(a), "clip": "REC_1999_01_01_00_00_00_F"}))


def test_height_by_recording():
    rows = [{"dataset": "meteor", "clip": c, "accepted": True, "height_m": h} for c, h in
            (("REC_2020_10_10_22_00_00_F", 1.5), ("REC_2020_10_10_22_05_00_F", 1.6),
             ("REC_2020_10_11_09_00_00_F", 1.2), ("REC_2020_10_11_09_03_00_F", 1.2))]
    rec = P.height_by_recording(rows, 30.0)
    r = rec["REC_2020_10_10_22_00_00_F"]
    assert {k: r[k] for k in ("clips", "median_m", "std_m")} == {"clips": 2, "median_m": 1.55, "std_m": 0.071}
    assert 0.0 < r["median_se_m"] <= 0.05          # bootstrap of the median of {1.5, 1.6}
    assert rec["REC_2020_10_11_09_00_00_F"]["std_m"] == 0.0
    assert rec["REC_2020_10_11_09_00_00_F"]["median_se_m"] == 0.0


def test_summary(tmp_path):
    inv = tmp_path / "inv.csv"
    with open(inv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "clip", "duration_s", "candidate", "condition"])
        w.writeheader()
        for c in ("REC_2020_07_12_02_51_27_F", "REC_2020_07_12_02_55_27_F", "REC_2020_07_12_03_10_00_F"):
            w.writerow({"dataset": "meteor", "clip": c, "duration_s": 60.0, "candidate": "True", "condition": "day"})
    rep_dir = tmp_path / "r"
    rep_dir.mkdir()
    json.dump(REPORT, open(rep_dir / "meteor_REC_2020_07_12_02_51_27_F_p1_geometry_report.json", "w"))
    bad = copy.deepcopy(REPORT)
    bad["cam_height_m"] = 2.6
    json.dump(bad, open(rep_dir / "meteor_REC_2020_07_12_02_55_27_F_p1_geometry_report.json", "w"))
    a = types.SimpleNamespace(reports=[str(rep_dir / "*_report.json")], inventory=str(inv),
                              out_json=str(tmp_path / "p3.json"), out_csv=str(tmp_path / "p3.csv"))
    P.cmd_summary(a)
    s = json.load(open(a.out_json))
    assert s["meteor"]["clips"] == 3 and s["meteor"]["accepted"] == 1 and s["meteor"]["missing_reports"] == 1
    assert s["meteor"]["usable_hours"] == round(REPORT["usable_seg_count"] / 3600, 2)
    assert s["gate_usable_hours"]["result"] == "FAIL"
    rows = list(csv.DictReader(open(a.out_csv)))
    assert [r["failed"] for r in rows] == ["", "cam_height_max", "no_report"]


def test_script_syntax():
    assert subprocess.run(["bash", "-n", os.path.join(os.path.dirname(__file__), "..", "scripts", "p3_geometry.sh")]).returncode == 0


def test_finished_needs_parsable_report_and_complete_npz(tmp_path):
    import numpy as np
    r = tmp_path / "meteor_REC_2020_07_12_02_51_27_F_p1_geometry_report.json"
    z = tmp_path / "meteor_REC_2020_07_12_02_51_27_F_geometry.npz"
    r.write_text(json.dumps(REPORT))
    assert not P.finished(str(r))                                 # report written, npz not yet (hard stop)
    np.savez_compressed(z, poses=np.zeros((900, 4, 4)), ts_rel=np.arange(900.0))
    assert P.finished(str(r))
    z.write_bytes(z.read_bytes()[:-200])                          # npz cut short
    assert not P.finished(str(r))
    np.savez_compressed(z, poses=np.zeros((900, 4, 4)))
    r.write_text(json.dumps(REPORT)[:5000])                       # report cut short
    assert not P.finished(str(r))
