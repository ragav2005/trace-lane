"""METEOR clip scanner and selective extractor (synthetic archives, laptop)."""
import math
import os
import subprocess
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "labelling"))
from meteor_find_turn_clips import clip_gps, rank_key, summarise  # noqa: E402

LAT, LON, R = math.radians(17.4), math.radians(78.5), 6378137.0
UP = np.array([math.cos(LAT) * math.cos(LON), math.cos(LAT) * math.sin(LON), math.sin(LAT)])
EAST = np.array([-math.sin(LON), math.cos(LON), 0.0])
NORTH = np.cross(UP, EAST)


def write_clip(path, yaw_fn, speed_fn, glitch_every=0):
    psi, p = 0.0, np.zeros(2)
    with zipfile.ZipFile(path, "w") as zf:
        for k in range(60 * 30):
            t = k / 30
            if k % 30 == 0:
                q = R * UP + p[0] * EAST + p[1] * NORTH
                if glitch_every and (k // 30) % glitch_every == 3:
                    q = q + 5.0e5 * EAST  # wild fix, like the 1e5 m/s clips on the VM
                zf.writestr(f"x/frame_{k:06d}.xml", f"<a><b><x-axis>{q[0]}</x-axis><y-axis>{q[1]}</y-axis><z-axis>{q[2]}</z-axis></b></a>")
            p = p + speed_fn(t) / 30 * np.array([math.sin(psi), math.cos(psi)])
            psi += math.radians(yaw_fn(t)) / 30


def test_scanner_counts_turns_and_rejects_glitches(tmp_path):
    turn = tmp_path / "turn.zip"
    straight = tmp_path / "straight.zip"
    write_clip(turn, lambda t: 9.0 if 20 <= t < 30 else 0.0, lambda t: 8 + 3 * math.sin(t / 5), glitch_every=10)
    write_clip(straight, lambda t: 0.0, lambda t: 20.0)
    s_turn = summarise(*clip_gps(str(turn)), 60.0)
    s_str = summarise(*clip_gps(str(straight)), 60.0)
    assert s_turn["gps_kept"] < 1.0 and s_turn["speed_mean_mps"] < 15  # glitches dropped
    assert s_turn["turns_ge20"] >= 1 and 80 <= s_turn["max_10s_turn_deg"] <= 95
    assert s_str["turns_ge20"] == 0 and s_str["max_10s_turn_deg"] < 1.0
    assert rank_key(s_turn) > rank_key(s_str)


def test_extractor_clips_option(tmp_path):
    arch = tmp_path / "all.zip"
    with zipfile.ZipFile(arch, "w") as zf:
        zf.writestr("METEOR_Dataset/Raw Videos/REC_A_F.MP4", b"a" * 100)
        zf.writestr("METEOR_Dataset/Raw Videos/REC_B_F.MP4", b"b" * 100)
        zf.writestr("METEOR_Dataset/Frame XML Annotations/REC_A_F.zip", b"x")
    os.rename(arch, tmp_path / "chunk_aa")
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, os.path.join(HERE, "..", "labelling", "extract_meteor_split.py"),
                        "--chunk-glob", str(tmp_path / "chunk_*"), "--out-dir", str(out), "--clips", "REC_B_F", "REC_MISSING"],
                       capture_output=True, text=True, check=True)
    assert (out / "METEOR_Dataset/Raw Videos/REC_B_F.MP4").exists()
    assert not (out / "METEOR_Dataset/Raw Videos/REC_A_F.MP4").exists()
    assert "REC_MISSING" in r.stdout


def test_drop_gps_glitches_keeps_true_track_even_if_first_fix_is_wild():
    from p1_metrics import drop_gps_glitches
    t = np.arange(20, dtype=float)
    xyz = np.stack([10.0 * t, np.zeros(20), np.zeros(20)], axis=1)  # 10 m/s straight
    bad = xyz.copy()
    bad[0] += 6.0e3   # wild first fix: a greedy chain from it would drop every real fix
    bad[11] += 6.5e3  # isolated mid-clip jump (the 730 m/s window on REC_2020_09_09_19_33_43_F)
    keep = drop_gps_glitches(t, bad)
    assert 0 not in keep and 11 not in keep
    assert len(keep) == 18
    assert np.array_equal(drop_gps_glitches(t, xyz), np.arange(20))


def test_scanner_sample_is_seeded_and_only_usable_clips(tmp_path):
    xml = tmp_path / "xml"
    xml.mkdir()
    for k in range(6):
        write_clip(xml / f"REC_2020_01_0{k}_00_00_00_F.zip", lambda t: 0.0, lambda t: 10.0)
    write_clip(xml / "REC_2020_02_01_00_00_00_F.zip", lambda t: 0.0, lambda t: 0.5)  # parked: not usable
    write_clip(xml / "REC_1970_01_01_00_00_00_F.zip", lambda t: 0.0, lambda t: 10.0)  # cold boot: skipped
    cmd = [sys.executable, os.path.join(HERE, "..", "labelling", "meteor_find_turn_clips.py"), "--xml-dir", str(xml), "--sample", "4"]
    a = subprocess.run(cmd + ["--seed", "1"], capture_output=True, text=True, check=True).stdout.split()
    b = subprocess.run(cmd + ["--seed", "1"], capture_output=True, text=True, check=True).stdout.split()
    c = subprocess.run(cmd + ["--seed", "2"], capture_output=True, text=True, check=True).stdout.split()
    assert a == b and len(a) == 4 and len(set(a)) == 4
    assert all(n.startswith("REC_2020_01_0") for n in a + c)
    assert set(a) != set(c)
