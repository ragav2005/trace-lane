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
