"""P8 test evaluation: file checks, paired comparison and registered settings."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("labelling", "training", "eval")]
pytest.importorskip("torch")
import yaml  # noqa: E402
import p8_test as T  # noqa: E402

G = yaml.safe_load(open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8"))


def test_test_folder_checks_every_file(tmp_path, monkeypatch):
    box = tmp_path / "data" / "box"
    box.mkdir(parents=True)
    (tmp_path / "results").mkdir()
    (box / "a.jpg").write_bytes(b"image")
    (tmp_path / "results" / "p5_lockbox.json").write_text(json.dumps(
        {"folder": "data/box", "sha256": {"a.jpg": T.sha256(str(box / "a.jpg"))}}))
    monkeypatch.setattr(T.E, "ROOT", str(tmp_path))
    assert T.test_folder() == str(box)
    (box / "extra.png").write_bytes(b"new")
    with pytest.raises(SystemExit, match="extra.png"):
        T.test_folder()
    (box / "extra.png").unlink()
    (box / "a.jpg").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="a.jpg"):
        T.test_folder()


def test_refuses_other_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(T.E, "ROOT", str(tmp_path))
    (tmp_path / "w.pt").write_bytes(b"other")
    with pytest.raises(SystemExit, match="sha256"):
        T.load({"weights": "w.pt", "sha256": "0", "kind": "road"})


def test_compare_verdicts():
    good, bad = (np.tile(np.array(c, float), (40, 1)) for c in ([90, 5, 5], [70, 15, 15]))
    days = np.repeat(["x", "y", "z", "w"], 10)
    assert T.compare(bad, good, days, 200)["verdict"] == "second better"
    assert T.compare(good, bad, days, 200)["verdict"] == "first better"
    assert T.compare(good, good, days, 200)["verdict"] == "not decided"


def test_registered_thresholds_are_the_validation_ones():
    p7, p8 = (json.load(open(os.path.join(ROOT, "results", f), encoding="utf-8")) for f in ("p7.json", "p8.json"))
    for k, m in G["p8_test"]["models"].items():
        r = (p8 if k in p8 else p7)[k]
        t = r["threshold_from_p5_val"]["threshold"]
        assert m["sha256"] == r["weights_sha256"]
        assert (t == {"ego": m["ego"], "road": m["road"]}) if isinstance(t, dict) else t == m["road"]
