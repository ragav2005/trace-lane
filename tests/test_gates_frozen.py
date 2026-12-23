"""tests for the frozen limits."""
import hashlib
import json
import os

import yaml

P1_HASH = "bf58bf117dfd94ca911e4c1054d731afb990d0f056c4272c18e43cb637e73efb"


def test_p1_thresholds_unchanged():
    g = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "gates.yaml"), encoding="utf-8"))
    assert g["project"]["frozen_after_p1"] is True
    h = hashlib.sha256(json.dumps(g["p1_kill_switches"], sort_keys=True).encode()).hexdigest()
    assert h == P1_HASH, "a frozen P1 threshold changed: record it in docs/DECISIONS.md, then update P1_HASH"
