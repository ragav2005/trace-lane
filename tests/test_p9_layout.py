"""P9: opposite-lane labels from layout tags, their use in the data set, the loss and the scorer."""
import csv
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("labelling", "training", "eval")]
torch = pytest.importorskip("torch")
import yaml  # noqa: E402
import opposite_layout as O  # noqa: E402
import p8_data as D  # noqa: E402
import p9_eval as N  # noqa: E402
import train_p8 as T  # noqa: E402

IG = 255
G = yaml.safe_load(open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8"))
C = G["p9_layout"]


def scene():
    """Horizon at row 20; road in columns 10-89, ego strip 40-49, a median at 90-94 and a far carriageway at 95-119."""
    ego, road = np.zeros((60, 120), np.uint8), np.zeros((60, 120), np.uint8)
    road[20:, 10:90] = road[20:, 95:] = 1
    ego[25:, 40:50] = 1
    above = np.zeros((60, 120), bool)
    above[:20] = True
    return ego, road, above


def test_two_way_road_right_of_the_strip_is_opposite():
    ego, road, above = scene()
    road[30:40, 60:70] = IG                       # undecided road between road pixels
    ego[45:50, 60:70] = road[45:50, 60:70] = IG   # a vehicle
    lab = O.opposite_label(ego, road, above, True, margin=0.5)
    assert (lab[25:, 10:50] == 0).all()           # left of the strip and the strip itself
    assert (lab[25:30, 50:55] == IG).all() and (lab[25:30, 55:90] == 1).all()   # rest of the own lane, then opposite
    assert (lab[30:40, 60:70] == 1).all() and (lab[45:50, 60:70] == IG).all()
    assert (lab[:20] == 0).all() and (lab[20:25, 60:80] == IG).all()            # sky; beyond the end of the strip


def test_divided_road_leaves_the_far_side_open():
    ego, road, above = scene()
    lab = O.opposite_label(ego, road, above, False)
    assert (lab[25:, 10:90] == 0).all() and (lab[25:, 90:] == IG).all() and (lab[:20] == 0).all() and not (lab == 1).any()
    night = O.opposite_label(ego, road, above, False, undecided=True)
    assert (night[25:, 50:] == IG).all() and (night[25:, 10:50] == 0).all()


def test_strip_hidden_by_a_vehicle_is_interpolated():
    ego, road, above = scene()
    ego[35:45] = IG
    assert (O.strip_edges(ego)[1][25:] == 49).all()
    assert (O.opposite_label(ego * 0, road, above, True) == IG).all()           # no strip: nothing is known


def test_layout_flags_and_margin():
    assert O.layout_flags("two_way", "day", C) == (True, False)
    assert O.layout_flags("divided", "day", C) == (False, False) and O.layout_flags("none", "night", C) == (False, True)
    assert O.layout_flags("mixed", "day", C) is None
    assert O.lane_margin(C) == pytest.approx(0.472, abs=1e-3)


def test_tags_cover_the_training_clips_and_no_night_clip_is_two_way():
    read = lambda f: {(r["dataset"], r["clip"]): r for r in D.read_csv(os.path.join(ROOT, "results", f))}  # noqa: E731
    lay, cond = read("clip_layout.csv"), read("clip_conditions.csv")
    assert set(lay) <= set(cond) and {r["layout"] for r in lay.values()} <= {"two_way", "divided", "none", "mixed"}
    assert not [k for k, r in lay.items() if r["layout"] == "two_way" and cond[k]["condition"] in C["undecided_conditions"]]


def test_frame_list_flags_and_weighted_draw(tmp_path):
    def write(name, rows):
        with open(tmp_path / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return str(tmp_path / name)
    clips = {"a": "two_way", "b": "divided"}
    man = write("m.csv", [{"name": f"{k}{i}", "dataset": "meteor", "clip": k, "hor_row_left": 5, "hor_row_right": 5}
                          for k in clips for i in range(100)])
    cond = write("c.csv", [{"dataset": "meteor", "clip": k, "condition": "day"} for k in clips])
    lay = write("l.csv", [{"dataset": "meteor", "clip": k, "layout": v} for k, v in clips.items()])
    bad = write("b.csv", [{"name": "a0"}])
    rows = D.frame_list(man, cond, bad, lay, C)
    assert rows[0]["opposite"] == (True, False) and rows[-1]["opposite"] == (False, False)
    idx = D.epoch_sample(rows, {"meteor_day": 1.0}, 50, 0, 0)
    assert sum(rows[i]["clip"] == "meteor_a" for i in idx) == 40               # weight 4 against 1
    assert "layout" not in D.frame_list(man, cond, bad)[0]


def test_three_labels_pack():
    v = np.array([0, 1, IG], np.uint8)
    labs = [x.astype(np.uint8) for x in np.meshgrid(v, v, v)]
    assert all((x == y).all() for x, y in zip(labs, D.unpack(D.pack(*labs), 3)))


def test_opposite_loss_is_separate_and_inside_road():
    lab = torch.zeros(1, 3, 16, 16, dtype=torch.long)
    lab[:, :2] = IG
    lab[:, 2, 8:] = 1
    z = torch.zeros(1, 3, 16, 16, requires_grad=True)
    args = (T.OhemCE(), torch.nn.CrossEntropyLoss(ignore_index=IG))
    loss, part = T.p8_loss([z, z, torch.zeros(1, 1, 16, 16)], lab, torch.zeros(1, 16, 16), 1.0, *args)
    loss.backward()
    assert part["ego"] == part["road"] == 0 and part["opposite"] > 0
    assert z.grad[0, 2, 8:].max() < 0 < z.grad[0, 2, :8].min()
    hi = torch.full((1, 3, 16, 16), -4.0)
    hi[:, 2] = 4
    assert T.p8_loss([hi, hi, torch.zeros(1, 1, 16, 16)], lab, torch.zeros(1, 16, 16), 1.0, *args)[1]["hierarchy"] > 0.9


def test_rule_and_verdict():
    ego, road, _ = scene()
    pred = N.rule_prediction(ego == 1, road == 1)
    assert pred[30:, 52:89].all() and not pred[:, :49].any() and not pred[:, 95:].any()
    good = {"prob_better": 0.95}
    same = {"ego": {"gain_ci95": [-1, 1]}, "road": {"gain_ci95": [-1, 1]}}
    assert N.verdict({"iou": 0.55}, good, same, 0.0, C["model"], 0.01)["result"] == "PASS"
    worse = {**same, "road": {"gain_ci95": [-3, -1]}}
    assert N.verdict({"iou": 0.55}, good, worse, 0.0, C["model"], 0.01)["checks"]["road_not_worse"] == "FAIL"
    assert N.verdict({"iou": 0.45}, good, same, 0.0, C["model"], 0.01)["result"] == "FAIL"
