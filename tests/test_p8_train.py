"""P8: frame balance, label packing, loss, training with restart, version C labels, scorer and the keep rule."""
import csv
import importlib.util
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [os.path.join(ROOT, d) for d in ("labelling", "training", "eval")]
torch = pytest.importorskip("torch")
import yaml  # noqa: E402
import p8_data as D  # noqa: E402
import p8_eval as V  # noqa: E402
import road_probe as R  # noqa: E402
import train_p8 as T  # noqa: E402

IG = 255
CFG = yaml.safe_load(open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8"))["p8_ego_road"]


def rows_for(sizes):
    return [{"name": f"{g}_{c}_{i}", "clip": f"{g}_{c}", "group": g, "ego_ok": True}
            for g, clips in sizes.items() for c, n in enumerate(clips) for i in range(n)]


def test_epoch_is_balanced_spread_and_repeatable():
    rows = rows_for({"meteor_day": [400, 100], "meteor_night": [60, 40], "meteor_dusk": [30], "bengaluru_day": [50]})
    idx = D.epoch_sample(rows, CFG["group_share"], 100, 0, 3)
    assert idx == D.epoch_sample(rows, CFG["group_share"], 100, 0, 3) != D.epoch_sample(rows, CFG["group_share"], 100, 0, 4)
    assert len(set(idx)) == 100                                        # no frame twice
    n = {g: sum(rows[i]["group"] == g for i in idx) for g in CFG["group_share"]}
    assert n == {"meteor_day": 55, "meteor_night": 30, "meteor_dusk": 5, "bengaluru_day": 10}
    big = sorted(i for i in idx if rows[i]["clip"] == "meteor_day_0")
    assert 33 <= len(big) <= 40 and max(np.diff(big)) <= 2 * 400 / len(big) + 1   # 2 : 1 by square root, spread out
    with pytest.raises(SystemExit):
        D.epoch_sample(rows, {"meteor_day": 1.0}, 10, 0, 0)


def test_allocate_respects_caps():
    assert D.allocate(10, np.array([1.0, 1.0, 1.0]), np.array([2, 100, 100])).tolist() in ([2, 4, 4],)
    assert D.allocate(7, np.array([1.0, 1.0]), np.array([4, 3])).tolist() == [4, 3]
    with pytest.raises(SystemExit):
        D.allocate(9, np.array([1.0]), np.array([8]))


def test_pack_round_trip():
    v = np.array([0, 1, IG], np.uint8)
    ego, road = [x.astype(np.uint8) for x in np.meshgrid(v, v)]
    e, r = D.unpack(D.pack(ego, road))
    assert (e == ego).all() and (r == road).all()
    e, r = D.unpack(np.full((2, 2), IG, np.uint8))                      # the warp's border value
    assert (e == IG).all() and (r == IG).all()


def test_boundary_only_at_real_edges():
    ego = np.zeros((60, 90), np.uint8)
    ego[:, 40:50] = 1
    road = np.full((60, 90), IG, np.uint8)
    road[:, :10], road[:, 30:60] = 0, 1                               # road touches only undecided areas
    b = D.boundary_target(ego, road)
    assert b[30, 40] == 1 and b[30, 45] == 0                          # ego edge, ego interior
    assert b[30, 30] == IG and b[30, 20] == IG and b[30, 5] == 0      # end of the labelled road is not an edge
    road[:, 10:30] = 0
    assert D.boundary_target(ego, road)[30, 30] == 1


def test_loss_uses_each_channels_own_mask_and_hierarchy():
    lab = torch.zeros(1, 2, 16, 16, dtype=torch.long)
    lab[:, 0] = IG                                                    # no ego label in this frame
    lab[:, 1, 8:] = 1
    bd = torch.zeros(1, 16, 16)
    z = torch.zeros(1, 2, 16, 16, requires_grad=True)
    outs = [z, z, torch.zeros(1, 1, 16, 16)]
    args = (T.OhemCE(), torch.nn.CrossEntropyLoss(ignore_index=IG))
    loss, part = T.p8_loss(outs, lab, bd, 1.0, *args)
    loss.backward()
    assert torch.isfinite(loss) and part["ego"] == 0 and part["road"] > 0
    assert z.grad[0, 1, :8].min() > 0 and z.grad[0, 1, 8:].max() < 0  # pushes road down on 0, up on 1
    hi = torch.stack([torch.full((16, 16), 4.0), torch.full((16, 16), -4.0)])[None]
    assert T.p8_loss([hi, hi, outs[2]], lab, bd, 1.0, *args)[1]["hierarchy"] > 0.9
    assert T.p8_loss([-hi, -hi, outs[2]], lab, bd, 1.0, *args)[1]["hierarchy"] == 0


def test_fill_changes_only_undecided_ordinary_pixels():
    road = np.array([[1, 0, IG, IG, IG, IG]], np.uint8)
    usable = np.array([[1, 1, 1, 1, 1, 0]], bool)
    score = np.array([[-1.0, 1.0, 0.5, -0.6, -0.45, 0.9]])
    assert R.fill(road, usable, score, 0.4, -0.5).tolist() == [[1, 0, 1, 0, IG, IG]]
    none = np.array([[0, IG]], np.uint8)                              # frame without road label: left alone
    assert R.fill(none, np.ones((1, 2), bool), np.ones((1, 2)), 0.4, -0.5).tolist() == none.tolist()


def hists(p_road, n=20):
    """Frames with 100 road pixels, a share ``p_road`` of them found, and 100 not-road pixels, all right."""
    h = np.zeros((n, 2, V.E.BINS), int)
    h[:, 1, 90], h[:, 1, 5], h[:, 0, 5] = int(100 * p_road), 100 - int(100 * p_road), 100
    return h


def test_keep_rule():
    rule = CFG["keep_rule"]
    a = {"road": hists(0.70), "ego": hists(0.60)}
    assert V.keep_second(a, {"road": hists(0.75), "ego": hists(0.60)}, rule, 200)["keep_second"]
    assert not V.keep_second(a, {"road": hists(0.70), "ego": hists(0.60)}, rule, 200)["keep_second"]
    assert not V.keep_second(a, {"road": hists(0.75), "ego": hists(0.50)}, rule, 200)["keep_second"]   # ego got worse


def test_temperature_softens_overconfidence():
    h = np.zeros((2, V.E.BINS))
    h[1, 98], h[0, 98], h[0, 1], h[1, 1] = 80, 20, 80, 20             # says 98%, is right 80%
    t = V.temperature(h)
    assert t["temperature"] > 2 and t["ece_after"] < t["ece_before"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("p8")
    for k in ("images", "ego", "road", "val/hand"):
        (d / k).mkdir(parents=True)
    rng, man, cond = np.random.default_rng(0), [], []
    groups = [("meteor", "cd", "day"), ("meteor", "cn", "night"), ("meteor", "ck", "dusk"), ("bengaluru", "cb", "day")]
    for ds, clip, c in groups:
        cond.append({"dataset": ds, "clip": clip, "condition": c})
        for i in range(12):
            n = f"{ds}_{clip}_{i:06d}"
            img = rng.integers(0, 50, (544, 960, 3), np.uint8)
            img[272:] += 120
            ego, road = np.zeros((544, 960), np.uint8), np.zeros((544, 960), np.uint8)
            road[272:], road[272:, 600:], road[496:], ego[496:] = 1, IG, IG, IG
            if i:
                ego[300:496, 400:560] = 1                              # frame 0 of each clip has no ego label
            cv2.imwrite(str(d / "images" / f"{n}.jpg"), img)
            cv2.imwrite(str(d / "ego" / f"{n}.png"), ego)
            cv2.imwrite(str(d / "road" / f"{n}.png"), road)
            man.append({"name": n, "dataset": ds, "clip": clip, "hor_row_left": 272, "hor_row_right": 272})
    layout = [{"dataset": ds, "clip": clip, "layout": "divided" if c == "night" else "two_way"} for ds, clip, c in groups]
    for path, rs in (("layout.csv", layout), ("manifest.csv", man), ("cond.csv", cond), ("bad.csv", [{"name": man[1]["name"], "reason": "x"}])):
        with open(d / path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    from hand_label_p5 import EGO, OPP, ROAD
    hand = np.zeros((544, 960), np.uint8)
    hand[272:] |= ROAD
    hand[300:, 400:560] |= EGO
    hand[300:, 600:] |= OPP
    log = {}
    for i, c in enumerate(("day", "night")):
        cv2.imwrite(str(d / "val" / f"v{i}.jpg"), img)
        cv2.imwrite(str(d / "val" / "hand" / f"v{i}.png"), hand)
        np.savez(d / "val" / f"v{i}.npz", valid=np.ones((544, 960), bool), obstacle=np.zeros((544, 960), bool),
                 hood=np.zeros((544, 960), bool), rows=np.array([0, 496]), horizon=np.full(960, 272.0))
        log[f"v{i}"] = {"status": "labelled", "condition": c}
    (d / "val" / "hand" / "log.json").write_text(json.dumps(log))
    return d


def test_empty_and_listed_ego_labels_give_no_ego_loss(data):
    rows = D.frame_list(str(data / "manifest.csv"), str(data / "cond.csv"), str(data / "bad.csv"))
    ds = D.EgoRoad(str(data / "images"), str(data / "ego"), str(data / "road"), rows, (768, 448), 0)
    for k, used in ((0, False), (1, False), (2, True)):
        ego, road = ds.labels(rows[k])
        assert (ego != IG).any() == used and (road == 1).any()
    x, lab, bd = ds[2]
    assert x.shape == (3, 448, 768) and lab.shape == (2, 448, 768) and set(lab.unique().tolist()) == {0, 1, IG}


@pytest.mark.skipif(importlib.util.find_spec("mlflow") is None, reason="mlflow not installed")
def test_train_restart_and_score(data, tmp_path):
    from p1_model import build_model
    torch.manual_seed(0)
    torch.save({"state_dict": build_model(augment=True).state_dict()}, tmp_path / "init.pt")
    common = ["--images", str(data / "images"), "--ego", str(data / "ego"), "--road", str(data / "road"),
              "--manifest", str(data / "manifest.csv"), "--workers", "0"]

    def run(script, *extra):
        return subprocess.run([sys.executable, os.path.join(ROOT, *script), *extra], capture_output=True, text=True)

    def train(*extra):
        return run(("training", "train_p8.py"), *common, "--conditions", str(data / "cond.csv"), "--ego-exclude",
                   str(data / "bad.csv"), "--val", str(data / "val"), "--pretrained", str(tmp_path / "init.pt"), "--out",
                   str(tmp_path / "a"), "--batch", "2", "--steps", "2", "--epochs", "2", "--tracking-uri",
                   "sqlite:///" + str(tmp_path / "ml.db"), *extra)
    a = train()
    assert a.returncode == 0, a.stderr[-2000:]
    assert "val_road_iou" in a.stdout and "val_ego_iou" in a.stdout
    os.remove(tmp_path / "a" / "final.pt")
    b = train()
    assert b.returncode == 0 and "resumed after epoch 1" in b.stdout and (tmp_path / "a" / "final.pt").exists()
    assert train("--epochs", "3").returncode != 0
    w = str(tmp_path / "a" / "final.pt")
    s = run(("eval", "p8_eval.py"), "score", "--name", "a", "--weights", w, "--val", str(data / "val"), "--idd",
            str(tmp_path / "none"), "--results", str(tmp_path / "p8.json"), "--per-frame", str(tmp_path / "pf"))
    assert s.returncode == 0, s.stderr[-2000:]
    res = json.loads((tmp_path / "p8.json").read_text())["a"]
    assert set(res["threshold_fixed"]["p5_val_ego"]) == {"all", "day", "night"} and res["collapse"]["result"] in ("PASS", "FAIL")
    c = run(("eval", "p8_eval.py"), "compare", "--first", "a", "--second", "a", "--results", str(tmp_path / "p8.json"),
            "--per-frame", str(tmp_path / "pf"))
    assert c.returncode == 0 and not json.loads((tmp_path / "p8.json").read_text())["compare_a_a"]["keep_second"]
    o = train("--layout", str(data / "layout.csv"), "--out", str(tmp_path / "o"), "--epochs", "1")
    assert o.returncode == 0 and "val_opposite_iou" in o.stdout and "loss_opposite" in o.stdout, o.stderr[-2000:]
    q = run(("eval", "p9_eval.py"), "--weights", str(tmp_path / "o" / "final.pt"), "--reference", w, "--val", str(data / "val"),
            "--results", str(tmp_path / "p9.json"))
    assert q.returncode == 0, q.stderr[-2000:]
    m = json.loads((tmp_path / "p9.json").read_text())["model"]
    assert m["frames_with_opposite_lane"] == 2 and set(m["against_version_c"]) == {"ego", "road"} and m["result"] in ("PASS", "FAIL")


class ColourDino:
    """Stands in for DINOv2: a patch's features are its mean colour."""
    grid, hw = (38, 68), (532, 952)

    def __init__(self, *_):
        pass

    def __call__(self, imgs):
        f = np.stack([cv2.resize(i, (68, 38), interpolation=cv2.INTER_AREA).reshape(-1, 3) for i in imgs]).astype(np.float32)
        return torch.from_numpy(f / np.linalg.norm(f, axis=2, keepdims=True))


def test_version_c_labels_learn_the_shoulder(data, tmp_path, monkeypatch):
    """Grey road, brown shoulder that P6 left undecided in every frame but labelled not-road in its upper part."""
    names = [r["name"] for r in csv.DictReader(open(data / "manifest.csv"))]
    for k in ("images", "ego", "road"):
        (tmp_path / k).mkdir()
    for i, n in enumerate(names):
        img = np.full((544, 960, 3), 200, np.uint8)
        img[272:], img[272:, 600:] = (100, 100, 100), (30, 80, 150)
        ego, road = np.zeros((544, 960), np.uint8), np.zeros((544, 960), np.uint8)
        road[272:], road[272:, 500:], road[272:350, 600:], road[496:], ego[496:] = 1, IG, 0, IG, IG
        ego[400:440, 700:760] = IG                                      # a vehicle on the shoulder
        if i == 0:
            road[road == 1] = IG                                       # frame without a road label
        for k, x, e in (("images", img, ".png"), ("ego", ego, ".png"), ("road", road, ".png")):
            cv2.imwrite(str(tmp_path / k / (n + (".jpg" if k == "images" else e))), x)
    man = list(csv.DictReader(open(data / "manifest.csv")))
    with open(tmp_path / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(man[0]))
        w.writeheader()
        w.writerows(man)
    monkeypatch.setattr(R.L, "Dino", ColourDino)

    def run(cmd):
        monkeypatch.setattr(sys, "argv", ["x", cmd, "--out", str(tmp_path / "c"), "--images", str(tmp_path / "images"), "--ego",
                            str(tmp_path / "ego"), "--road", str(tmp_path / "road"), "--manifest", str(tmp_path / "manifest.csv"),
                            "--conditions", str(data / "cond.csv"), "--ego-exclude", str(data / "bad.csv"), "--frames", "20", "--workers", "0"])
        R.main()
    run("fit")
    first = (tmp_path / "c" / "probe.npz").read_bytes()
    run("fit")
    assert (tmp_path / "c" / "probe.npz").read_bytes() == first          # a restart keeps the classifier
    run("build")
    out = [cv2.imread(str(tmp_path / "c" / "road" / (n + ".png")), cv2.IMREAD_UNCHANGED) for n in names]
    assert len(out) == 48 and (out[0] == cv2.imread(str(tmp_path / "road" / (names[0] + ".png")), cv2.IMREAD_UNCHANGED)).all()
    o = out[5]
    assert (o[300:490, 505:580] == 1).all() and (o[360:390, 620:] == 0).all()   # undecided road / shoulder filled
    assert (o[400:440, 700:760] == IG).all() and (o[496:] == IG).all()          # vehicle and cropped rows untouched
    gap = [tmp_path / "c" / "road" / (names[k] + ".png") for k in (3, 5)]
    gap[0].unlink()
    gap[1].write_bytes(b"")                                                      # left behind by a sudden stop
    run("build")
    assert len(list((tmp_path / "c" / "road").iterdir())) == 48
    assert (cv2.imread(str(gap[1]), cv2.IMREAD_UNCHANGED) == o).all() and gap[0].stat().st_size > 0
    np.savez(tmp_path / "c" / "probe.npz", w=np.zeros(4))
    with pytest.raises(SystemExit):
        run("build")
