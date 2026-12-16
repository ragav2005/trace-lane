"""P6 road labels: seed geometry, similarity thresholds, label rules, and the features -> build -> report path."""
import csv
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "labelling"))
torch = pytest.importorskip("torch")
pytest.importorskip("skimage")
import road_labels as R  # noqa: E402
from ego_labels import IGNORE  # noqa: E402

H, W = 544, 960
K = np.array([[831.4, 0, 480], [0, 831.4, 272], [0, 0, 1.0]])
N_UP = np.array([0.0, -1.0, 0.0])  # camera y points down; the road normal points up
C = R.cfg()


def test_ground_distance_and_horizon():
    d = R.ground_distance(K, N_UP, 1.5, H, W)
    assert np.isinf(d[:272]).all()                      # at and above the horizon row
    col = d[273:, 480]
    assert np.all(np.diff(col) < 0)                     # nearer further down the image
    v = 1.5 * 831.4 / 10.0 + 272                        # row where the ground is 10 m ahead
    assert abs(d[int(v), 480] - 10.0) < 0.2


def test_seed_is_central_part_of_strip_in_range():
    d = R.ground_distance(K, N_UP, 1.5, H, W)
    ego = np.zeros((H, W), bool)
    ego[280:, 400:560] = True
    s = R.seed_mask(ego, d, (4.0, 15.0), 0.5)
    rows = np.where(s.any(1))[0]
    assert d[rows.min(), 480] <= 15.0 and d[rows.max(), 480] >= 4.0
    assert (d[s] >= 4.0).all() and (d[s] <= 15.0).all()
    cols = np.where(s.any(0))[0]
    assert cols.min() >= 440 and cols.max() <= 520      # central half of 400..559


def test_straight_corridor_width():
    m = R.straight_corridor(K, N_UP, 1.5, H, W, 1.8)
    r = int(1.5 * 831.4 / 10.0 + 272)                   # 10 m ahead: 1.8 m is ~150 px wide
    assert abs(m[r].sum() - 1.8 * 831.4 / 10.0) < 4
    assert not m[:272].any()


def test_clip_similarity_thresholds_and_too_few_seeds():
    g = torch.Generator().manual_seed(0)
    road_dir = torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)
    other = torch.nn.functional.normalize(torch.randn(16, generator=g), dim=0)
    n, p = 4, 100
    f = torch.zeros(n, p, 16)
    f[:, :60] = road_dir + 0.05 * torch.randn(n, 60, 16, generator=g)
    f[:, 60:] = other + 0.05 * torch.randn(n, 40, 16, generator=g)
    f = torch.nn.functional.normalize(f, dim=-1)
    seeds = torch.zeros(n, p, dtype=torch.bool)
    seeds[:, :10] = True
    ground = torch.ones(n, p, dtype=torch.bool)
    sim, info = R.clip_similarity(f, seeds, ground, C)
    assert info["t_lo"] == pytest.approx(info["t_hi"] - C["thr_margin"])
    assert (sim[:, :60] >= info["t_hi"]).mean() > 0.8   # road patches pass
    assert (sim[:, 60:] < info["t_lo"]).all()           # the rest are not road
    sim, info = R.clip_similarity(f, seeds & False, ground, C)
    assert sim is None and info["n_seed_patches"] == 0


def test_road_label_rules():
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    grid = np.full((38, 68), 0.2, np.float32)
    grid[20:, 20:48] = 0.9
    ground = R.below_horizon(np.full(W, 272.0), H)
    ignore = np.zeros((H, W), bool)
    ignore[500:] = True
    grid_all = np.full((38, 68), 0.9, np.float32)
    lab = R.road_label(grid_all, 0.5, 0.4, frame, ground, ignore, C)
    assert (lab[:272] == 0).all()                       # never road above the horizon
    assert (lab[500:] == IGNORE).all()                  # ignored pixels stay ignored
    lab = R.road_label(grid, 0.5, 0.4, frame, ground, ignore, C)
    assert (lab[400:480, 400:600] == 1).mean() > 0.9
    assert (lab[400:480, :150] == 0).mean() > 0.9


def test_demote_footprint_that_fails_road_test():
    ego = np.array([[1, 1, 0, IGNORE]], np.uint8)
    road = np.array([[1, 0, 0, IGNORE]], np.uint8)
    e, r, n = R.demote(ego, road)
    assert n == 1
    assert e.tolist() == [[1, IGNORE, 0, IGNORE]] and r.tolist() == [[1, IGNORE, 0, IGNORE]]


def test_shoulder_band():
    road = np.zeros((100, 100), bool)
    road[:, 40:60] = True
    ground = np.ones_like(road)
    b = R.shoulder_band(road, ground, (3, 10))
    assert b[50, 30] and not b[50, 38] and not b[50, 20] and not b[50, 50]


class FakeDino:
    """Stands in for DINOv2: the patch feature is the patch's mean colour."""
    grid = (38, 68)

    def __call__(self, frames):
        import cv2
        x = np.stack([cv2.resize(f, (68, 38), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32)
        x = torch.from_numpy(x.reshape(len(frames), -1, 3)) - 100.0  # centred, so grey and green differ
        return torch.nn.functional.normalize(torch.cat([x, torch.ones_like(x[..., :1]) * 20], -1), dim=-1)


def test_features_build_report_end_to_end(tmp_path, monkeypatch):
    import cv2
    labels, out = tmp_path / "labels_p4", tmp_path / "labels_p6"
    for d in ("images", "labels"):
        (labels / d).mkdir(parents=True)
    hor = 272
    rows = []
    for i in range(3):
        img = np.zeros((H, W, 3), np.uint8)
        img[:hor] = (230, 200, 150)                     # sky
        img[hor:] = (40, 160, 40)                       # verge
        img[hor:, 300:660] = (90, 90, 90)               # road
        lab = np.zeros((H, W), np.uint8)
        lab[300:496, 440:520] = 1
        lab[496:] = IGNORE
        name = f"meteor_c1_{i:06d}"
        cv2.imwrite(str(labels / "images" / f"{name}.jpg"), img)
        cv2.imwrite(str(labels / "labels" / f"{name}.png"), lab)
        rows.append({"name": name, "dataset": "meteor", "clip": "c1", "height_m": "1.5"})
    with open(labels / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    geo = tmp_path / "meteor_c1_geometry.npz"
    np.savez(geo, K_virtual=K, n_mount=N_UP, dataset="meteor")
    monkeypatch.setattr(R, "Dino", lambda *a, **k: FakeDino())
    ns = dict(labels=str(labels), out=str(out), geometry=[str(geo)], shard=[0, 1], device="cpu")
    R.cmd_features(type("A", (), ns))
    R.cmd_build(type("A", (), ns))
    road = cv2.imread(str(out / "road" / "meteor_c1_000000.png"), cv2.IMREAD_UNCHANGED)
    assert (road[350:480, 320:640] == 1).mean() > 0.9   # the grey carriageway, well beyond the seed strip
    assert (road[350:480, :250] == 0).mean() > 0.9      # verge
    assert (road[:hor] == 0).all() and (road[496:] == IGNORE).all()
    res = tmp_path / "p6.json"
    R.cmd_report(type("A", (), {"out": str(out), "results": str(res)}))
    rep = json.load(open(res))["train_labels"]
    assert rep["frames"] == 3 and rep["footprint_only_clips"] == []
    png = out / "road" / "meteor_c1_000000.png"
    png.unlink()
    R.cmd_build(type("A", (), ns))                      # finished clips are skipped
    assert not png.exists()
    monkeypatch.setattr(R, "cfg", lambda: {**C, "thr_margin": C["thr_margin"] + 0.05})
    with pytest.raises(SystemExit, match="older settings"):
        R.cmd_report(type("A", (), {"out": str(out), "results": str(res)}))
    R.cmd_build(type("A", (), ns))                      # ... unless the settings changed
    assert png.exists()


def test_bonnet_mask():
    c = {"bonnet_polygons": {"111": [[0, 500], [959, 500], [959, 543], [0, 543]], "222": []}}
    m, _ = R.bonnet_mask("bengaluru", "111_c00", c)
    assert m[500:].all() and not m[:500].any()
    assert not R.bonnet_mask("bengaluru", "222_c00", c)[0].any()
    assert not R.bonnet_mask("meteor", "REC_x", c)[0].any()
    with pytest.raises(SystemExit, match="333"):
        R.bonnet_mask("bengaluru", "333_c00", c)
