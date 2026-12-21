"""P9 road map: positions, one-way / two-way answers, the GPS offset fit, and the rule that uses them."""
import os
import sys

import numpy as np
import pytest

for d in ("labelling", "eval", "training"):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d))
import p9_eval as P  # noqa: E402
import p9_map_eval as M  # noqa: E402
import road_map as R  # noqa: E402

C = {"max_fix_age_s": 5, "heading_travel_m": 15, "max_distance_m": 25, "min_heading_cos": 0.85, "when_unknown": "two_way"}
LAT, LON = 17.41, 78.41


def at(east, north):
    return [LAT + north / R.M_LAT, LON + east / R.m_lon(LAT)]


def way(k, points, oneway="no", highway="primary"):
    return {"id": k, "highway": highway, "oneway": oneway, "line": [at(*p) for p in points]}


def drive(points):
    return np.array([[t, *at(*p)] for t, p in enumerate(points)])


NORTH = drive([(0, 10 * k) for k in range(10)])


def test_positions_use_the_spherical_earth():
    la, lo = np.radians([17.4, 78.4])
    xyz = 6381000 * np.array([[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])
    assert R.latlon(xyz)[0] == pytest.approx([17.4, 78.4], abs=1e-9)


@pytest.mark.parametrize("oneway, highway, drawn_north, want", [
    ("no", "primary", True, "two_way"), ("no", "primary", False, "two_way"), ("yes", "primary", True, "one_way"),
    ("-1", "primary", False, "one_way"), ("yes", "primary", False, "unknown"), ("no", "motorway", True, "one_way")])
def test_layout_follows_the_direction_of_travel(oneway, highway, drawn_north, want):
    line = [(2, -50), (2, 200)]
    m = R.RoadMap([way(1, line if drawn_north else line[::-1], oneway, highway)], C)
    assert m.layout(NORTH, 4.0) == want


def test_nearest_parallel_road_decides_and_crossings_are_ignored():
    ways = [way(1, [(3, -50), (3, 200)], "yes"), way(2, [(15, -50), (15, 200)]), way(3, [(-50, 40), (50, 40)])]
    assert R.RoadMap(ways, C).layout(NORTH, 4.0) == "one_way"
    assert R.RoadMap(ways[1:], C).layout(NORTH, 4.0) == "two_way"
    assert R.RoadMap(ways[2:], C).layout(NORTH, 4.0) == "unknown"


def test_unknown_without_a_fix_a_tile_or_movement():
    ways = [way(1, [(2, -50), (2, 200)])]
    m = R.RoadMap(ways, C)
    assert m.layout(NORTH, 30.0) == "unknown" and m.layout(np.zeros((0, 3)), 0.0) == "unknown"
    assert m.layout(drive([(0, 0)] * 5), 2.0) == "unknown"
    assert R.RoadMap(ways, C, set()).layout(NORTH, 4.0) == "unknown"


def test_offset_is_recovered():
    m = R.RoadMap([way(1, [(0, -300), (0, 300)]), way(2, [(-300, 0), (300, 0)])], C, {R.tile_of(LAT, LON)})
    tracks = {"n": drive([(-30, -200 + 15 * k - 20) for k in range(27)]), "e": drive([(-200 + 15 * k - 30, -20) for k in range(27)])}
    f = R.fit_offset(m, tracks)
    assert f["offset_east_north_m"] == [30, 20] and f["distance_m_p50_p95"][1] < 1


def test_rule_marks_the_road_right_of_the_lane():
    ego, road = np.zeros((100, 200), bool), np.zeros((100, 200), bool)
    ego[40:, 60:100], road[40:, 20:180], road[5:8, 190:195] = True, True, True
    p = P.rule_prediction(ego, road)
    assert p[40:, 101:180].all() and not p[:, :99].any() and not p[:40].any()
    assert not P.rule_prediction(np.zeros_like(ego), road).any()


def test_summary_switches_the_rule_off_on_one_way_roads():
    rule = np.array([[80, 10, 10], [0, 50, 0], [60, 20, 20]], float)
    empty = np.array([[0, 0, 90], [0, 0, 0], [0, 0, 80]], float)
    has = np.array([True, False, True])
    s = M.summary(rule, empty, np.array(["two_way", "one_way", "unknown"]), has, np.array(["day"] * 3), np.array(["a", "b", "c"]), C, 200)
    assert s["rule_with_map"]["all"]["iou"] == pytest.approx(140 / 200) and s["rule_everywhere"]["all"]["iou"] == pytest.approx(140 / 250)
    assert s["false_lane_frames"] == {"rule_with_map": 0, "rule_everywhere": 1}
    assert s["rule_with_map"]["map_answered"]["frames"] == 2
