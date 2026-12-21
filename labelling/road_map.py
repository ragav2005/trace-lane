"""P9: is the road ahead one-way or two-way? Read from OpenStreetMap at the car's GPS position.

  python labelling/road_map.py gps      # GPS tracks of the tagged and the held-out METEOR clips -> runs/p9_map/tracks.json
  python labelling/road_map.py tiles    # roads around them, cut from an OpenStreetMap extract -> data/raw/osm/tiles/
  python labelling/road_map.py offset   # constant GPS offset, fitted on the tagged training clips
  python labelling/road_map.py check    # map answer against the road layout tags

METEOR stores positions as x, y, z made with a spherical Earth: read as WGS84 they are about 12 km off. After the
spherical conversion a constant offset of some 40 m remains (configs/gates.yaml, p9_map). A divided road is drawn as two
one-way lines in OpenStreetMap. Map data (c) OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import zipfile
from collections import Counter
from multiprocessing import Pool

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meteor_find_turn_clips import clip_gps, drop_glitches  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
XML = os.path.join(ROOT, "data", "raw", "meteor", "extracted", "METEOR_Dataset", "Frame XML Annotations")
M_LAT = 110574.0          # metres per degree of latitude
TILE_DEG = 0.04
TILE_BORDER_DEG = 0.001
EXTRACT_URL = "https://download.geofabrik.de/asia/india/southern-zone/southern-zone-261221.osm.pbf"
ROADS = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|living_street|road"


def m_lon(lat: float) -> float:
    return 111320.0 * math.cos(math.radians(lat))


def latlon(xyz: np.ndarray) -> np.ndarray:
    """(N, 2) degrees from METEOR's spherical x, y, z."""
    x, y, z = np.asarray(xyz, float).T
    return np.degrees(np.c_[np.arctan2(z, np.hypot(x, y)), np.arctan2(y, x)])


def tile_of(lat: float, lon: float) -> tuple[int, int]:
    return math.floor(lat / TILE_DEG), math.floor(lon / TILE_DEG)


def settings() -> dict:
    with open(os.path.join(ROOT, "configs", "gates.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["p9_map"]


class RoadMap:
    """Road segments with their direction rules, and the layout at a point of a GPS track."""

    def __init__(self, ways: list[dict], c: dict, tiles: set[tuple[int, int]] | None = None) -> None:
        self.c, self.tiles = c, tiles
        seg, kind = [], []
        for w in ways:
            one = 1 if w["oneway"] in ("yes", "1", "true") else -1 if w["oneway"] == "-1" else int(w["highway"].startswith("motorway"))
            for a, b in zip(w["line"], w["line"][1:]):
                seg.append((*a, *b))
                kind.append(one)
        self.seg, self.kind = np.array(seg, float).reshape(-1, 4), np.array(kind, int)
        self.lo = np.minimum(self.seg[:, :2], self.seg[:, 2:])
        self.hi = np.maximum(self.seg[:, :2], self.seg[:, 2:])

    def near(self, p: np.ndarray, radius_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Indices, start points and vectors (metres east, north of ``p``) of the segments around ``p``."""
        k = np.array([M_LAT, m_lon(p[0])])
        d = radius_m / k
        i = np.flatnonzero((self.lo < p + d).all(1) & (self.hi > p - d).all(1))
        a, b = ((self.seg[i, s:s + 2] - p) * k for s in (0, 2))
        return i, a[:, ::-1], (b - a)[:, ::-1]

    def layout(self, track: np.ndarray, t: float) -> str:
        """'one_way', 'two_way' or 'unknown' at time ``t`` of a (time, lat, lon) track.

        The nearest road that runs along the direction of travel decides; a one-way road must also point that way."""
        c = self.c
        if not len(track):
            return "unknown"
        i = int(np.argmin(np.abs(track[:, 0] - t)))
        p = track[i, 1:]
        if abs(track[i, 0] - t) > c["max_fix_age_s"] or (self.tiles is not None and tile_of(*p) not in self.tiles):
            return "unknown"
        k, j0, j1 = np.array([M_LAT, m_lon(p[0])]), i, i
        step = np.zeros(2)
        while np.hypot(*step) < c["heading_travel_m"] and (j0 > 0 or j1 < len(track) - 1):
            j0, j1 = max(0, j0 - 1), min(len(track) - 1, j1 + 1)
            step = ((track[j1, 1:] - track[j0, 1:]) * k)[::-1]
        idx, a, v = self.near(p, c["max_distance_m"])
        if not len(idx) or not np.hypot(*step):
            return "unknown"
        size = np.maximum((v ** 2).sum(1), 1e-6)
        dist = np.hypot(*(a + np.clip(-(a * v).sum(1) / size, 0, 1)[:, None] * v).T)
        along = v @ step / np.sqrt(size) / np.hypot(*step)
        kind = self.kind[idx]
        ok = (dist < c["max_distance_m"]) & (np.where(kind, along * kind, np.abs(along)) > c["min_heading_cos"])
        if not ok.any():
            return "unknown"
        return "one_way" if kind[ok][np.argmin(dist[ok])] else "two_way"


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
def read_tracks(path: str, offset_m: list[float]) -> dict[str, np.ndarray]:
    """clip -> (time s, lat, lon), with the constant offset (east, north) applied."""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    out = {}
    for c, v in raw.items():
        a = np.array(v, float).reshape(-1, 3)
        a = a[np.abs(a[:, 1:]).max(1) > 1]        # a receiver without a fix reports 0, 0
        if len(a):
            a[:, 1] += offset_m[1] / M_LAT
            a[:, 2] += offset_m[0] / m_lon(a[0, 1])
        out[c] = a
    return out


def tile_path(folder: str, t: tuple[int, int]) -> str:
    return os.path.join(folder, f"{t[0]}_{t[1]}.json")


def needed_tiles(tracks: dict[str, np.ndarray]) -> list[tuple[int, int]]:
    return sorted({tile_of(*p) for v in tracks.values() for p in v[:, 1:]})


def load_map(folder: str, tiles: list[tuple[int, int]], c: dict) -> RoadMap:
    have = {t for t in tiles if os.path.exists(tile_path(folder, t))}
    ways = {}
    for t in sorted(have):
        with open(tile_path(folder, t), encoding="utf-8") as fh:
            ways.update({w["id"]: w for w in json.load(fh)})
    return RoadMap(list(ways.values()), c, have)


def write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(path + ".part", path)


def read_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def one_track(job: tuple) -> tuple[str, list]:
    clip, src = job
    try:
        t, xyz, _ = drop_glitches(*clip_gps(src, stride=3))
    except (zipfile.BadZipFile, ValueError) as e:
        print(f"{clip}: {e}", flush=True)
        return clip, []
    if not len(t):
        return clip, []
    return clip, np.round(np.c_[t, latlon(xyz)], 7).tolist()


def remote_members(clips: list[str]):
    """(clip, annotation zip in memory) read from the published archive by range requests."""
    from extract_meteor_split import SplitArchiveReader, chunk_sources
    with zipfile.ZipFile(SplitArchiveReader(chunk_sources("remote"))) as zf:
        by = {os.path.basename(n)[:-4]: n for n in zf.namelist()
              if n.endswith(".zip") and os.path.basename(os.path.dirname(n)) == os.path.basename(XML)}
        for c in clips:
            if c in by:
                yield c, io.BytesIO(zf.read(by[c]))
            else:
                print(f"{c}: no annotation file in the archive", flush=True)


def remote_tracks(clips: list[str]) -> list[tuple[str, list]]:
    return [one_track(x) for x in remote_members(clips)]


def cmd_gps(a) -> None:
    have = {}
    if os.path.exists(a.tracks):
        with open(a.tracks, encoding="utf-8") as fh:
            have = {k: v for k, v in json.load(fh).items() if v}
    clips = [r["clip"] for r in read_rows(a.tags) if r["dataset"] == "meteor"]
    clips += [r["clip"] for r in read_rows(a.inventory) if r["dataset"] == "meteor" and r["holdout"] == "True" and not r["error"]]
    todo = [c for c in clips if c not in have]
    local = [c for c in todo if os.path.exists(os.path.join(a.xml, c + ".zip"))]
    remote = [c for c in todo if c not in set(local)]
    with Pool(a.workers) as pool:
        have.update(pool.imap_unordered(one_track, [(c, os.path.join(a.xml, c + ".zip")) for c in local]))
        write_json(a.tracks, have)
        if remote:
            for part in pool.imap_unordered(remote_tracks, [remote[i:i + 15] for i in range(0, len(remote), 15)]):
                have.update(part)
                write_json(a.tracks, have)
    print(f"{len(clips)} clips: {sum(len(have.get(c, [])) >= 5 for c in clips)} with a GPS track -> {a.tracks}")


def road_tiles(line: list, wanted: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """The wanted tiles that the bounding box of a road touches."""
    (s, w), (n, e) = np.min(line, 0) - TILE_BORDER_DEG, np.max(line, 0) + TILE_BORDER_DEG
    (y0, x0), (y1, x1) = tile_of(s, w), tile_of(n, e)
    return [(y, x) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1) if (y, x) in wanted]


def cmd_tiles(a, c: dict) -> None:
    import osmium
    tiles = needed_tiles(read_tracks(a.tracks, c["offset_east_north_m"]))
    roads: dict[tuple[int, int], list] = {t: [] for t in tiles}
    # a road starting more than one 0.2 degree cell (over 20 km) from every tile cannot matter: skipped before it is unpacked
    cell = lambda lat, lon: (math.floor(lat / 0.2), math.floor(lon / 0.2))  # noqa: E731
    area = {(y + i, x + j) for y, x in {cell((t[0] + 0.5) * TILE_DEG, (t[1] + 0.5) * TILE_DEG) for t in tiles} for i in (-1, 0, 1) for j in (-1, 0, 1)}
    kinds = set(ROADS.split("|")) | {k + "_link" for k in ROADS.split("|")[:5]}
    store = os.path.join(a.osm, "nodes.tmp")
    os.makedirs(a.osm, exist_ok=True)
    try:
        for w in osmium.FileProcessor(a.extract, osmium.osm.NODE | osmium.osm.WAY).with_locations(f"sparse_file_array,{store}") \
                .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY)).with_filter(osmium.filter.KeyFilter("highway")):
            first = w.nodes[0].location
            if not first.valid() or cell(first.lat, first.lon) not in area or w.tags["highway"] not in kinds:
                continue
            line = [[n.lat, n.lon] for n in w.nodes if n.location.valid()]
            if len(line) < 2:
                continue
            for t in road_tiles(line, roads.keys()):
                roads[t].append({"id": w.id, "highway": w.tags["highway"], "oneway": w.tags.get("oneway", "no"), "line": line})
    finally:
        if os.path.exists(store):
            os.remove(store)
    for t, v in roads.items():
        write_json(tile_path(a.osm, t), v)
    print(f"{len(tiles)} tiles, {len({r['id'] for v in roads.values() for r in v})} roads -> {a.osm}")


def tagged(a, c: dict, offset: list[float]) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    tags = {r["clip"]: r["layout"] for r in read_rows(a.tags) if r["dataset"] == "meteor"}
    tracks = read_tracks(a.tracks, offset)
    return tags, {k: tracks[k] for k in tags if len(tracks.get(k, [])) >= 5}


def fit_offset(m: RoadMap, tracks: dict[str, np.ndarray], n: int = 150, radius: float = 400.0, cap: float = 40.0) -> dict:
    """Shift (east, north) with the smallest mean distance, capped at ``cap`` m, to a road along the direction of travel."""
    pts = []
    for v in tracks.values():
        for i in range(3, len(v) - 3, 12):
            step = ((v[i + 2, 1:] - v[i - 2, 1:]) * np.array([M_LAT, m_lon(v[i, 1])]))[::-1]
            if np.hypot(*step) > 20 and tile_of(*v[i, 1:]) in m.tiles:
                _, a, d = m.near(v[i, 1:], radius)
                size = np.maximum((d ** 2).sum(1), 1e-6)
                ok = np.abs(d @ step) / np.sqrt(size) / np.hypot(*step) > 0.9
                if ok.any():
                    pts.append((a[ok], d[ok], size[ok]))
    pts = pts[::max(len(pts) // n, 1)]

    def dist(s) -> np.ndarray:
        out = []
        for a, d, size in pts:
            q = a - np.array(s, float)
            out.append(np.hypot(*(q + np.clip(-(q * d).sum(1) / size, 0, 1)[:, None] * d).T).min())
        return np.array(out)

    best = (0, 0)
    for span, step in ((200, 20), (18, 6), (4, 2)):
        x0, y0 = best
        best = min(((x, y) for x in range(x0 - span, x0 + span + 1, step) for y in range(y0 - span, y0 + span + 1, step)),
                   key=lambda s: np.minimum(dist(s), cap).mean())
    q = lambda s: [round(float(x), 1) for x in np.percentile(dist(s), [50, 95])]  # noqa: E731
    return {"points": len(pts), "offset_east_north_m": list(best), "distance_m_p50_p95": q(best), "without_offset": q((0, 0))}


def cmd_offset(a, c: dict) -> None:
    _, tracks = tagged(a, c, [0, 0])
    print(json.dumps(fit_offset(load_map(a.osm, needed_tiles(tracks), c), tracks)))


def cmd_check(a, c: dict) -> None:
    from p4_labels import update_results
    tags, tracks = tagged(a, c, c["offset_east_north_m"])
    m = load_map(a.osm, needed_tiles(read_tracks(a.tracks, c["offset_east_north_m"])), c)
    n = Counter()
    for k, v in tracks.items():
        got = Counter(m.layout(v, t) for t in np.linspace(v[0, 0] + 3, v[-1, 0] - 3, 5)).most_common(1)[0][0]
        n[tags[k], got] += 1
        if (tags[k] == "two_way") != (got == "two_way") and got != "unknown" and tags[k] != "mixed":
            print(f"  differs: {k} tagged {tags[k]}, map {got}")
    known = {k: v for k, v in n.items() if k[0] != "mixed" and k[1] != "unknown"}
    same = sum(v for (tag, got), v in known.items() if (tag == "two_way") == (got == "two_way"))
    res = {"clips": sum(n.values()), "tag_vs_map": {f"{x} / {y}": v for (x, y), v in sorted(n.items())},
           "answered": sum(known.values()), "agree": same}
    update_results(a.results, {"map_against_tags": res})
    print(json.dumps(res, indent=1))


def main() -> None:
    at = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["gps", "tiles", "offset", "check"])
    ap.add_argument("--inventory", default=at("results", "p2_inventory.csv"))
    ap.add_argument("--tags", default=at("results", "clip_layout.csv"))
    ap.add_argument("--xml", default=XML)
    ap.add_argument("--tracks", default=at("runs", "p9_map", "tracks.json"))
    ap.add_argument("--osm", default=at("data", "raw", "osm", "tiles"))
    ap.add_argument("--results", default=at("results", "p9.json"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--extract", default=at("data", "raw", "osm", os.path.basename(EXTRACT_URL)), help=f"from {EXTRACT_URL}")
    a = ap.parse_args()
    if a.cmd == "gps":
        cmd_gps(a)
    else:
        {"tiles": cmd_tiles, "offset": cmd_offset, "check": cmd_check}[a.cmd](a, settings())


if __name__ == "__main__":
    main()
