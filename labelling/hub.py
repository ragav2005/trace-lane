"""share the label set and the private archive on the hugging face hub, and restore them."""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import tarfile

FRAMES = {"image": ("runs/labels_p4/images", ".jpg"), "ego_raw": ("runs/labels_p4/labels", ".png"), "ego": ("runs/labels_p6/ego", ".png"),
          "road": ("runs/labels_p6/road", ".png"), "road_filled": ("runs/labels_p8c/road", ".png")}
MANIFEST = "runs/labels_p4/manifest.csv"
TEXT = ("name", "dataset", "clip", "recording", "light", "layout")
INTS = ("frame", "ego_px", "raw_px")
ARCHIVES = {"geometry": ["runs/p3_geometry_meteor", "runs/p1_geometry_*"], "first_training_sets": ["data/labels"],
            "setup": ["requirements-*.lock", "external/weights", "weights"], "runs": ["runs/*"]}
SKIP = ("runs/p2_inventory/tmp", "runs/pytest_tmp")
SHARD = 3600


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def file_hash(fh) -> str:
    h = hashlib.sha256()
    while block := fh.read(1 << 20):
        h.update(block)
    return h.hexdigest()


def digest(hashes: dict[str, str]) -> dict:
    lines = "\n".join(f"{h} {n}" for n, h in sorted(hashes.items()))
    return {"files": len(hashes), "sha256": hashlib.sha256(lines.encode()).hexdigest()}


def schema(columns: list[str]):
    import pyarrow as pa
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    kind = {**dict.fromkeys(TEXT, "string"), **dict.fromkeys(INTS, "int64"), "ego_usable": "bool"}
    types = {"string": pa.string(), "int64": pa.int64(), "bool": pa.bool_(), "float64": pa.float64()}
    features = {c: {"_type": "Image"} if c in FRAMES else {"dtype": kind.get(c, "float64"), "_type": "Value"} for c in columns}
    fields = [(c, image if c in FRAMES else types[kind.get(c, "float64")]) for c in columns]
    return pa.schema(fields, metadata={"huggingface": json.dumps({"info": {"features": features}})})


def table_rows(root: str, conditions: str, layout: str, exclude: str) -> list[dict]:
    at = lambda p: os.path.join(root, p)
    light = {(r["dataset"], r["clip"]): r["condition"] for r in read_csv(at(conditions))}
    roads = {(r["dataset"], r["clip"]): r["layout"] for r in read_csv(at(layout))}
    bad = {r["name"] for r in read_csv(at(exclude))}
    rows = []
    for r in read_csv(at(MANIFEST)):
        r.pop("condition")  # brightness guess, replaced by the tag given by eye
        key = (r["dataset"], r["clip"])
        row = {k: v if k in TEXT else int(v) if k in INTS else float(v) if v else None for k, v in r.items()}
        rows.append({**row, "light": light.get(key), "layout": roads.get(key), "ego_usable": r["name"] not in bad})
    return rows


def write_frames(root: str, out: str, rows: list[dict]) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    for folder, ext in FRAMES.values():
        have, want = set(os.listdir(os.path.join(root, folder))), {r["name"] + ext for r in rows}
        if have != want:
            raise SystemExit(f"{folder}: {len(want - have)} files missing, {len(have - want)} not in the manifest")
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    sch, shards = schema(list(rows[0]) + list(FRAMES)), -(-len(rows) // SHARD)
    source = {c: {} for c in FRAMES}
    for s in range(shards):
        path = os.path.join(out, "data", f"train-{s:05d}-of-{shards:05d}.parquet")
        part = rows[s * SHARD:(s + 1) * SHARD]
        with pq.ParquetWriter(path + ".tmp", sch, compression="none", use_dictionary=False) as w:
            for i in range(0, len(part), 100):
                batch = [dict(r) for r in part[i:i + 100]]
                for r in batch:
                    for c, (folder, ext) in FRAMES.items():
                        with open(os.path.join(root, folder, r["name"] + ext), "rb") as fh:
                            data = fh.read()
                        if not data:
                            raise SystemExit(f"empty file: {folder}/{r['name']}{ext}")
                        source[c][r["name"] + ext] = hashlib.sha256(data).hexdigest()
                        r[c] = {"bytes": data, "path": r["name"] + ext}
                w.write_table(pa.Table.from_pylist(batch, schema=sch))
        os.replace(path + ".tmp", path)
        print(f"frames: shard {s + 1}/{shards}", flush=True)
    packed = {c: {} for c in FRAMES}
    for _, r in stored_frames(out):
        for c in FRAMES:
            packed[c][r[c]["path"]] = hashlib.sha256(r[c]["bytes"]).hexdigest()
    if packed != source:
        raise SystemExit("the packed frames differ from the files on disk")
    return {FRAMES[c][0]: digest(source[c]) for c in FRAMES}


def stored_frames(folder: str):
    import pyarrow.parquet as pq
    for path in sorted(glob.glob(os.path.join(folder, "data", "train-*.parquet"))):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=100, columns=["name", *FRAMES]):
            for r in batch.to_pylist():
                yield path, r


def archive_files(root: str, patterns: list[str], taken: set[str]) -> list[str]:
    skip = tuple(f + "/" for f, _ in FRAMES.values()) + tuple(s + "/" for s in SKIP)
    found = []
    for pattern in patterns:
        for top in glob.glob(os.path.join(root, pattern)):
            walk = [top] if os.path.isfile(top) else [os.path.join(d, f) for d, _, fs in os.walk(top) for f in fs]
            found += [os.path.relpath(p, root) for p in walk]
    return sorted(f for f in set(found) - taken if not f.startswith(skip))


def write_archive(root: str, path: str, files: list[str]) -> dict:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    source = {}
    with tarfile.open(path + ".tmp", "w") as tar:
        for f in files:
            with open(os.path.join(root, f), "rb") as fh:
                source[f] = file_hash(fh)
            tar.add(os.path.join(root, f), arcname=f, filter=anonymous)
    with tarfile.open(path + ".tmp") as tar:
        packed = {m.name: file_hash(tar.extractfile(m)) for m in tar if m.isfile()}
    if packed != source:
        raise SystemExit(f"{path}: the archive differs from the files on disk")
    os.replace(path + ".tmp", path)
    print(f"{os.path.basename(path)}: {len(files)} files, {os.path.getsize(path) / 1e9:.2f} GB", flush=True)
    return digest(source)


def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def cmd_pack(a) -> None:
    labels, archive = os.path.join(a.out, "labels"), os.path.join(a.out, "archive")
    checks = {"frames": write_frames(a.root, labels, table_rows(a.root, a.conditions, a.layout, a.exclude)), "archives": {}}
    taken: set[str] = set()
    for name, patterns in ARCHIVES.items():
        files = archive_files(a.root, patterns, taken)
        taken |= set(files)
        if files:
            checks["archives"][name] = write_archive(a.root, os.path.join(archive, name + ".tar"), files)
    os.makedirs(archive, exist_ok=True)
    with open(os.path.join(archive, "checksums.json"), "w", encoding="utf-8") as fh:
        json.dump(checks, fh, indent=1)
    print("packed and read back: every file matches")


def on_hub(api, repo: str) -> dict[str, tuple]:
    files = api.repo_info(repo, repo_type="dataset", files_metadata=True).siblings
    return {f.rfilename: (f.size, f.lfs.sha256 if f.lfs else None) for f in files}


def same(path: str, there: tuple | None) -> bool:
    if there is None or there[0] != os.path.getsize(path):
        return False
    with open(path, "rb") as fh:
        return there[1] is None or there[1] == file_hash(fh)


def cmd_push(a) -> None:
    from huggingface_hub import HfApi
    names = sorted(os.path.relpath(p, a.folder) for p in glob.glob(os.path.join(a.folder, "**", "*"), recursive=True)
                   if os.path.isfile(p) and not p.endswith(".tmp"))
    if not names:
        raise SystemExit(f"no files in {a.folder}")
    api = HfApi()
    before = on_hub(api, a.repo)
    for i, name in enumerate(names, 1):
        path = os.path.join(a.folder, name)
        if same(path, before.get(name)):
            print(f"{i}/{len(names)} {name}: already there", flush=True)
            continue
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=a.repo, repo_type="dataset", commit_message=f"add {name}")
        print(f"{i}/{len(names)} {name}: uploaded", flush=True)
    after = on_hub(api, a.repo)
    wrong = [n for n in names if not same(os.path.join(a.folder, n), after.get(n))]
    if wrong:
        raise SystemExit(f"missing or different on the hub, run push again: {wrong}")
    print(f"upload complete: all {len(names)} files on {a.repo} match")


def cmd_restore(a) -> None:
    with open(os.path.join(a.archive, "checksums.json"), encoding="utf-8") as fh:
        checks = json.load(fh)
    hashes = {c: {} for c in FRAMES}
    for folder, _ in FRAMES.values():
        os.makedirs(os.path.join(a.root, folder), exist_ok=True)
    for _, r in stored_frames(a.labels):
        for c, (folder, _) in FRAMES.items():
            name = os.path.basename(r[c]["path"])
            with open(os.path.join(a.root, folder, name), "wb") as fh:
                fh.write(r[c]["bytes"])
            hashes[c][name] = hashlib.sha256(r[c]["bytes"]).hexdigest()
    for c, (folder, _) in FRAMES.items():
        if digest(hashes[c]) != checks["frames"][folder]:
            raise SystemExit(f"{folder}: the download is incomplete")
        print(f"{folder}: {len(hashes[c])} files")
    for path in sorted(glob.glob(os.path.join(a.archive, "*.tar"))):
        with tarfile.open(path) as tar:
            tar.extractall(a.root, filter="data")
        print(f"{os.path.basename(path)}: extracted")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack", help="write the label set to out/labels and the archives to out/archive")
    p.add_argument("--root", default=".")
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", default="results/p5_clip_conditions.csv")
    p.add_argument("--layout", default="results/p9_clip_layout.csv")
    p.add_argument("--exclude", default="results/p6_ego_exclude.csv")
    u = sub.add_parser("push", help="upload one of the two folders and compare it with the hub")
    u.add_argument("--folder", required=True)
    u.add_argument("--repo", required=True)
    r = sub.add_parser("restore", help="put downloaded copies back into runs/ and data/")
    r.add_argument("--labels", required=True, help="copy of the label set")
    r.add_argument("--archive", required=True, help="copy of the private archive")
    r.add_argument("--root", default=".")
    a = ap.parse_args()
    {"pack": cmd_pack, "push": cmd_push, "restore": cmd_restore}[a.cmd](a)


if __name__ == "__main__":
    main()
