import glob
import os
import zipfile
import xml.etree.ElementTree as ET
import cv2
import numpy as np

print("=== 1. METEOR Extracted Directory Overview ===")
meteor_root = "data/raw/meteor/extracted/METEOR_Dataset"
if os.path.exists(meteor_root):
    for entry in sorted(os.listdir(meteor_root)):
        full = os.path.join(meteor_root, entry)
        if os.path.isdir(full):
            count = sum(len(files) for _, _, files in os.walk(full))
            print(f"  [DIR]  {entry}/ ({count} files)")
        else:
            print(f"  [FILE] {entry} ({os.path.getsize(full)} bytes)")

print("\n=== 2. METEOR Sample Annotation & Metadata Check ===")
mp4_files = sorted(
    [p for p in glob.glob("data/raw/meteor/**/*", recursive=True) if p.lower().endswith(".mp4")]
)
if mp4_files:
    sample_mp4 = mp4_files[0]
    stem = os.path.splitext(os.path.basename(sample_mp4))[0]
    print("Sample METEOR video:", sample_mp4)

    # Check for matching zip or metadata files anywhere in extracted/
    matching_files = sorted(
        [p for p in glob.glob("data/raw/meteor/extracted/**/*", recursive=True) if stem in os.path.basename(p)]
    )
    for mf in matching_files:
        print("  Matched file:", mf, f"({os.path.getsize(mf)} bytes)")
        if mf.lower().endswith(".zip"):
            unzip_dir = os.path.join("data/raw/meteor/extracted/sample_xml", stem)
            os.makedirs(unzip_dir, exist_ok=True)
            with zipfile.ZipFile(mf, "r") as zf:
                zf.extractall(unzip_dir)
                names = sorted(zf.namelist())
                print(f"    Unzipped {len(names)} files into {unzip_dir}; first 5: {names[:5]}")
                xml_inside = [n for n in names if n.lower().endswith(".xml")]
                if xml_inside:
                    first_xml = os.path.join(unzip_dir, xml_inside[0])
                    print("    Inspecting first XML:", first_xml)
                    root = ET.parse(first_xml).getroot()
                    print("      Root:", root.tag, root.attrib)
                    for i, elem in enumerate(root.iter()):
                        if i < 30:
                            txt = (elem.text or "").strip()[:80]
                            print(f"        <{elem.tag}> attrib={elem.attrib} text={txt!r}")
        elif mf.lower().endswith((".txt", ".csv", ".json", ".xml")):
            with open(mf, "r", errors="ignore") as f:
                print("    Preview:", f.read(500).replace("\n", " | "))

    # Also preview any non-zip metadata files (like finaldeliveryfxml.txt or GPS/intrinsics)
    for extra in sorted(glob.glob("data/raw/meteor/extracted/**/*", recursive=True)):
        if os.path.isfile(extra) and not extra.lower().endswith((".zip", ".mp4", ".xml")):
            print("  Extra metadata file:", extra, f"({os.path.getsize(extra)} bytes)")
            with open(extra, "r", errors="ignore") as f:
                print("    Preview:", f.read(400).replace("\n", " | "))

print("\n=== 3. All Videos Resolution, FPS & Timestamp Continuity Check ===")
all_videos = sorted(
    [p for p in glob.glob("data/raw/**/*", recursive=True) if p.lower().endswith(".mp4")]
)
for vf in all_videos[:6]:
    cap = cv2.VideoCapture(vf)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ts = []
    for _ in range(min(60, frames)):
        ok, _ = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    diffs = np.diff(ts) if len(ts) > 1 else np.array([0.0])
    print(
        f"{vf}: {w}x{h} @ {fps:.2f} fps, {frames} frames ({frames/max(fps,1):.1f}s) | "
        f"dt_ms min={diffs.min():.1f} max={diffs.max():.1f} std={diffs.std():.2f}"
    )
