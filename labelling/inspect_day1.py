import glob
import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np

print("=== 1. Bengaluru Metadata & Calibration Files ===")
for path in sorted(glob.glob("data/raw/bengaluru/**/*", recursive=True)):
    if os.path.isfile(path) and not path.endswith(".mp4"):
        print(" ", path, f"({os.path.getsize(path)} bytes)")
        if path.endswith((".md", ".txt", ".json", ".yaml", ".yml", ".csv")):
            with open(path, "r", errors="ignore") as f:
                print("   Preview:", f.read(400).replace("\n", " | "))

print("\n=== 2. Official METEOR Repo Schema Hint (external/meteor_utils) ===")
for script in ["external/meteor_utils/xml2coco.py", "external/meteor_utils/videos2frames.py"]:
    if os.path.exists(script):
        print("Found:", script)
        with open(script, "r", errors="ignore") as f:
            lines = [line.rstrip() for line in f.readlines()[:45]]
            print("\n".join("  " + l for l in lines))

print("\n=== 3. METEOR XML & GPS Check ===")
xml_files = sorted(glob.glob("data/raw/meteor/**/*.xml", recursive=True))
if not xml_files:
    print("  [Waiting] No .xml files found under data/raw/meteor/ yet.")
for xf in xml_files[:2]:
    print("File:", xf)
    root = ET.parse(xf).getroot()
    print("  Root:", root.tag, root.attrib)
    for i, elem in enumerate(root.iter()):
        if i < 25:
            txt = (elem.text or "").strip()[:60]
            print(f"    <{elem.tag}> attrib={elem.attrib} text={txt!r}")

print("\n=== 4. Video Resolution, FPS & Timestamp Continuity Check ===")
for vf in sorted(glob.glob("data/raw/**/*.mp4", recursive=True))[:6]:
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
