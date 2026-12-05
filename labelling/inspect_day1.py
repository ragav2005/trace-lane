import glob
import xml.etree.ElementTree as ET
import cv2

print("=== METEOR XML Check ===")
xml_files = sorted(glob.glob("data/raw/meteor/**/*.xml", recursive=True))
for xf in xml_files[:2]:
    print("File:", xf)
    root = ET.parse(xf).getroot()
    print("Root tag:", root.tag, "| Top-level children:", [c.tag for c in list(root)[:10]])
    for elem in root.iter():
        if any(k in elem.tag.lower() for k in ["intrinsic", "focal", "distort", "camera", "gps", "track", "id"]):
            print(f"  <{elem.tag}>: {(elem.text or '').strip()[:120]}")

print("\n=== Video Frame Rate & Resolution Check ===")
for vf in sorted(glob.glob("data/raw/**/*.mp4", recursive=True))[:4]:
    cap = cv2.VideoCapture(vf)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"{vf}: {w}x{h} @ {fps:.2f} fps, {frames} frames ({frames/max(fps,1):.1f}s)")
