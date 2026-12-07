import glob
import os
import zipfile
import xml.etree.ElementTree as ET
import cv2


def find_wrong_lane_clips(limit_scan: int = 200) -> None:
    print("=== 1. Scanning METEOR Video XMLs for RuleBreak=WrongLane Test Clips ===")
    vxmls = sorted(glob.glob("data/raw/meteor/extracted/METEOR_Dataset/Video XML Annotations/*.zip"))
    hits = []
    for vp in vxmls[:limit_scan]:
        with zipfile.ZipFile(vp, "r") as zf:
            xml_name = next(n for n in zf.namelist() if n.endswith(".xml"))
            raw = zf.read(xml_name).decode("utf-8", errors="ignore")
            if "WrongLane" in raw:
                root = ET.fromstring(raw)
                wl_tracks = 0
                for tr in root.findall("track"):
                    for box in tr.findall("box"):
                        for attr in box.findall("attribute"):
                            if attr.attrib.get("name") == "RuleBreak" and (attr.text or "").strip() == "WrongLane":
                                wl_tracks += 1
                                break
                        else:
                            continue
                        break
                hits.append((os.path.splitext(os.path.basename(vp))[0], wl_tracks))
    print(f"  Scanned {min(limit_scan, len(vxmls))} clips -> {len(hits)} clips contain WrongLane tracks.")
    for stem, cnt in hits[:10]:
        print(f"    {stem}: {cnt} WrongLane tracks")


def save_bengaluru_frame0(video_path: str, out_path: str = "runs/p1_audit/bengaluru_frame0.jpg") -> None:
    print("\n=== 2. Saving Bengaluru Frame 0 for Visual FOV / Bonnet Check ===")
    if not os.path.exists(video_path):
        print(f"  Missing: {video_path}")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(out_path, frame)
        print(f"  Saved {out_path} ({frame.shape[1]}x{frame.shape[0]})")


def main() -> None:
    find_wrong_lane_clips(limit_scan=200)
    save_bengaluru_frame0("data/raw/bengaluru/dataset/android/1652937970859/1652937970859.mp4")


if __name__ == "__main__":
    main()
