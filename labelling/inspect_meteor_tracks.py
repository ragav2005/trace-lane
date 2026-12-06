import glob
import os
import zipfile
import xml.etree.ElementTree as ET


def inspect_video_xml(zip_path: str) -> dict:
    with zipfile.ZipFile(zip_path, "r") as zf:
        xml_name = next(n for n in zf.namelist() if n.endswith(".xml"))
        root = ET.fromstring(zf.read(xml_name))

    tracks = root.findall("track")
    labels = {}
    wrong_lane_count = 0
    for tr in tracks:
        lbl = tr.attrib.get("label", "unknown")
        labels[lbl] = labels.get(lbl, 0) + 1
        for box in tr.findall("box"):
            for attr in box.findall("attribute"):
                if attr.attrib.get("name") == "RuleBreak" and (attr.text or "").strip() == "WrongLane":
                    wrong_lane_count += 1
                    break
    return {"tracks": len(tracks), "labels": labels, "wrong_lane_boxes": wrong_lane_count}


def check_frame_xml_gps(zip_path: str) -> tuple[int, int]:
    valid_gps = 0
    total = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        xmls = sorted([n for n in zf.namelist() if n.endswith(".xml")])
        for name in xmls[::30]:  # sample 1 frame per second
            total += 1
            root = ET.fromstring(zf.read(name))
            lat_el = root.find(".//GPSData/latitude")
            lon_el = root.find(".//GPSData/longitude")
            if lat_el is not None and lon_el is not None:
                try:
                    lat = float(lat_el.text or 0.0)
                    lon = float(lon_el.text or 0.0)
                    if abs(lat) > 1.0 and abs(lon) > 1.0:
                        valid_gps += 1
                except ValueError:
                    pass
    return valid_gps, total


def main() -> None:
    vxmls = sorted(glob.glob("data/raw/meteor/extracted/METEOR_Dataset/Video XML Annotations/*.zip"))
    print(f"Found {len(vxmls)} Video XML archives.")

    # Inspect the currently extracted P1 sample first
    sample_vxml = "data/raw/meteor/extracted/METEOR_Dataset/Video XML Annotations/REC_1970_01_01_07_40_16_F.zip"
    sample_fxml = "data/raw/meteor/extracted/METEOR_Dataset/Frame XML Annotations/REC_1970_01_01_07_40_16_F.zip"
    if os.path.exists(sample_vxml):
        info = inspect_video_xml(sample_vxml)
        vgps, tot = check_frame_xml_gps(sample_fxml)
        print(f"\nCurrent sample REC_1970_01_01_07_40_16_F:")
        print(f"  Tracks: {info['tracks']} | Classes: {info['labels']} | WrongLane boxes: {info['wrong_lane_boxes']}")
        print(f"  Valid GPS seconds: {vgps}/{tot}")

    # Find a daytime clip (REC_2020_*) with valid GPS and rich traffic tracks for P1 Test 1 & 2
    print("\nScanning first 30 non-1970 clips for valid GPS + rich traffic tracks:")
    candidates = [p for p in vxmls if "REC_1970" not in os.path.basename(p)][:30]
    for vp in candidates:
        stem = os.path.splitext(os.path.basename(vp))[0]
        fp = f"data/raw/meteor/extracted/METEOR_Dataset/Frame XML Annotations/{stem}.zip"
        if not os.path.exists(fp):
            continue
        vgps, tot = check_frame_xml_gps(fp)
        if vgps >= max(1, tot // 2):
            info = inspect_video_xml(vp)
            if info["tracks"] >= 10:
                print(
                    f"  [GOOD P1 CANDIDATE] {stem}: valid_gps={vgps}/{tot}s, "
                    f"tracks={info['tracks']}, classes={info['labels']}"
                )


if __name__ == "__main__":
    main()
