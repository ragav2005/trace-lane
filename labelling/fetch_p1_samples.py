import argparse
import os
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import HfHubHTTPError

BENGALURU_REPO = "AdityaNG/BengaluruDrivingDatasetRaw"
METEOR_REPO = "XijunWang/METEOR"


def list_files_with_sizes(api: HfApi, repo_id: str) -> list[tuple[str, int]]:
    try:
        entries = list(api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True))
        return sorted(
            [(e.rfilename, getattr(e, "size", 0) or 0) for e in entries if hasattr(e, "size")],
            key=lambda x: x[0],
        )
    except Exception:
        files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
        return [(f, 0) for f in files]


def format_mb(size_bytes: int) -> str:
    return f"{size_bytes / (1024 ** 2):.1f} MB" if size_bytes > 0 else "unknown size"


def inspect_repo(api: HfApi, repo_id: str, local_dir: str, download_meta: bool) -> list[tuple[str, int]]:
    print(f"\n=== {repo_id} ===")
    try:
        items = list_files_with_sizes(api, repo_id)
    except HfHubHTTPError as exc:
        print(f"  Could not access {repo_id}: {exc}")
        print("  If this dataset is gated, accept its terms on Hugging Face and run `huggingface-cli login`.")
        return []

    print(f"  Total files: {len(items)}")
    for fname, sz in items[:30]:
        print(f"    {fname} ({format_mb(sz)})")
    if len(items) > 30:
        print(f"    ... ({len(items) - 30} more files)")

    if download_meta:
        os.makedirs(local_dir, exist_ok=True)
        for fname, sz in items:
            lower = fname.lower()
            is_small_meta = lower.endswith((".md", ".txt", ".json", ".yaml", ".yml", ".csv")) and (
                sz == 0 or sz < 25 * 1024 * 1024
            )
            if is_small_meta:
                path = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset", local_dir=local_dir)
                print(f"  Downloaded metadata: {path}")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and fetch minimal P1 sample clips from Hugging Face.")
    parser.add_argument("--download-samples", action="store_true", help="Download 1 Bengaluru clip and 1 METEOR clip.")
    parser.add_argument("--meteor-file", type=str, default=None, help="Explicit file path inside XijunWang/METEOR to fetch.")
    args = parser.parse_args()

    api = HfApi()
    b_items = inspect_repo(api, BENGALURU_REPO, "data/raw/bengaluru", download_meta=True)
    m_items = inspect_repo(api, METEOR_REPO, "data/raw/meteor", download_meta=True)

    if not args.download_samples:
        print("\nRun again with `--download-samples` (or `--meteor-file <path>`) to download sample clips.")
        return

    # 1. Fetch first non-calibration Bengaluru driving sequence
    b_videos = [f for f, _ in b_items if f.lower().endswith(".mp4") and "calib" not in f.lower()]
    if b_videos:
        print(f"\nDownloading Bengaluru sample: {b_videos[0]}")
        hf_hub_download(repo_id=BENGALURU_REPO, filename=b_videos[0], repo_type="dataset", local_dir="data/raw/bengaluru")

    # 2. Fetch METEOR sample (explicit file if provided, else auto-detect loose mp4 + xml)
    if args.meteor_file:
        print(f"\nDownloading requested METEOR file: {args.meteor_file}")
        hf_hub_download(repo_id=METEOR_REPO, filename=args.meteor_file, repo_type="dataset", local_dir="data/raw/meteor")
        return

    m_videos = [f for f, _ in m_items if f.lower().endswith(".mp4")]
    m_xmls = {os.path.splitext(os.path.basename(f))[0]: f for f, _ in m_items if f.lower().endswith(".xml")}

    if m_videos:
        chosen_vid = m_videos[0]
        stem = os.path.splitext(os.path.basename(chosen_vid))[0]
        print(f"\nDownloading METEOR sample video: {chosen_vid}")
        hf_hub_download(repo_id=METEOR_REPO, filename=chosen_vid, repo_type="dataset", local_dir="data/raw/meteor")
        if stem in m_xmls:
            print(f"Downloading matching METEOR XML: {m_xmls[stem]}")
            hf_hub_download(repo_id=METEOR_REPO, filename=m_xmls[stem], repo_type="dataset", local_dir="data/raw/meteor")
        elif m_xmls:
            first_xml = next(iter(m_xmls.values()))
            print(f"No exact stem match; downloading first XML: {first_xml}")
            hf_hub_download(repo_id=METEOR_REPO, filename=first_xml, repo_type="dataset", local_dir="data/raw/meteor")
    else:
        archives = [(f, sz) for f, sz in m_items if f.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz", ".7z"))]
        print("\nNo loose .mp4 files found in XijunWang/METEOR. Available archives:")
        for fname, sz in archives:
            print(f"  {fname} ({format_mb(sz)})")
        print("Re-run with: python labelling/fetch_p1_samples.py --download-samples --meteor-file <smallest_archive>")


if __name__ == "__main__":
    main()
