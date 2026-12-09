import argparse
import glob
import io
import os
import zipfile


class SplitArchiveReader(io.RawIOBase):
    """Seekable read-only stream over split archive parts (chunk_aa, chunk_ab, ...)."""

    def __init__(self, chunk_paths: list[str]) -> None:
        if not chunk_paths:
            raise FileNotFoundError("No chunk_* files found.")
        self.paths = chunk_paths
        self.files = [open(p, "rb") for p in chunk_paths]
        self.sizes = [os.path.getsize(p) for p in chunk_paths]
        self.offsets = [0]
        for sz in self.sizes:
            self.offsets.append(self.offsets[-1] + sz)
        self.total_size = self.offsets[-1]
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self.pos + offset
        elif whence == io.SEEK_END:
            target = self.total_size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self.pos = max(0, min(self.total_size, target))
        return self.pos

    def readinto(self, b: bytearray | memoryview) -> int:
        if self.pos >= self.total_size or len(b) == 0:
            return 0
        max_to_read = min(len(b), self.total_size - self.pos)
        total_read = 0
        view = memoryview(b)

        while total_read < max_to_read:
            idx = self._find_chunk(self.pos)
            local_off = self.pos - self.offsets[idx]
            avail = self.sizes[idx] - local_off
            to_read = min(max_to_read - total_read, avail)
            self.files[idx].seek(local_off)
            chunk_bytes = self.files[idx].read(to_read)
            if not chunk_bytes:
                break
            n = len(chunk_bytes)
            view[total_read : total_read + n] = chunk_bytes
            self.pos += n
            total_read += n

        return total_read

    def _find_chunk(self, pos: int) -> int:
        lo, hi = 0, len(self.sizes) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.offsets[mid] <= pos < self.offsets[mid + 1]:
                return mid
            if pos < self.offsets[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        return len(self.sizes) - 1

    def close(self) -> None:
        for f in self.files:
            f.close()
        super().close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and extract METEOR files directly from split chunks.")
    parser.add_argument("--chunk-glob", default="data/raw/meteor/chunk_*", help="Glob pattern for split chunks.")
    parser.add_argument("--out-dir", default="data/raw/meteor/extracted", help="Destination directory.")
    parser.add_argument("--extract-p1", action="store_true", help="Extract all XMLs/metadata + 1 sample mp4 clip.")
    parser.add_argument("--clips", nargs="+", default=None, help="Extract only these mp4 clips (by name stem, e.g. REC_2020_09_09_19_43_02_F).")
    args = parser.parse_args()

    chunks = sorted(glob.glob(args.chunk_glob))
    print(f"Found {len(chunks)} chunks: {[os.path.basename(c) for c in chunks]}")

    stream = SplitArchiveReader(chunks)
    try:
        with zipfile.ZipFile(stream, "r") as zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            mp4s = sorted([i for i in infos if i.filename.lower().endswith(".mp4")], key=lambda x: x.filename)
            xmls = sorted([i for i in infos if i.filename.lower().endswith(".xml")], key=lambda x: x.filename)
            others = [i for i in infos if i not in mp4s and i not in xmls]

            print(f"Archive contains {len(infos)} files: {len(mp4s)} mp4s, {len(xmls)} xmls, {len(others)} other")
            if args.clips:
                wanted = set(args.clips)
                hits = [m for m in mp4s if os.path.splitext(os.path.basename(m.filename))[0] in wanted]
                missing = wanted - {os.path.splitext(os.path.basename(m.filename))[0] for m in hits}
                os.makedirs(args.out_dir, exist_ok=True)
                for m in hits:
                    print(f"Extracting {m.filename} ({m.file_size / (1024**2):.1f} MB)")
                    zf.extract(m, path=args.out_dir)
                if missing:
                    print(f"Not found in archive: {sorted(missing)}")
                return

            for info in infos[:25]:
                print(f"  {info.filename} ({info.file_size / (1024**2):.2f} MB)")

            if not args.extract_p1:
                return

            os.makedirs(args.out_dir, exist_ok=True)
            # Extract all non-video metadata/XML files (small)
            for info in others + xmls:
                zf.extract(info, path=args.out_dir)
            print(f"Extracted {len(others) + len(xmls)} metadata/XML files to {args.out_dir}")

            # Extract the first mp4 clip that has a matching XML stem
            xml_stems = {os.path.splitext(os.path.basename(x.filename))[0] for x in xmls}
            chosen = next(
                (m for m in mp4s if os.path.splitext(os.path.basename(m.filename))[0] in xml_stems),
                mp4s[0] if mp4s else None,
            )
            if chosen:
                print(f"Extracting P1 sample clip: {chosen.filename} ({chosen.file_size / (1024**2):.1f} MB)")
                zf.extract(chosen, path=args.out_dir)
    finally:
        stream.close()


if __name__ == "__main__":
    main()
