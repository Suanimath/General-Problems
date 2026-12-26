"""Fetch only the requested .mat entry in Jakhar's public DNS archive.

Dataset: https://doi.org/10.5281/zenodo.17173020 (CC BY 4.0).
No archive paths are used as destination paths. CRC32 and sizes are checked.
"""
import argparse
import io
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile
import zlib

TOTAL = {1: 977308466, 2: 966682371, 3: 973873633, 4: 3891514632}


def fetch(case, start, end, directory):
    base = f"https://zenodo.org/api/records/17173020/files/Case{case}.zip/content"
    with tempfile.TemporaryDirectory(dir=directory) as t:
        data = Path(t) / "part"
        headers = Path(t) / "headers"
        n = end + 1 - start
        subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "--retry-delay", "15",
                        "--connect-timeout", "20", "--max-time", "300",
                        "--max-filesize", str(n), "-D", str(headers),
                        "--range", f"{start}-{end}", base, "-o", str(data)], check=True)
        expected = f"content-range: bytes {start}-{end}/{TOTAL[case]}"
        if expected not in headers.read_text().lower().splitlines() or data.stat().st_size != n:
            raise IOError(f"Invalid Range response for {case}, {start}..{end}")
        return data.read_bytes()


def obtain(directory, case, split):
    directory.mkdir(exist_ok=True, parents=True)
    n = TOTAL[case]
    tail_start = n - 65536
    index = fetch(case, tail_start, n - 1, directory)
    with zipfile.ZipFile(io.BytesIO(index)) as z:
        prefix = f"Case{case}/" if case == 4 else f"Case{case}/DNS/"
        item = z.getinfo(prefix + split + ".mat")
    name = directory / f"Case{case}-{split}.mat"
    if name.exists():
        with name.open("rb") as f:
            crc = 0
            for block in iter(lambda: f.read(2**20), b""):
                crc = zlib.crc32(block, crc)
        if crc == item.CRC and name.stat().st_size == item.file_size:
            print("verified", name, flush=True)
            return
        raise IOError(f"Existing file fails verification: {name}")
    start = item.header_offset + tail_start
    finish = start + item.compress_size
    partial = name.with_suffix(".part")
    decoder = zlib.decompressobj(-15)
    if item.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError(item.compress_type)
    crc = 0
    offset = start
    with partial.open("wb") as out:
        while offset < finish:
            end = min(offset + 32*1024**2, finish) - 1
            raw = fetch(case, offset, end, directory)
            if offset == start:
                if raw[:4] != b"PK\x03\x04":
                    raise ValueError("Missing ZIP local header")
                size = 30 + sum(struct.unpack_from("<HH", raw, 26))
                raw = raw[size:]
                finish += size
            block = decoder.decompress(raw)
            crc = zlib.crc32(block, crc)
            out.write(block)
            offset = end + 1
            print(f"Case {case} {split} {out.tell()}/{item.file_size}", flush=True)
        block = decoder.flush()
        crc = zlib.crc32(block, crc)
        out.write(block)
    if not decoder.eof or crc != item.CRC or partial.stat().st_size != item.file_size:
        raise IOError(f"Invalid ZIP data for {case}, {split}")
    os.replace(partial, name)
    print("verified", name, f"CRC32={crc:08x}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("split", choices=("test","train"))
    p.add_argument("cases", type=int, choices=tuple(TOTAL), nargs="+")
    args = p.parse_args()
    for i in args.cases:
        obtain(args.directory, i, args.split)
