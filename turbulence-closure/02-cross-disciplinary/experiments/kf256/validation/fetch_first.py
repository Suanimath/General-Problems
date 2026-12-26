"""Fetch only Yi He / KF256 validation trajectory 0, never a full NPY file.

Data attribution: https://doi.org/10.5281/zenodo.14801580 (CC BY 4.0).
Run with an external scratch directory. A chunk is four sequential frames.
"""
import argparse
import ast
import hashlib
from pathlib import Path
import time
from urllib.request import Request, urlopen

URL = "https://zenodo.org/api/records/14801580/files/v_vort_validate.npy/content"
HEADER = 128
FRAME = 256**2 * 4
N_FRAMES = 500
TOTAL = HEADER + 40 * N_FRAMES * FRAME
END = HEADER + N_FRAMES * FRAME
CHUNK = 4
# Local digest of [0, END), not a checksum of the complete Zenodo file.
PREFIX_SHA256 = "a211204a6853ef05f57538dfa098f12afafec68ddb323688832216e35edef4d3"


def get_part(lo, stop):
    assert 0 <= lo < stop <= END
    request = Request(URL, headers={"Range": f"bytes={lo}-{stop-1}",
                                    "Accept-Encoding": "identity"})
    expected = f"bytes {lo}-{stop-1}/{TOTAL}"
    for attempt in range(8):
        try:
            with urlopen(request, timeout=55) as response:
                if (response.status != 206 or
                        response.headers.get("Content-Range") != expected):
                    raise ValueError("Invalid response range, refused to read body")
                data = response.read(stop-lo)
                if len(data) != stop-lo:
                    raise ValueError(f"Short read: {len(data)}")
                return data
        except (OSError, ValueError) as error:
            if attempt == 7:
                raise
            print("Retry", lo, error, flush=True)
            time.sleep(min(50, 2**attempt))


def fetch(root):
    root.mkdir(exist_ok=True, parents=True)
    header = get_part(0, HEADER)
    assert header[:10] == b"\x93NUMPY\x01\x00v\x00"
    assert ast.literal_eval(header[10:].decode().strip()) == {
        "descr": "<f4", "fortran_order": False, "shape": (40, 500, 256, 256)}
    (root/"validation.header").write_bytes(header)
    digest = hashlib.sha256()
    digest.update(header)
    for t in range(0, N_FRAMES, CHUNK):
        f = root/f"frames-{t:03d}.raw"
        lo = HEADER+t*FRAME
        stop = min(END, lo+CHUNK*FRAME)
        if not f.exists() or f.stat().st_size != stop-lo:
            part = get_part(lo, stop)
            tmp = f.with_suffix(".tmp")
            tmp.write_bytes(part)
            tmp.replace(f)
        digest.update(f.read_bytes())
        if t % 20 == 0 or stop == END:
            print(f"Validated bytes [0,{stop})", flush=True)
    print("sha256(header + trajectory 0)", digest.hexdigest())
    if digest.hexdigest() != PREFIX_SHA256:
        raise ValueError("Validation prefix changed or cached chunk corrupt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path)
    fetch(parser.parse_args().scratch)
