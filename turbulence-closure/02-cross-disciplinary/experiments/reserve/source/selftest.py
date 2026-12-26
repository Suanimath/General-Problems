"""Synthetic ZIP64 and HTTP-only tests. No real data path or network required."""

from dataclasses import replace
from email.message import Message
import io
import json
from pathlib import Path
import re
import socket
import struct
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
import zipfile

import numpy as np

from .cache import Cache
from .catalog import Invalid, PACKAGE, central_record, check, intervals, sha
from .stream import trajectories


VIRTUAL_BASE = 5*2**32+1729
SYNTHETIC = "https://synthetic.invalid/data.zip"
LABEL = "fixtures/trajectories_00_02.npy"


class NonSeekable(io.BytesIO):
    def seek(self, *args):
        raise io.UnsupportedOperation("test data descriptors")

    def tell(self):
        # A multi-gigabyte prefix exists only in the declared byte offsets.
        return super().tell()+VIRTUAL_BASE


class Fixture:
    def __init__(self, large=False, bad_dtype=False, zeros=False, fortran=False):
        shape = (3, 31, 96, 100) if large else (3, 9, 11, 13)
        rng = np.random.default_rng(270299)
        x = rng.standard_normal(shape, dtype=np.float32)
        if zeros:
            x.fill(0)
        x[2, 0] = x[0, 0]  # same initial frame, generally a distinct trajectory
        if bad_dtype:
            x = x.view("<i4")
        if fortran:
            x = np.asfortranarray(x)
        buf = io.BytesIO()
        np.save(buf, x, allow_pickle=False)
        self.raw = buf.getvalue()
        self.x = x
        target = NonSeekable()
        with zipfile.ZipFile(target, "w", allowZip64=True) as f:
            f.writestr("left.bin", rng.bytes(4000))
            item = zipfile.ZipInfo(LABEL)
            item.compress_type = zipfile.ZIP_DEFLATED
            # Synthetic timestamp and Unix UID/GID extras of the central directory's lengths.
            item.extra = (struct.pack("<HHBIII", 0x5455, 13, 7, 0, 0, 0)
                          + struct.pack("<HHBBIBI", 0x7875, 11, 1, 4, 0, 4, 0))
            with f.open(item, "w", force_zip64=large) as stream:
                stream.write(self.raw)
            f.writestr("right.bin", rng.bytes(150000))
        self.data = target.getvalue()
        self.entry = central_record(self.data[-131072:], len(self.data)+VIRTUAL_BASE,
                                    LABEL, x.shape, SYNTHETIC)
        self.parts = intervals(self.entry, 287_401 if large else 4_037)
        check(self.entry.start > 2**32 and self.entry.stop <= VIRTUAL_BASE+len(self.data)-150000,
              "synthetic offset or adjacent member")
        self.requests = []
        self.failures = {}

    def cache(self, directory):
        return Cache(directory, self.entry, self.parts, {"test": True})

    def local(self, a, b):
        return self.data[a-VIRTUAL_BASE:b-VIRTUAL_BASE]

    def opener(self, request, timeout):
        check(request.full_url == SYNTHETIC and timeout > 0, "unexpected network destination")
        check(request.get_header("Accept-encoding") == "identity", "encoded range")
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", request.get_header("Range"))
        a, end = map(int, match.groups())
        span = (a, end+1)
        i = self.parts.index(span)
        self.requests.append(i)
        fail = self.failures.pop(i, None)
        if fail == "rate":
            headers = Message()
            headers["Retry-After"] = "3"
            raise HTTPError(SYNTHETIC, 429, "wait", headers, io.BytesIO(b""))
        h = Message()
        h["Content-Range"] = f"bytes {a+int(fail=='start')}-{end}/{self.entry.archive_size+int(fail=='size')}"
        h["Content-Length"] = str(end+1-a+int(fail == "length"))
        if fail == "encoding":
            h["Content-Encoding"] = "gzip"
        if fail == "ambiguous":
            h["Content-Range"] = h["Content-Range"]
        body = self.local(*span)
        if fail == "short":
            body = body[:-2]
        if fail == "extra":
            body += b"x"
        response = io.BytesIO(body)
        response.status = 200 if fail == "full" else 206
        if fail == "full":
            response.read = lambda *_: check(False, "must not read an unbounded response")
        response.headers = h
        response.geturl = lambda: SYNTHETIC
        return response


def reject(operation, message, error=Invalid):
    try:
        operation()
    except error as exc:
        check(message in str(exc), f"unexpected exception: {exc}")
    else:
        raise AssertionError(f"did not reject {message}")


def preflight(entry, payload):
    report = {}
    check(list(trajectories(entry, [payload], report)) == [], "preflight exposed data")
    return report


def complete(root, fixture):
    store = fixture.cache(root)
    state = store.validate(download=True, opener=fixture.opener, attempts=1)
    check(fixture.requests == list(range(len(fixture.parts))), "extra HTTP requests")
    seal = state["validation"]
    check(seal["npy_sha256"] == sha(fixture.raw), "uncompressed SHA")
    record = fixture.local(fixture.entry.start, fixture.entry.stop)
    check(seal["local_record_sha256"] == sha(record), "compressed SHA")
    check(seal["initial_sha256"] == [sha(row[0].tobytes()) for row in fixture.x], "initial hashes")
    check(seal["trajectory_sha256"] == [sha(row.tobytes()) for row in fixture.x], "row hashes")
    restored = list(store.rows())
    for i, row in restored:
        check(np.array_equal(row, fixture.x[i]) and row.flags.c_contiguous and row.dtype.str == "<f4",
              "non-identical decoded row")
        check(row.flags.owndata and row is not fixture.x[i], "array alias")
    check([i for i, _ in restored] == [0, 1, 2], "row order")
    check(store.validate()["validation"] == seal, "offline round trip")
    check(not list(root.glob("*.npy")) and not list(root.glob("*.partial")), "unexpected raw output")
    check(sum(f.stat().st_size for f in root.glob("*.zipbytes")) == fixture.entry.span,
          "unexpected compressed storage")
    return seal


def main():
    tests = []
    with TemporaryDirectory(dir=PACKAGE) as tmp:
        root = Path(tmp)
        small = Fixture()
        seal = complete(root/"offset", small)
        check(seal["descriptor_bytes"] == 16 and seal["local_header_bytes"] == 93
              and seal["repeated_initial_pairs"] == [[0, 2]],
              "offset-only ZIP64 or duplicate detection")
        tests.append("large offsets, 109-byte overhead, classic descriptor, duplicate initials, C-order copies")
        large = Fixture(large=True)
        check(complete(root/"size", large)["descriptor_bytes"] == 24, "ZIP64 descriptor")
        tests.append("ZIP64 local sizes and descriptor, trajectory larger than read buffer")
        complete(root/"zeros", Fixture(large=True, zeros=True))
        tests.append("bounded inflate of highly compressible member")

        for sample in (small, large):
            entry = sample.entry
            record = sample.local(entry.start, entry.stop)
            size = 16 if sample is small else 24
            stripped = record[:-size]+record[-size+4:]
            check(preflight(replace(entry, stop=entry.stop-4), stripped)["npy_sha256"] == sha(sample.raw),
                  "unsigned descriptor")
        tests.append("both unsigned descriptor lengths")

        sample = Fixture()
        store = sample.cache(root/"resume")
        sample.failures[1] = "short"
        reject(lambda: store.validate(download=True, opener=sample.opener, attempts=1),
               "ended early", OSError)
        reject(lambda: next(store.rows()), "requires successful")
        check(set(store.load()["parts"]) == {"0"}, "unsealed fragment persisted")
        sample.requests.clear()
        delays = []
        sample.failures[1] = "rate"
        first = store.validate(download=True, opener=sample.opener, attempts=2, pause=delays.append)
        check(sample.requests == [1]+list(range(1, len(sample.parts))) and delays == [3],
              "range resume or retry-after")
        tests.append("interrupted range, fail closed, exact resume, 429 retry")
        segment = store.segment(1)
        bad = bytearray(segment.read_bytes())
        bad[0] ^= 1
        segment.write_bytes(bad)
        sample.requests.clear()
        repaired = store.validate(download=True, opener=sample.opener)
        check(sample.requests == [1] and repaired == first, "repair only the corrupt part")
        sample.requests.clear()
        check(store.validate(download=True, opener=sample.opener) == first and not sample.requests,
              "revalidated cache triggered a download")
        tests.append("local digest repair, offline verification, no repeated download")
        gen = store.rows()
        next(gen)
        gen.close()
        events = [json.loads(line)["event"] for line in (store.folder/"events.jsonl").read_text().splitlines()]
        check("iteration_incomplete" in events and "verification_incomplete" in events,
              "missing incomplete-operation log")
        tests.append("early reader closure and failed preflight journal")
        original_manifest = store.path.read_bytes()
        store.path.write_bytes(original_manifest.replace(b'"phase":"verified"', b'"phase":"partial"'))
        reject(store.load, "damaged local manifest")
        tests.append("manifest checksum")

        for mode, err in (("start", "Content-Range"), ("size", "Content-Range"),
                          ("ambiguous", "Content-Range"), ("length", "Content-Length"),
                          ("encoding", "encoded content"), ("full", "HTTP 206"), ("extra", "excess bytes")):
            sample = Fixture()
            sample.failures = {0: mode}
            store = sample.cache(root/f"response-{mode}")
            reject(lambda: store.validate(download=True, opener=sample.opener), err)
            check(not store.load()["parts"], "accepted malformed response")
        tests.append("seven rejected HTTP response types including 200 before body read")

        e = small.entry
        record = small.local(e.start, e.stop)
        reject(lambda: preflight(replace(e, crc32="bad00bad"), record), "CRC32 mismatch")
        damaged = bytearray(record)
        damaged[-1] ^= 1
        reject(lambda: preflight(e, damaged), "descriptor CRC32")
        damaged[30] ^= 1
        reject(lambda: preflight(e, damaged), "different local ZIP member")
        reject(lambda: preflight(e, record[:-1]), "truncated stream")
        reject(lambda: preflight(e, record+b"X"), "unexpected trailing")
        tests.append("CRC32, descriptor, local identity, truncated and trailing bytes")
        for bad in (Fixture(bad_dtype=True), Fixture(fortran=True)):
            reject(lambda: preflight(bad.entry, bad.local(bad.entry.start, bad.entry.stop)), "NPY shape")
        reject(lambda: preflight(replace(e, shape=(3, 9, 13, 11)), record), "NPY shape")
        tests.append("reject wrong NPY dtype, dimensions, and Fortran layout")
    print(json.dumps(dict(synthetic=True, network=False, checks=tests), indent=2))


if __name__ == "__main__":
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network disabled")):
        main()
