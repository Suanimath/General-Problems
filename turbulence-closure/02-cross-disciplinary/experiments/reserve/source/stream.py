"""Bounded ZIP/NPY parsing. A first pass verifies bytes only, a second yields one row at a time."""

import hashlib
import io
import math
import struct
import zlib

import numpy as np

from .catalog import MIB, check, sha


class Cursor:
    def __init__(self, parts):
        self.parts = iter(parts)
        self.buf = memoryview(b"")

    def take(self, count):
        while count:
            while not self.buf:
                block = next(self.parts, None)
                check(block is not None, "truncated stream")
                self.buf = memoryview(block)
            n = min(count, len(self.buf), MIB)
            block = self.buf[:n]
            self.buf = self.buf[n:]
            count -= n
            yield block

    def read(self, count):
        return b"".join(self.take(count))

    def finish(self):
        check(not self.buf and next(self.parts, None) is None, "unexpected trailing bytes")


def _local_header(cursor, entry):
    head = cursor.read(30)
    sig, version, flags, method, _, _, crc, csize, usize, nlen, extra = struct.unpack("<4s5H3I2H", head)
    check(sig == b"PK\x03\x04" and 20 <= version <= 45, "local ZIP signature or version")
    check((flags, method) == (entry.flags, entry.method), "inconsistent local flags/compression")
    check(nlen == len(entry.name) and cursor.read(nlen) == entry.name.encode("ascii"),
          "different local ZIP member")
    trailer = entry.span-30-nlen-extra-entry.compressed
    check(trailer in (12, 16, 20, 24), "unexpected descriptor length")
    check(crc in (0, int(entry.crc32, 16)) and csize in (0, entry.compressed, 0xffffffff)
          and usize in (0, entry.size, 0xffffffff), "inconsistent ZIP header sizes or CRC")
    ext = cursor.read(extra)
    z64 = None
    while ext:
        check(len(ext) >= 4, "truncated extra field")
        kind, length = struct.unpack_from("<HH", ext)
        check(len(ext) >= length+4, "bad extra field length")
        if kind == 1:
            check(z64 is None, "duplicate ZIP64 extras")
            z64 = ext[4:4+length]
        ext = ext[4+length:]
    if 0xffffffff in (csize, usize):
        check(z64 is not None and len(z64) >= 16, "missing ZIP64 sizes")
        large_size, large_compressed = struct.unpack_from("<QQ", z64)
        check(large_size in (0, entry.size) and large_compressed in (0, entry.compressed),
              "inconsistent ZIP64 sizes")
    return trailer


def _descriptor(data, entry):
    if len(data) in (16, 24):
        check(data[:4] == b"PK\x07\x08", "invalid data descriptor signature")
        data = data[4:]
    fields = struct.unpack("<III" if len(data) == 12 else "<IQQ", data)
    check(fields == (int(entry.crc32, 16), entry.compressed, entry.size),
          "descriptor CRC32 or size differs from directory")


def _inflate(compressed):
    dec = zlib.decompressobj(-15)
    for view in compressed:
        check(not dec.eof, "deflate ended before the claimed compressed length")
        pending = view
        while pending:
            decoded = dec.decompress(pending, MIB)
            check(not dec.unused_data, "extra bytes inside the compressed member")
            check(decoded or len(dec.unconsumed_tail) < len(pending), "stalled deflate stream")
            pending = dec.unconsumed_tail
            if decoded:
                yield decoded
    # Drain output buffered exactly at a max_length boundary, without unbounded flush().
    while not dec.eof:
        decoded = dec.decompress(b"", MIB)
        check(decoded or dec.eof, "truncated deflate stream")
        if decoded:
            yield decoded


def _decode(cursor, entry, audit):
    trailer = _local_header(cursor, entry)
    raw = hashlib.sha256()
    crc, size = 0, 0
    for decoded in _inflate(cursor.take(entry.compressed)):
        size += len(decoded)
        check(size <= entry.size, "deflate output exceeds registered length")
        raw.update(decoded)
        crc = zlib.crc32(decoded, crc)
        yield decoded
    check(size == entry.size and f"{crc:08x}" == entry.crc32, "member length or CRC32 mismatch")
    _descriptor(cursor.read(trailer), entry)
    cursor.finish()
    audit.update(npy_sha256=raw.hexdigest(), crc32=f"{crc:08x}", uncompressed_bytes=size,
                 local_header_bytes=entry.span-entry.compressed-trailer, descriptor_bytes=trailer,
                 data_offset=entry.stop-trailer-entry.compressed)


def _npy_header(raw, entry):
    header_size = entry.size-4*math.prod(entry.shape)
    check(header_size == 128, "unexpected NPY header budget")
    header = raw.read(header_size)
    view = io.BytesIO(header)
    version = np.lib.format.read_magic(view)
    parsers = {(1, 0): np.lib.format.read_array_header_1_0,
               (2, 0): np.lib.format.read_array_header_2_0}
    check(version in parsers, "unexpected NPY version")
    shape, fortran, dtype = parsers[version](view)
    check(view.tell() == header_size and shape == entry.shape and not fortran and dtype.str == "<f4",
          "NPY shape, C order, dtype or header size differs from contract")
    return dict(header_sha256=sha(header), header_bytes=header_size, npy_version=list(version),
                dtype=dtype.str, shape=list(shape), fortran_order=False)


def trajectories(entry, pieces, audit, expected=None):
    """With no previous seal, verify hashes without creating arrays or yielding data."""
    record = hashlib.sha256()

    def blocks():
        for part in pieces:
            record.update(part)
            yield part

    raw = Cursor(_decode(Cursor(blocks()), entry, audit))
    audit.update(_npy_header(raw, entry), trajectory_sha256=[], initial_sha256=[])
    rows, frames, nx, ny = entry.shape
    frame_size = nx*ny*4
    row_size = frames*frame_size
    for i in range(rows):
        row_digest, initial_digest = hashlib.sha256(), hashlib.sha256()
        if expected is not None:
            data = np.empty((frames, nx, ny), dtype="<f4", order="C")
            dest = memoryview(data).cast("B")
        offset = 0
        for part in raw.take(row_size):
            if offset < frame_size:
                initial_digest.update(part[:frame_size-offset])
            row_digest.update(part)
            end = offset+len(part)
            if expected is not None:
                dest[offset:end] = part
            offset = end
        audit["trajectory_sha256"].append(row_digest.hexdigest())
        audit["initial_sha256"].append(initial_digest.hexdigest())
        if i+1 == rows:
            # Finalize CRC, descriptor and compressed SHA before yielding the last trajectory.
            raw.finish()
            first = audit["initial_sha256"]
            pairs = [[j, k] for j in range(rows) for k in range(j+1, rows) if first[j] == first[k]]
            audit.update(local_record_sha256=record.hexdigest(), repeated_initial_pairs=pairs)
            if expected is not None:
                check(audit == expected, "full verification differs from prior seal")
        if expected is not None:
            check(row_digest.hexdigest() == expected["trajectory_sha256"][i]
                  and initial_digest.hexdigest() == expected["initial_sha256"][i],
                  f"trajectory digest mismatch at local index {i}")
            yield i, data
            del dest, data
