"""Pinned ZIP64 central directory. This module never opens the archived NPY member."""

from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import zipfile


PACKAGE = Path(__file__).resolve().parent
SPLIT_SHA = "43bb1bb3656219beb67a5c70c28b408e83ceb5fc0281f9d9c04c4f7c4b9928cf"
INDEX_SHA = "56c161ee311c1604bd582e1564a7748f4d517422330e24f4ee6561db5fa11a98"
TAIL_SHA = "4e4d41ecb819700aea97899c0d1d524d62127e63bf9e76be3397f622bfbba7ef"
ARCHIVE = "v_vort_train.zip"
ARCHIVE_SIZE = 35_077_184_112
URL = "https://zenodo.org/api/records/14801580/files/v_vort_train.zip/content"
DOI = "10.5281/zenodo.14801580"
ITEM = "v_vort_train/v_vort_270_299.npy"
ARCHIVE_MD5 = "md5:1bc03ccff1fa5e4a3ed90f04b6131f73"
DIRECTORY = "kf256-reserve-270-299"
MIB = 1 << 20
SHAPE = (30, 500, 256, 256)


class Invalid(ValueError):
    """Acquisition stopped on an inconsistent contract or a failed integrity check."""


def check(condition, text):
    if not condition:
        raise Invalid(text)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_data(blob):
    def mapping(items):
        d = dict(items)
        check(len(items) == len(d), "duplicate key in JSON")
        return d
    return json.loads(blob, object_pairs_hook=mapping)


class Tail(io.BytesIO):
    """Use the original absolute offsets inside an isolated end-of-archive fragment."""

    def __init__(self, tail, total):
        super().__init__(tail)
        self.base = total-len(tail)
        check(self.base >= 0, "shorter than the known tail")

    def tell(self):
        return super().tell()+self.base

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            check(offset >= self.base, "requested data outside the supplied ZIP tail")
            offset -= self.base
        return super().seek(offset, whence)+self.base


@dataclass(frozen=True)
class Record:
    url: str
    archive_size: int
    name: str
    start: int
    stop: int             # exclusive, immediately before the next local ZIP header
    compressed: int
    size: int
    crc32: str
    method: int
    flags: int
    shape: tuple
    tail_sha256: str
    directory_offset: int
    directory_entries: int

    @property
    def span(self):
        return self.stop-self.start

    def public(self):
        return dict(asdict(self), shape=list(self.shape), span=self.span)


def central_record(tail, archive_size, name, shape, url):
    """Read the directory, never ZipFile.open() the actual entry."""
    with zipfile.ZipFile(Tail(tail, archive_size), "r") as archive:
        items = archive.infolist()
        starts = [item.header_offset for item in items]
        check(len(starts) == len(set(starts)) and all(0 <= x < archive.start_dir for x in starts),
              "unexpected local offsets")
        found = [item for item in items if item.filename == name]
        check(len(found) == 1, "member missing or ambiguous")
        item = found[0]
        check(item.flag_bits == 8 and item.compress_type == zipfile.ZIP_DEFLATED,
              "expected unencrypted deflate with descriptor")
        check(not item.is_dir() and item.orig_filename == name, "unexpected member name")
        start = item.header_offset
        stop = min(x for x in starts+[archive.start_dir] if x > start)
        base = 30+len(name.encode("ascii"))+item.compress_size
        check(12 <= stop-start-base <= 65535+24, "overlap or unrecognized ZIP layout")
        return Record(url, archive_size, name, start, stop, item.compress_size, item.file_size,
                      f"{item.CRC:08x}", item.compress_type, item.flag_bits, tuple(shape), sha(tail),
                      archive.start_dir, len(items))


def inspect(work):
    """Access only the frozen split, original index JSON and final 128 KiB fragment."""
    split = PACKAGE.parent/"SPLIT.md"
    check(sha(split.read_bytes()) == SPLIT_SHA, "SPLIT.md changed")
    root = Path(work)
    index, tail = root/"kf-index.json", root/"train.tail"
    check(index.stat().st_size == 5943 and tail.stat().st_size == 128*1024, "unknown metadata length")
    raw, fragment = index.read_bytes(), tail.read_bytes()
    check(sha(raw) == INDEX_SHA and sha(fragment) == TAIL_SHA, "unexpected index or ZIP tail digest")
    origin = json_data(raw)
    check(origin["id"] == 14801580 and origin["doi"] == DOI, "record identifier")
    matching = [x for x in origin["files"] if x["key"] == ARCHIVE]
    check(len(matching) == 1, "archive entry")
    blob = matching[0]
    check(blob["size"] == ARCHIVE_SIZE and blob["checksum"] == ARCHIVE_MD5
          and blob["id"] == "2c821472-81d9-4aeb-9ed1-658cc82d3a4e" and blob["links"]["self"] == URL,
          "archive metadata")
    entry = central_record(fragment, ARCHIVE_SIZE, ITEM, SHAPE, URL)
    check((entry.start, entry.stop, entry.compressed, entry.size, entry.crc32,
           entry.directory_offset, entry.directory_entries) ==
          (19_352_875_946, 22_981_487_244, 3_628_611_189, 3_932_160_128, "425038a7",
           35_077_182_360, 13), "ZIP metadata mismatch with the registered split")
    return entry


def intervals(entry, target=48*MIB):
    """Cover [start, stop) exactly. Redistribute the remainder rather than fetching a tiny tail."""
    count = max(1, (entry.span+target//2)//target)
    points = [entry.start+i*entry.span//count for i in range(count+1)]
    return list(zip(points[:-1], points[1:], strict=True))


def source_info(work):
    entry = inspect(work)
    blocks = intervals(entry)
    lengths = [b-a for a, b in blocks]
    check(min(lengths) >= 32*MIB and max(lengths) <= 64*MIB, "segment size outside requested window")
    return dict(split_sha256=SPLIT_SHA, index_sha256=INDEX_SHA, doi=DOI,
                declared_archive_md5=ARCHIVE_MD5, archive_md5_checked=False,
                range_count=len(blocks), shortest=min(lengths), longest=max(lengths),
                record=entry.public())
