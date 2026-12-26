"""Separate compressed-only acquisition from offline validation and authorized iteration."""

from contextlib import contextmanager
import fcntl
import hashlib
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from types import SimpleNamespace
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
BASE = EXP/"reserve"/"source"
LOCK = "afbbc89b830d01b78b7ee732b51d7ab180dcaca44dabac5741a3062f58354d2c"
SOURCES = {
    "__init__.py": "5e4b7aa81c5adc7f2aa25be66cefc4d5001a3efa9f5303b9357b7e6bf988b5f8",
    "catalog.py": "303cc03373e953ac33afafcc281a2be7f33f95b1a98bbae7e7880a5f205fa40b",
    "cache.py": "82bd8726c2ddf547d0ddc2e9ac640f2857774cd2334b8cfa014a741d396c8f1d",
    "stream.py": "e31283fab6f0dcac1746334ee56907c67b5fa5c060b2630a55f517ea24caba72",
}
for name, fingerprint in SOURCES.items():
    if hashlib.sha256((BASE/name).read_bytes()).hexdigest() != fingerprint:
        raise ImportError(f"changed reserve/source/{name}")
sys.path.insert(0, str(EXP))
try:
    from reserve.source import cache, catalog
    from reserve.source.catalog import Invalid, MIB, check, sha
finally:
    sys.path.pop(0)
check(Path(cache.__file__).resolve() == BASE/"cache.py", "unexpected reader module")

MEMBER = "v_vort_train/v_vort_300_349.npy"
DIRECTORY = "kf256-cascade-300-349"
SHAPE = (50, 500, 256, 256)
ORIGIN = dict(holdout_sha256=LOCK, index_sha256=catalog.INDEX_SHA)


def inspect(work):
    """No local member reads. Verify both central records and the shared ZIP boundary."""
    check(sha((HERE.parent/"HOLDOUT.md").read_bytes()) == LOCK, "HOLDOUT.md changed")
    left = catalog.inspect(work)
    tail = (Path(work)/"train.tail").read_bytes()
    check(sha(tail) == catalog.TAIL_SHA, "changed central directory")
    e = catalog.central_record(tail, catalog.ARCHIVE_SIZE, MEMBER, SHAPE, catalog.URL)
    check(e.start == left.stop and (e.start, e.stop, e.compressed, e.size, e.crc32) ==
          (22_981_487_244, 29_029_165_685, 6_047_678_304, 6_553_600_128, "70db525e"),
          "member differs from HOLDOUT.md")
    plan = catalog.intervals(e)
    check(len(plan) == 120 and {b-a for a, b in plan} == {50_397_320, 50_397_321},
          "unexpected HTTP range plan")
    return e, plan


def source_info(work):
    entry, plan = inspect(work)
    widths = [b-a for a, b in plan]
    return dict(**ORIGIN, doi=catalog.DOI, declared_archive_md5=catalog.ARCHIVE_MD5,
                archive_md5_checked=False, record=entry.public(), range_count=len(plan),
                shortest=min(widths), longest=max(widths))


def paced(opener, rate_mib, gap, clock, pause):
    """One serial connection at a time. Pace payload reads and the start of every retry."""
    check(0 < rate_mib < math.inf and 0 <= gap < math.inf, "invalid rate or gap")
    ready = -math.inf

    @contextmanager
    def request(req, timeout):
        nonlocal ready
        wait = ready-clock()
        if wait > 0:
            pause(wait)
        ready = clock()+gap
        with opener(req, timeout=timeout) as response:
            def read(size):
                t = clock()
                piece = response.read(size)
                delay = len(piece)/(MIB*rate_mib)-(clock()-t)
                if delay > 0:
                    pause(delay)
                return piece
            yield SimpleNamespace(status=response.status, geturl=response.geturl,
                                  headers=response.headers, read=read)
    return request


def directory(work, spool):
    parent = Path(spool if spool is not None else work).resolve()
    check(not {DIRECTORY, catalog.DIRECTORY}.intersection(parent.parts),
          "pass the parent spool, not a member cache")
    return parent/DIRECTORY


class BlindCache(cache.Cache):
    @contextmanager
    def lock(self, create=False, shared=False):
        # Reject a writer immediately if another writer or an iterator is active.
        if create:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        check(self.folder.is_dir() and not self.folder.is_symlink(), "invalid or absent member cache")
        flags = (os.O_CREAT | os.O_RDWR if create else os.O_RDONLY) | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(self.folder/"lock", flags, mode=0o600)
        try:
            check(stat.S_ISREG(os.fstat(fd).st_mode), "invalid lock file")
            try:
                fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Invalid("member cache is busy") from exc
            allowed = {"lock", "manifest.json", "manifest.tmp", "events.jsonl"}
            for i in range(len(self.plan)):
                allowed.update((self.segment(i).name, self.segment(i).with_suffix(".partial").name))
            for path in self.folder.iterdir():
                check(path.name in allowed and not path.is_symlink() and path.is_file()
                      and path.stat().st_nlink == 1, "foreign file or link in member cache")
            yield
        finally:
            os.close(fd)

    def fetch(self, *, rate_mib=8., gap=1., timeout=120, attempts=8, progress=False,
              opener=urlopen, clock=time.monotonic, pause=time.sleep):
        """Never call validate(), the inflater or an NPY parser in this phase."""
        check(timeout > 0 and attempts > 0, "invalid HTTP settings")
        throttled = paced(opener, rate_mib, gap, clock, pause)
        with self.lock(create=True):
            state = self.load() if self.path.exists() else dict(spec=self.spec, parts={}, phase="partial")
            previous = state["phase"]
            state["phase"] = "partial"
            self.save(state)
            try:
                self.obtain(state, throttled, timeout, attempts, pause, progress)
                # A previously verified spool is restored only if all original SHA-256s
                # still match. An initial download is never promoted by this method.
                state["phase"] = previous
                self.save(state)
                self.log("compressed_complete", parts=len(self.plan), size=self.entry.span)
                return state
            except BaseException as exc:
                self.log("fetch_incomplete", reason=type(exc).__name__, parts=len(state["parts"]))
                raise

    def validate(self):
        """Always offline. The inherited byte-only verifier yields no trajectories."""
        return super().validate(download=False)

    def pieces(self, state):
        # Reject an interrupted download before parsing even the local ZIP header.
        check(len(state["parts"]) == len(self.plan), "incomplete download")
        for i, (a, b) in enumerate(self.plan):
            path = self.segment(i)
            check(path.is_file() and path.stat().st_size == b-a, f"absent or truncated segment {i}")
        yield from super().pieces(state)

    def verified(self):
        state = self.load()
        check(state["phase"] == "verified", "run offline --verify before iteration")
        info, e = state["validation"], self.entry
        check(info["shape"] == list(e.shape) and info["crc32"] == e.crc32
              and info["uncompressed_bytes"] == e.size and info["dtype"] == "<f4"
              and info["fortran_order"] is False and info["header_bytes"] == 128,
              "inconsistent verification seal")
        for name in ("initial_sha256", "trajectory_sha256"):
            hashes = info[name]
            check(len(hashes) == e.shape[0] and all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes),
                  "invalid trajectory digests")
        return state


def cache_for(work, spool=None):
    return BlindCache(directory(work, spool), *inspect(work), ORIGIN)


def verified_info(work, spool=None):
    """Read only the existing verification seal. Iteration rechecks payload bytes."""
    store = cache_for(work, spool)
    with store.lock(shared=True):
        return store.verified()["validation"]


def iter_trajectories(work, spool=None):
    """Offline. Yield local 0..49 and separate C-order (500, 256, 256) <f4 arrays."""
    yield from cache_for(work, spool).rows()
