"""Member-only HTTP byte ranges, resumable local checksums and offline verified iteration."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .catalog import (DIRECTORY, INDEX_SHA, MIB, SPLIT_SHA, Invalid, check, inspect, intervals,
                      json_data, sha)
from .stream import trajectories


def _sync_directory(folder):
    fd = os.open(folder, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _encoded(data):
    return json.dumps(data, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode()


def _checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _write(path, payload):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as h:
        h.write(payload)
        h.flush()
        os.fsync(h.fileno())
    temp.replace(path)
    _sync_directory(path.parent)


class ShortRead(OSError):
    pass


def _request(entry, start, stop, output, opener, timeout):
    """One HTTP attempt. Reject a whole-file response before reading its body."""
    check(entry.start <= start < stop <= entry.stop, "range outside the sole registered member")
    request = Request(entry.url, headers={
        "Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity",
        "Cache-Control": "no-cache, no-transform", "User-Agent": "KF256-archive-check/1.0"})
    with opener(request, timeout=timeout) as response:
        check(response.status == 206 and response.geturl().startswith("https://"),
              "need HTTP 206 over HTTPS")
        headers = response.headers
        check(len(headers.get_all("Content-Range", [])) == 1, "missing or repeated Content-Range")
        result = re.fullmatch(r"bytes\s+(\d+)-(\d+)/(\d+)", headers["Content-Range"].strip(), re.I)
        check(result and tuple(map(int, result.groups())) == (start, stop-1, entry.archive_size),
              "Content-Range differs from requested interval or archive size")
        encodings = headers.get_all("Content-Encoding", [])
        check(not encodings or [v.strip().lower() for v in encodings] == ["identity"],
              "encoded content would invalidate the byte range")
        lengths = headers.get_all("Content-Length", [])
        check(not lengths or lengths == [str(stop-start)], "inconsistent Content-Length")
        remaining = stop-start
        digest = hashlib.sha256()
        with output.open("wb") as out:
            while remaining:
                block = response.read(min(MIB, remaining))
                if not block:
                    raise ShortRead("HTTP body ended early")
                check(len(block) <= remaining, "HTTP body overrun")
                out.write(block)
                digest.update(block)
                remaining -= len(block)
            check(not response.read(1), "excess bytes after requested range")
            out.flush()
            os.fsync(out.fileno())
    check(output.stat().st_size == stop-start and _checksum(output) == digest.hexdigest(),
          "segment failed immediate read-back SHA-256")
    return digest.hexdigest()


class Cache:
    def __init__(self, folder, entry, plan, origin):
        self.folder = Path(folder)
        self.path = self.folder/"manifest.json"
        self.entry, self.plan = entry, tuple(plan)
        check(self.plan and self.plan[0][0] == entry.start and self.plan[-1][1] == entry.stop
              and all(a < b for a, b in self.plan)
              and all(v[1] == w[0] for v, w in zip(self.plan, self.plan[1:])),
              "non-contiguous plan")
        self.spec = dict(format=1, origin=origin, member=entry.public(),
                         intervals=[[a, b] for a, b in self.plan])

    @contextmanager
    def lock(self, create=False, shared=False):
        if create:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        check(self.folder.is_dir(), "missing spool directory")
        with (self.folder/"lock").open("a+b" if create else "rb") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            yield

    def log(self, event, **keys):
        with (self.folder/"events.jsonl").open("ab") as handle:
            row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **keys)
            handle.write(_encoded(row)+b"\n")
            handle.flush()
            os.fsync(handle.fileno())

    def segment(self, i):
        return self.folder/f"part-{i:04d}.zipbytes"

    def save(self, state):
        _write(self.path, _encoded(dict(sha256=sha(_encoded(state)), state=state))+b"\n")

    def load(self):
        saved = json_data(self.path.read_bytes())
        state = saved["state"]
        check(saved["sha256"] == sha(_encoded(state)), "damaged local manifest")
        check(state["spec"] == self.spec, "different split, source or interval plan")
        check(state["phase"] in ("partial", "verified"), "unknown local phase")
        valid_keys = {str(i) for i in range(len(self.plan))}
        check(set(state["parts"]) <= valid_keys, "unrecognized spool records")
        if state["phase"] == "verified":
            check(set(state["parts"]) == valid_keys and "validation" in state,
                  "incomplete verified manifest")
        for digest in state["parts"].values():
            check(re.fullmatch("[0-9a-f]{64}", digest), "invalid segment digest")
        return state

    def fetch_part(self, i, opener, timeout, attempts, pause):
        a, b = self.plan[i]
        path = self.segment(i)
        partial = path.with_suffix(".partial")
        for attempt in range(1, attempts+1):
            retry = min(90, 2**attempt)
            try:
                digest = _request(self.entry, a, b, partial, opener, timeout)
                partial.replace(path)
                _sync_directory(path.parent)
                return digest
            except (HTTPError, URLError, http.client.HTTPException, OSError) as exc:
                status = getattr(exc, "code", None)
                self.log("attempt_failed", part=i, attempt=attempt, status=status,
                         reason=type(exc).__name__)
                transient = isinstance(exc, (URLError, http.client.HTTPException, ShortRead,
                                             TimeoutError, ConnectionError))
                if isinstance(exc, HTTPError):
                    transient = status in (408, 425, 429, 500, 502, 503, 504)
                    wait = exc.headers.get("Retry-After", "") if exc.headers else ""
                    if wait.isdecimal():
                        retry = max(retry, int(wait))
                    exc.close()
                if not transient or attempt == attempts:
                    raise
                pause(retry)
            finally:
                partial.unlink(missing_ok=True)
        raise Invalid("no HTTP attempts configured")

    def obtain(self, state, opener, timeout, attempts, pause, progress):
        for i, (a, b) in enumerate(self.plan):
            path = self.segment(i)
            digest = state["parts"].get(str(i))
            valid = (digest and path.is_file() and path.stat().st_size == b-a
                     and _checksum(path) == digest)
            if valid:
                continue
            if digest or path.exists():
                self.log("invalid_or_uncommitted_part", part=i)
            self.log("request", part=i, start=a, stop=b)
            if progress:
                print(f"fetch {i+1}/{len(self.plan)} bytes={a}-{b-1}", file=sys.stderr, flush=True)
            result = self.fetch_part(i, opener, timeout, attempts, pause)
            if digest:
                check(result == digest, "replacement payload differs from prior SHA-256")
            state["parts"][str(i)] = result
            self.save(state)
        check(len(state["parts"]) == len(self.plan), "missing parts after download")

    def pieces(self, state):
        for i, (a, b) in enumerate(self.plan):
            path = self.segment(i)
            check(str(i) in state["parts"] and path.is_file() and path.stat().st_size == b-a,
                  f"absent or truncated segment {i}")
            digest = hashlib.sha256()
            with path.open("rb") as inp:
                while block := inp.read(MIB):
                    digest.update(block)
                    yield block
            check(digest.hexdigest() == state["parts"][str(i)], f"segment SHA-256 differs at {i}")

    def validate(self, *, download=False, opener=urlopen, timeout=120, attempts=8,
                 pause=time.sleep, progress=False):
        """Download only on explicit request. Seal only after a complete, bounded streaming pass."""
        check(timeout > 0 and attempts > 0, "invalid HTTP settings")
        with self.lock(create=download):
            audit = {}
            try:
                if self.path.exists():
                    state = self.load()
                else:
                    check(download, "no local manifest to verify")
                    state = dict(spec=self.spec, parts={}, phase="partial")
                state["phase"] = "partial"
                self.save(state)
                if download:
                    self.obtain(state, opener, timeout, attempts, pause, progress)
                self.log("verify_start")
                for _ in trajectories(self.entry, self.pieces(state), audit):
                    raise AssertionError("preflight must never expose trajectories")
                if "validation" in state:
                    check(state["validation"] == audit, "different payload after earlier verification")
                state.update(phase="verified", validation=audit)
                self.save(state)
                self.log("verified", sha256=audit["npy_sha256"], rows=len(audit["trajectory_sha256"]))
                return state
            except BaseException as exc:
                self.log("verification_incomplete", reason=type(exc).__name__,
                         detail=str(exc) if isinstance(exc, Invalid) else "",
                         rows_read=len(audit.get("trajectory_sha256", [])))
                raise

    def verified(self):
        state = self.load()
        check(state["phase"] == "verified", "requires successful offline --verify or initial --fetch")
        return state

    def rows(self):
        with self.lock(shared=True):
            audit = {}
            try:
                state = self.verified()
                yield from trajectories(self.entry, self.pieces(state), audit, state["validation"])
            except BaseException as exc:
                count = len(audit.get("trajectory_sha256", []))
                if not (isinstance(exc, GeneratorExit) and count == self.entry.shape[0]):
                    self.log("iteration_incomplete", reason=type(exc).__name__, rows_read=count)
                raise


def cache_for(work, spool=None):
    entry = inspect(work)
    plan = intervals(entry)
    check(all(32*MIB <= b-a <= 64*MIB for a, b in plan), "nonstandard production ranges")
    return Cache(Path(spool if spool is not None else work)/DIRECTORY, entry, plan,
                 dict(split_sha256=SPLIT_SHA, index_sha256=INDEX_SHA))


def iter_trajectories(work, spool=None):
    """Yield local indices 0 through 29 and independent C-order <f4 arrays, with no network."""
    yield from cache_for(work, spool).rows()


def verified_info(work, spool=None):
    """Read the completed local seal, including per-row and per-initial-frame SHA-256."""
    store = cache_for(work, spool)
    with store.lock(shared=True):
        return store.verified()["validation"]
