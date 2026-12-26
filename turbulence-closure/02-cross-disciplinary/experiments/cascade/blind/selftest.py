"""Synthetic ZIP64 and in-process HTTP fixtures only. Network is disabled."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import adapter as a, __main__ as cli
from reserve.source import stream
from reserve.source.selftest import Fixture


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise AssertionError("no external requests in tests")


class VirtualTime:
    def __init__(self):
        self.now = 0.
        self.starts = []

    def fetch(self, fixture, store, **kw):
        def opener(req, timeout):
            self.starts.append(self.now)
            return fixture.opener(req, timeout)
        return store.fetch(opener=opener, clock=lambda: self.now,
                           pause=lambda dt: setattr(self, "now", self.now+dt), **kw)


class BlindTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=a.HERE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clock = VirtualTime()

    def store(self, f):
        return a.BlindCache(self.root/a.DIRECTORY, f.entry, f.parts, a.ORIGIN)

    def test_phases(self):
        f = Fixture(large=True)
        f.parts = a.catalog.intervals(f.entry, f.entry.span//120)
        self.assertEqual(len(f.parts), 120)
        store = self.store(f)
        with patch.object(a, "inspect", return_value=(f.entry, f.parts)), \
             patch.object(a.cache, "trajectories", side_effect=AssertionError("premature inflate")):
            state = self.clock.fetch(f, store, rate_mib=2., gap=0.)
            self.assertEqual(f.requests, list(range(120)))
            self.assertEqual((len(state["parts"]), state["phase"]), (120, "partial"))
            self.assertNotIn("validation", state)
            self.assertAlmostEqual(self.clock.now, f.entry.span/(2*a.MIB))
            with self.assertRaisesRegex(a.Invalid, "offline --verify"):
                a.verified_info(None, self.root)
            with self.assertRaisesRegex(a.Invalid, "offline --verify"):
                next(a.iter_trajectories(None, self.root))
        with patch.object(np, "empty", side_effect=AssertionError("preflight created an array")):
            state = store.validate()
        self.assertEqual(state["phase"], "verified")
        with patch.object(a, "inspect", return_value=(f.entry, f.parts)):
            info = a.verified_info(None, self.root)
            self.assertEqual(info["npy_sha256"], a.sha(f.raw))
            self.assertEqual(info["descriptor_bytes"], 24)
            self.assertEqual(info["repeated_initial_pairs"], [[0, 2]])
            out = list(a.iter_trajectories(None, self.root))
        self.assertEqual(len(out), 3)
        for j, (i, x) in enumerate(out):
            self.assertEqual(i, j)
            self.assertTrue(x.flags.c_contiguous and x.flags.owndata and x.dtype.str == "<f4")
            np.testing.assert_array_equal(x, f.x[i])
        self.assertEqual(len(f.requests), 120)
        self.assertFalse(list(self.root.rglob("*.npy")))

    def test_retry_and_repair(self):
        f = Fixture()
        store = self.store(f)
        f.failures[1] = "short"
        with self.assertRaises(OSError):
            self.clock.fetch(f, store, attempts=1)
        self.assertEqual(list(store.load()["parts"]), ["0"])
        self.assertFalse(list(store.folder.glob("*.partial")))
        with patch.object(stream, "_inflate", side_effect=AssertionError("partial inflate")):
            with self.assertRaisesRegex(a.Invalid, "incomplete download"):
                store.validate()
        f.requests.clear()
        f.failures[1] = "rate"
        self.clock.starts.clear()
        self.clock.fetch(f, store, gap=1.25, attempts=2)
        self.assertEqual(f.requests, [1, *range(1, len(f.parts))])
        self.assertGreaterEqual(self.clock.starts[1]-self.clock.starts[0], 3.)
        self.assertGreaterEqual(min(np.diff(self.clock.starts)), 1.25)
        first = store.validate()
        f.requests.clear()
        self.assertEqual(first, self.clock.fetch(f, store))
        self.assertEqual(f.requests, [])
        store.segment(1).unlink()
        with self.assertRaisesRegex(a.Invalid, "absent or truncated"):
            store.validate()
        self.assertEqual(store.load()["phase"], "partial")
        self.clock.fetch(f, store)
        self.assertEqual(f.requests, [1])
        self.assertEqual(first, store.validate())

    def test_isolation(self):
        for name in (a.DIRECTORY, a.catalog.DIRECTORY):
            with self.assertRaises(a.Invalid):
                a.directory(None, self.root/name)
        f = Fixture()
        store = self.store(f)
        with store.lock(create=True):
            with self.assertRaisesRegex(a.Invalid, "busy"):
                self.clock.fetch(f, store)
        self.assertFalse(f.requests)
        store.segment(0).symlink_to(store.folder/"lock")
        with self.assertRaisesRegex(a.Invalid, "link"):
            self.clock.fetch(f, store)
        store.segment(0).unlink()
        self.clock.fetch(f, store)
        store.validate()
        source = store.rows()
        next(source)
        try:
            with self.assertRaisesRegex(a.Invalid, "busy"):
                store.validate()
        finally:
            source.close()
        store.validate()
        other = a.BlindCache(store.folder, replace(f.entry, name="other.npy"), f.parts, a.ORIGIN)
        with self.assertRaisesRegex(a.Invalid, "different split"):
            self.clock.fetch(f, other)

    def test_refuse(self):
        for damage in ("full", "start", "size", "ambiguous", "encoding", "extra"):
            f = Fixture()
            store = self.store(f)
            f.failures[0] = damage
            with self.assertRaises(a.Invalid, msg=damage):
                self.clock.fetch(f, store)
            self.assertFalse(store.load()["parts"])
        f = Fixture(bad_dtype=True)
        store = self.store(f)
        store.path.unlink()
        self.clock.fetch(f, store)
        with self.assertRaisesRegex(a.Invalid, "NPY shape"):
            store.validate()
        self.assertEqual(store.load()["phase"], "partial")
        big = replace(f.entry, compressed=6_047_678_304, size=6_553_600_128)
        tag = struct.pack("<4sIQQ", b"PK\x07\x08", int(big.crc32, 16), big.compressed, big.size)
        stream._descriptor(tag, big)
        with self.assertRaisesRegex(a.Invalid, "descriptor"):
            stream._descriptor(tag, replace(big, size=big.size % (1 << 32)))

    def test_cli(self):
        f = Fixture()
        store = self.store(f)
        call = store.fetch
        def mock(**args):
            return call(opener=f.opener, gap=0., rate_mib=100., **{
                k: v for k, v in args.items() if k not in ("gap", "rate_mib")})
        with patch.object(cli, "source_info", return_value={}), \
             patch.object(cli, "cache_for", return_value=store), patch.object(store, "fetch", mock):
            for action, phase in (([], "metadata_only"), (["--fetch"], "downloaded"),
                                  (["--verify"], "verified")):
                output = io.StringIO()
                with redirect_stdout(output), redirect_stderr(io.StringIO()):
                    self.assertEqual(cli.main(["--work", str(self.root), *action]), 0)
                result = json.loads(output.getvalue())
                self.assertEqual(result["phase"], phase)
                self.assertEqual("validation" in result, phase == "verified")
                self.assertNotIn("initial_sha256", output.getvalue())
                self.assertNotIn("trajectory_sha256", output.getvalue())
        self.assertEqual(f.requests, list(range(len(f.parts))))


if __name__ == "__main__":
    sys.addaudithook(offline)
    unittest.main()
