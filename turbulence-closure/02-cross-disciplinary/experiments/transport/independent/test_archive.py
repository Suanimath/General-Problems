"""Synthetic, full-length ledger fixtures with closed-form score predictions."""
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from audit import audit
from audit_ledger import GROUPS, workload
from audit_stats import exact, intervals


def save(path, records):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seal(folder):
    files = {s: sha(folder/s) for s in ("run.json", "tracks.csv", "times.csv", "setup.csv")}
    (folder/"complete.json").write_text(json.dumps(dict(data=files)))
    (folder/"statistics.sha256").write_text(sha(folder/"statistics.npz")+"  statistics.npz\n")


def fixture(root, case, too_slow=False, empty=False):
    folder = root/case.name
    lock = root/"locked"/(case.name+".json")
    folder.mkdir()
    lock.parent.mkdir(exist_ok=True)
    kf = case.src == "kf"
    N, n = case.count, case.n
    controls = ["ngm6", "jh", "band"]
    tags = ["strip", *controls]
    p = dict(method="line", k=8, cap=.15, folded=True, every=4, guard=True, scheme="wide4")
    jobs = [dict(tag="strip", src=case.src, main=p,
                 early=dict(p, k=16, cap=.08) if kf else None, baseline=None)]
    for tag in controls:
        old = dict(tag=tag, model=tag, k=48, family="cn", pulse=0, jh_gain=1.)
        jobs.append(dict(tag=tag, src=case.src, main=None, early=None, baseline=old))
    cfg = dict(primary="strip", jobs=jobs, group=asdict(case), seed=2026122611,
               detail=["strip"], comparators=controls)
    lock.write_text(json.dumps(cfg))
    ids = [dict(trajectory=i, input=sha(lock)+str(i)) for i in case.ids]
    period = .25 if not kf else 570*(2*math.pi/256)*.5/7
    spec = dict(ids=ids, config=cfg, step_duration=period, seed=cfg["seed"],
                code={"locked/"+lock.name: sha(lock)})
    (folder/"run.json").write_text(json.dumps(spec))
    available = np.ones(N, bool)
    if not kf:
        available[4] = False
    save(folder/"reference.csv", [dict(trajectory=i, verified=v)
                                for i, v in zip(case.ids, available)])
    stats = dict(available=available)
    tracks, times, setup = [], [], []
    failures = {}
    d = {"public": 0., "strip": .1, "ngm6": .3, "jh": .25, "band": .2}
    axis = np.arange(round(math.sqrt(2)*n/2)+1, dtype=float)
    E = ((axis>0) & (axis<=n//2)).astype(float)
    Z = E*axis**2
    for tag in ["public", *tags]:
        failed = np.zeros(N, int)
        if tag in ("ngm6", "jh"):
            failed[:7] = 49
        if empty and tag != "public":
            failed[:] = 1
        failures[tag] = failed
        keep = available & (failed == 0)
        spectrum = np.broadcast_to(np.stack([E, Z]), (N, 3, 2, len(E))).copy()*math.exp(d[tag])
        st = np.array([E.sum(), Z.sum(), (Z*axis**2).sum(), .4, 3., 1.])*math.exp(d[tag])
        moment = np.broadcast_to(st, (N, 3, 6)).copy()
        short = np.broadcast_to([d[tag], d[tag], 1.], (N, 3)).copy()
        for name, data in (("spectrum", spectrum), ("moments", moment), ("first", short)):
            data[~keep] = np.nan
            stats[tag+"_"+name] = data
        history = np.broadcast_to(st, (case.horizon+1, 6)).copy()
        if not keep.any():
            history.fill(np.nan)
        stats[tag+"_history"] = history
    np.savez_compressed(folder/"statistics.npz", **stats)

    def clock(tag, t):
        if tag != "strip":
            return 48*t
        return 8*(t+min(t, 6)) if kf else 8*t

    def transforms(tag, t, conservative):
        if tag != "strip":
            grid = (25/24)**2*math.log(25*n/16)/math.log(1.5*n)
            return clock(tag, t)*{"jh": 25, "ngm6": 95, "band": 55*grid}[tag]*N
        starts = int(t>0) + int(kf and t>6)
        calls = clock(tag, t) + 9*starts
        gates = clock(tag, t)/4 + 12*starts
        return (5*calls + (4 if conservative else (2+4/(1.5*n)))*gates)*N

    for tag in tags:
        pulse = 6 if tag == "strip" and kf else 0
        total = clock(tag, case.horizon)
        setup.append(dict(tag=tag, k=8 if tag=="strip" else 48, pulse=pulse,
                          steps=total, fft_units=transforms(tag, case.horizon, False),
                          setup_s=.2, buffer_bytes=12345))
        for f, ident in zip(failures[tag], ids):
            k = 16 if tag=="strip" and kf else 8 if tag=="strip" else 48
            tracks.append(dict(tag=tag, **ident, steps_done=f or total, failed_step=f,
                               failed_time=f*period/k if f else None, rescales=0, requests=0,
                               max_correction=0., peak=1. if not f else 1.e6, min_factor=1.))
    offset = {"extended": 0, "whole": 1000, "viscous": 2000}[case.name]
    boundaries = ([0, 3] if kf else []) + list(range(6 if kf else 0, case.horizon, 5))
    for block, left in enumerate(boundaries):
        size = (boundaries+[case.horizon])[block+1]-left
        right = left+size
        rng = np.random.default_rng(2026122611+offset+block)
        for slot, tag in enumerate(rng.permutation(tags)):
            k = (clock(tag, right)-clock(tag, left))//size
            op = lambda high: transforms(tag, right, high)-transforms(tag, left, high)
            wall = (3. if too_slow else 1.) if tag == "strip" else 2.
            extra = .01 if kf and left == 6 and tag == "strip" else 0.
            times.append(dict(tag=tag, block=block, slot=slot, start=left, frames=size,
                              batch=N, k=k, dt=period/k, wall_s=wall, device_s=wall*.9,
                              transfer_s=extra, transfer_device_s=extra*.8,
                              steps_done=clock(tag, right), failed=int((failures[tag]>0).sum()),
                              projects=0, first=left, last=right,
                              fft_units=op(False), full_charge=op(True)))
    for key, values in (("times", times), ("setup", setup), ("tracks", tracks)):
        save(folder/(key+".csv"), values)
    seal(folder)
    return folder, lock


class Audit(unittest.TestCase):
    def test_all_windows(self):
        for case in GROUPS.values():
            with self.subTest(group=case.name), TemporaryDirectory() as tmp:
                folder, lock = fixture(Path(tmp), case)
                res = audit(folder, lock, case)
                json.dumps(res, allow_nan=False)
                a = res["primary_vs"]["ngm6"]
                self.assertEqual(a["common"], case.count-7)
                self.assertEqual(a["rescued"], 7)
                self.assertEqual(a["exact_two_sided"], 1./64)
                self.assertAlmostEqual(a["low975"], .2)
                self.assertAlmostEqual(a["high975"], .2)
                self.assertAlmostEqual(a["reduction_pct"], 200/3)
                self.assertTrue(a["within"])
                self.assertEqual(res["both_registered_pass"], True if case.name=="extended" else None)
                self.assertFalse(res["primary_vs"]["band"]["meets_joint"])
                self.assertAlmostEqual(res["methods"]["strip"]["d_Z"], math.expm1(.1))
                if case.src == "case1":
                    self.assertEqual(a["added"]["common"], 11)
                    self.assertEqual(res["missing_reference"], [4])
                    self.assertEqual(res["methods"]["strip"]["successful"], 20)
                    self.assertEqual(res["methods"]["strip"]["scored"], 19)

    def test_cost_and_censoring_veto(self):
        c = GROUPS["extended"]
        for empty in (True, False):
            with TemporaryDirectory() as tmp:
                folder, lock = fixture(Path(tmp), c, too_slow=not empty, empty=empty)
                res = audit(folder, lock, c)
                self.assertFalse(res["both_registered_pass"])
                v = res["primary_vs"]["ngm6"]
                if empty:
                    self.assertIsNone(v["gained"])
                    self.assertEqual(v["common"], 0)
                else:
                    self.assertFalse(v["within"])

    def test_seal_and_nonfinite(self):
        c = GROUPS["whole"]
        with TemporaryDirectory() as tmp:
            folder, lock = fixture(Path(tmp), c)
            p = folder/"times.csv"
            with p.open() as fh:
                table = list(csv.DictReader(fh))
            table[0]["fft_units"] = "nan"
            save(p, table)
            with self.assertRaisesRegex(ValueError, "broken seal"):
                audit(folder, lock, c)
            seal(folder)
            with self.assertRaisesRegex(ValueError, "fft_units"):
                audit(folder, lock, c)

    def test_ordered_holes_and_small_exact_test(self):
        a = (np.arange(20)<5).astype(float)
        self.assertEqual(intervals(a, np.ones(20, bool), 4)[:2], (0., .6))
        self.assertEqual(exact(0, 0), 1.)
        self.assertEqual(exact(1, 3), .625)
        self.assertEqual(exact(6, 0), .03125)

    def test_ramp_and_unequal_members(self):
        c = GROUPS["extended"]
        with TemporaryDirectory() as tmp:
            folder, lock = fixture(Path(tmp), c)
            path = folder/"statistics.npz"
            with np.load(path) as p:
                data = dict(p)
            # Independent, linear-in-time multiplier for every member. The
            # trapezoid rule is exact at the three interval midpoints.
            ramp = np.linspace(.02, .12, c.count)
            factor = 1.+ramp[:, None]*np.array([.5, .25, .75])
            data["strip_spectrum"] *= factor[:, :, None, None]
            data["strip_moments"][:, :, :3] *= factor[:, :, None]
            x = (np.arange(1+c.horizon)-c.burn)/(c.horizon-c.burn)
            data["strip_history"][:, :3] *= (1.+ramp.mean()*x[:, None])
            np.savez_compressed(path, **data)
            seal(folder)
            s = audit(folder, lock, c)["methods"]["strip"]
            self.assertAlmostEqual(s["log_E"], .1+np.log1p(.5*ramp).mean())
            self.assertAlmostEqual(s["energy_drift_abs"], math.exp(.1)*ramp.mean()/2)
            data["strip_history"][c.burn+3, 0] += 1.
            np.savez_compressed(path, **data)
            seal(folder)
            with self.assertRaisesRegex(ValueError, "history"):
                audit(folder, lock, c)

    def test_failure_after_switch(self):
        c = GROUPS["whole"]
        with TemporaryDirectory() as tmp:
            folder, lock = fixture(Path(tmp), c)
            path = folder/"statistics.npz"
            with np.load(path) as p:
                data = dict(p)
            for kind in ("spectrum", "moments", "first"):
                data["strip_"+kind][0] = np.nan
            np.savez_compressed(path, **data)
            with (folder/"tracks.csv").open() as fh:
                tracks = list(csv.DictReader(fh))
            with (folder/"times.csv").open() as fh:
                times = list(csv.DictReader(fh))
            tracks[0].update(failed_step=100, steps_done=100, failed_time=6.5*c.interval)
            for r in times:
                if r["tag"] == "strip" and int(r["start"]) >= 6:
                    r["failed"] = 1
            save(folder/"tracks.csv", tracks)
            save(folder/"times.csv", times)
            seal(folder)
            out = audit(folder, lock, c)
            self.assertEqual(out["methods"]["strip"]["failed"], 1)
            self.assertEqual(out["primary_vs"]["ngm6"]["rescued"], 6)
            tracks[0]["failed_time"] = 100*c.interval/16
            save(folder/"tracks.csv", tracks)
            seal(folder)
            with self.assertRaisesRegex(ValueError, "failure clock"):
                audit(folder, lock, c)

    def test_stage_and_gate_work(self):
        p = dict(k=8, scheme="rk4", method="ring", folded=False, every=1)
        job = dict(main=p, baseline=None, early=None, tag="x", src="kf")
        expected = 8*4*9*(100/96)**2*math.log(100)/math.log(96)
        self.assertAlmostEqual(workload(job, 64, 0, 1)[0], expected)
        p.update(scheme="if4", method="ngm6")
        self.assertEqual(workload(job, 64, 0, 1)[0], 17*19)
        self.assertEqual(workload(job, 64, 6, 1)[0], 8*19)


if __name__ == "__main__":
    unittest.main()

