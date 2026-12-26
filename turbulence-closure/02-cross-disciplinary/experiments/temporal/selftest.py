"""Synthetic clocks, censoring and integrity failures. Never open real archives."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from analyze import run, replay
from seal import Case, H, HERE, digest, seal, locked
from observations import whole_member
from series import errors, features, interval, noise


def emit(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    if file.suffix == ".csv":
        with file.open("w", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    else:
        file.write_text(json.dumps(data))


def fixture(c):
    dst = c.folder
    cache = c.root/"scratch"/c.key
    cache.mkdir(parents=True)
    primary = {"reserve": "lean", "transport": "strip", "match": "micro",
               "deviator": "vector", "alternating": "color", "halo":"halo",
               "cascade":"ladder", "li50":"ladder"}[c.stage]
    base = "li" if c.match else "jh"
    jobs = [primary, base]
    cfg = dict(group=c.group, primary=primary, jobs=[dict(tag=m) for m in jobs])
    lock = c.root/c.stage/"locked"/(c.name+".json")
    emit(lock, cfg)
    ids = [dict(trajectory=i, raw=f"{i:064x}", input=f"{i+100:064x}") for i in c.ids]
    header = dict(config=cfg, input="c"*64, source="a"*64, code={"lock": digest(lock)},
                  step_duration=H, ids=ids)
    emit(dst/"run.json", header)
    emit(dst/"setup.csv", [dict(tag=m) for m in jobs])
    refs = [dict(trajectory=i, sha=f"{i+200:064x}") for i in c.ids]
    emit(dst/"reference.csv", refs)
    nt, burn = c.group["horizon"], c.group["burn"]
    t, j = np.arange(nt+1)[:, None], np.arange(len(ids))[None, :]
    sp = np.zeros((nt+1, len(ids), 2, 46))
    sp[:, :, 0, 1] = 2+.14*np.sin(.17*t+j)
    sp[:, :, 0, 20] = .02+.003*np.cos(.23*t-.71*j)
    sp[:, :, 1] = sp[:, :, 0]*np.arange(46)**2
    st = np.ones((nt+1, len(ids), 6))
    st[:, :, :2] = sp.sum(axis=3)
    if c.match:
        p = cache/"reference_inputs.npz"
        np.savez_compressed(p, shells=sp, moments=st)
        (dst/"reference_inputs.sha256").write_text(digest(p)+"  reference_inputs.npz\n")
    if c.name == "extended":
        observed = {}
        (cache/"observed").mkdir()
        for i, r in enumerate(refs):
            p = cache/"observed"/f"{c.ids[i]:02d}.npz"
            np.savez_compressed(p, spectrum=sp[:, i], moments=st[:, i])
            emit(p.with_suffix(".json"), dict(row=r, file=digest(p)))
            observed[str(c.ids[i])] = r
        emit(dst/"observations.json", observed)
    stats, tracks, effective, times, scores = {}, [], [], [], []
    half = (nt+burn)//2

    def reduce(a):
        windows = (a[burn:], a[burn:half+1], a[half:])
        return np.stack([((v[:-1]+v[1:])/2).mean(axis=0) for v in windows], axis=1)

    for m in ["public", *jobs]:
        factor = {"public": 1., primary: .97, base: 1.15}[m]
        s, q = sp*factor, st*factor
        s[0], q[0] = sp[0], st[0]
        valid = np.ones((nt+1, len(ids)), dtype=bool)
        clock = lambda f: (285*f+1)//2 if m == "li" else 56*f
        if m == base:
            valid[23:, 0] = False
            s[~valid] = q[~valid] = np.nan
            if c.match:
                s[37, 1] *= 200
                q[37, 1] *= 200
        over = valid & ((q[:, :, :2]/st[0, :, :2]) > 100).any(axis=2)
        ok = valid[-1] & ~over.any(axis=0)
        for i, r in enumerate(ids):
            scores.append(dict(tag=m, trajectory=r["trajectory"], success=ok[i],
                log_E=abs(np.log(factor))/4 if ok[i] else None))
            if m == "public":
                continue
            fail = 0 if valid[-1, i] else clock(23)
            over_t = 37 if over[:, i].any() else 0
            tracks.append(dict(tag=m, failed_step=fail, **r))
            effective.append(dict(tag=m, first_over=over_t, failed_step=fail or clock(over_t), **r))
        for name, a in (("spectrum", s), ("moments", q)):
            b = reduce(a)
            b[~ok] = np.nan
            stats[m+"_"+name] = b
        stats[m+"_history"] = q[:, ok].mean(axis=1)
        if m == "public":
            continue
        step = 10 if c.match else 5
        starts = (0, *range(6, nt, step)) if c.match else (0, 3, *range(6, nt, step))
        for b, (start, end) in enumerate(zip(starts, (*starts[1:], nt))):
            sl = slice(start+1, end+1)
            f = cache/f"{m}-{b:03d}.npz"
            np.savez_compressed(f, shells=s[sl], moments=q[sl], alive=valid[sl], over=over[sl])
            times.append(dict(tag=m, block=b, start=start, frames=end-start, batch=len(ids), k=56,
                              steps_done=clock(end), first=start, last=end, reduced=digest(f)))
    emit(dst/"times.csv", times)
    emit(dst/"tracks.csv", tracks)
    if c.match:
        emit(dst/"effective.csv", effective)
    emit(dst/"scores.csv", scores)
    emit(dst/"decision.csv", [dict(tag=primary, base=base, common=ok.sum(),
                                   candidate_failed=0, base_failed=(~ok).sum())])
    np.savez_compressed(dst/"statistics.npz", **stats)
    (dst/"statistics.sha256").write_text(digest(dst/"statistics.npz")+"  statistics.npz\n")
    emit(dst/"complete.json", dict(data={f: digest(dst/f) for f in
         ("times.csv", "tracks.csv", "setup.csv", "run.json")}))
    return cache


class TemporalTests(unittest.TestCase):
    def test_features(self):
        for size in (81, 200, 401):
            a = np.broadcast_to(np.arange(size)[None, :, None], (3, size, 4))
            x = features(a)
            np.testing.assert_allclose(x["drift"], (size-1)/2)
            np.testing.assert_allclose(errors(features(a+2), x), 0., atol=1e-13)
            diff = errors(features(a*2), x)
            np.testing.assert_allclose(diff[:, 1], 0., atol=1e-13)
            np.testing.assert_allclose(diff[:, 2], 1.)
            np.testing.assert_allclose(noise(x), 0.)
            self.assertTrue(np.isnan(interval(diff[:1])).all())
            np.testing.assert_allclose(interval(diff)[:, :, :], np.stack((diff[0], diff[0])))
            self.assertTrue((features(a*0)["V"] == 0).all())
            with self.assertRaises(ValueError):
                errors(x, features(a*0))
        wave = np.random.default_rng(42).normal(size=(1, 201, 4))
        gap = errors(features(wave[:, np.roll(np.arange(201), 37)]), features(wave))
        self.assertLess(gap[0, 0].max(), 1e-13)
        self.assertGreater(gap[0, 1].min(), 0.)

    def test_spectral_scaling(self):
        x, y = np.indices((256, 256))*np.pi/128
        b = np.sin(4*y)+.4*np.sin(12*x-16*y)+np.sin(38*x)
        s, m = whole_member(b[None])
        for k, amp in ((4, 1.), (20, .4)):
            z = .25*amp**2*np.exp(-2*(4*np.pi/64)**2*k**2/24)
            np.testing.assert_allclose(s[0, :, k], [z/k**2, z], rtol=1e-12)
        np.testing.assert_allclose(s[0].sum(axis=-1), m[0, :2])

    def test_ledger(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root = Path(folder)
            a, b = Case("match/reserve", root), Case("reserve/reserve", root)
            with self.assertRaises(FileNotFoundError):
                run(a, root, root)
            left, right = fixture(a), fixture(b)
            with self.assertRaises(FileNotFoundError):
                seal(b)
            audit = root/"match-audit.json"
            files = {f: digest(a.folder/f) for f in ("statistics.npz", "scores.csv", "decision.csv")}
            stamp = dict(primary="micro", group=a.name, mismatches=0, checked_files=files,
                provenance=dict(lock=digest(root/"match"/"locked"/"reserve.json"),
                                seal=digest(a.folder/"complete.json"),
                                reference=digest(left/"reference_inputs.npz")))
            emit(audit, {**stamp, "status": "history_pending"})
            with self.assertRaises(ValueError):
                seal(a, audit)
            emit(audit, {**stamp, "status": "ok"})
            seal(a, audit)
            seal(b)
            with self.assertRaises(ValueError):
                run(b, root, right)
            run(b, root, right, left)
            replay(b)
            for key in ("deviator/reserve", "alternating/reserve", "halo/reserve"):
                study = Case(key, root)
                samples = fixture(study)
                seal(study)
                run(study, root, samples, left)
                replay(study)
            run(a, root, left)
            replay(a)
            with np.load(a.output/"summary"/"tracks.npz", allow_pickle=False) as d:
                self.assertEqual(int(d["ok"][-1].sum()), 28)
                for key in ("full", "even"):
                    q = d[key+"_loss"]
                    np.testing.assert_allclose(q[1, :, 2], .03, atol=1e-13)
                    np.testing.assert_allclose(q[2, 2:, 2], .15, atol=1e-13)
                    np.testing.assert_allclose(q[1, :, 1], 0., atol=1e-12)
                    self.assertTrue(np.isnan(q[2, :2]).all())
            with (a.folder/"scores.csv").open("a") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                locked(a)
            with self.assertRaises(ValueError):
                locked(b)

    def test_fifty(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root = Path(folder)
            a, b = Case("li50/next50", root), Case("cascade/next50", root)
            left, right = fixture(a), fixture(b)
            self.assertEqual(b.peer, a)
            self.assertEqual(a.group["split"], "train")
            self.assertEqual(a.group["count"], 50)
            self.assertEqual(a.group["bits"], 32)
            with self.assertRaises(FileNotFoundError):
                seal(b)
            seal(a)
            seal(b)
            run(a, root, left)
            run(b, root, right, left)
            replay(a)
            replay(b)
            with np.load(a.output/"summary"/"tracks.npz", allow_pickle=False) as d:
                self.assertEqual(int(d["ok"][-1].sum()), 48)
            with (a.folder/"scores.csv").open("a") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                locked(b)

    def test_hash_gate(self):
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            root = Path(folder)
            c = Case("transport/extended", root)
            d = fixture(c)
            audit = root/"inspection.json"
            stamp = dict(group=c.name, primary="strip", checked_output_tables=True,
                         hashes=dict(lock=digest(root/c.stage/"locked"/(c.name+".json")),
                                     seal=digest(c.folder/"complete.json"),
                                     statistics=digest(c.folder/"statistics.npz")))
            emit(audit, {**stamp, "checked_output_tables": False})
            with self.assertRaises(ValueError):
                seal(c, audit)
            emit(audit, stamp)
            seal(c, audit)
            block = d/"strip-000.npz"
            old = block.read_bytes()
            block.write_bytes(old+b"x")
            with self.assertRaisesRegex(ValueError, "wrong cache"):
                run(c, root, d)
            block.write_bytes(old)
            run(c, root, d)
            replay(c)
            (c.folder/"setup.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "forecast seal"):
                locked(c)
            (c.output/"summary"/"means.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed summary"):
                replay(c)


if __name__ == "__main__":
    unittest.main()
