"""Synthetic tests only. No source loader, real archive, simulation, or GPU."""
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from reserve_checks import CASE, HERE, SEED, Window, archive, array_id, digest, np
from reserve_fields import Physical, reduce
from reserve_audit import compare, recompute, registration


def save(p, items):
    with p.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def reseal(folder):
    names = ("run.json", "times.csv", "tracks.csv", "setup.csv")
    (folder/"complete.json").write_text(json.dumps(dict(
        data={name: digest(folder/name) for name in names}, resumed=False)))


def fake(root, distort=False):
    """A short prefix, restart, two regular blocks incl. a remainder and five methods."""
    case = Window("reserve", "kf", "train", 32, 0, 12, 13, 3)
    side = 64
    out = root/"results"/case.name
    cache = root/"reduced"
    lock = root/"reserve"/"locked"/"reserve.json"
    for folder in (out, cache, lock.parent, root/"transport"):
        folder.mkdir(parents=True)
    shared = root/"transport"/"check.py"
    shared.write_text("pass\n")
    rng = np.random.default_rng(103)
    nr = case.count
    grid = Physical(case.n)
    raw = rng.normal(size=(nr, case.horizon+1, side, side)).astype("<f4")
    initial = np.stack([grid.fingerprint_input(x[0]) for x in raw])
    one = np.stack([grid.fingerprint_input(x[1]) for x in raw])
    initial_id = [array_id(x[0]) for x in raw]
    ids = [dict(trajectory=i, raw=initial_id[i], input=array_id(initial[i])) for i in case.ids]
    seal = dict(initial_sha256=initial_id, trajectory_sha256=[array_id(x) for x in raw],
                npy_sha256=array_id(raw), repeated_initial_pairs=[])
    methods = ["strip", "twin", "ngm6", "jh", "empty"]
    specs = []
    for m in methods:
        main = dict(method="line", scheme="wide4", folded=True, every=4, guard=True, k=8, cap=.1)
        if m in ("strip", "twin"):
            job = dict(tag=m, src=case.src, main=main, early=dict(main, k=16, cap=.19), baseline=None)
        else:
            p = dict(tag=m, family="cn", k=48, pulse=0, model="visible" if m == "empty" else m,
                     jh_gain=1.)
            job = dict(tag=m, src=case.src, main=None, early=None, baseline=p)
        specs.append(job)
    cfg = dict(group=asdict(case), seed=SEED, jobs=specs, primary="strip",
               comparators=["ngm6", "jh"], detail=["strip", "twin"])
    lock.write_text(json.dumps(cfg))
    run = dict(ids=ids, source=seal["npy_sha256"], input=array_id(initial), config=cfg,
               seed=SEED, step_duration=570*(2*np.pi/256)*.5/7,
               code={"../reserve/locked/reserve.json": digest(lock), "check.py": digest(shared)})
    (out/"run.json").write_text(json.dumps(run))
    early = {"strip", "twin"}

    def steps(t, m):
        return (8*(t+min(t, 6))) if m in early else 48*t

    def work(t, m, conservative=False):
        size = steps(t, m)
        if m in early:
            starts = int(t > 0)+int(t > 6)
            calls = size+9*starts
            refresh = size//4+12*starts
            return nr*(5*calls+refresh*(4 if conservative else 2+4/48))
        return nr*size*(95 if m == "ngm6" else 25)

    f = {m: np.zeros(nr, dtype=int) for m in methods}
    f["empty"][:] = 1
    f["twin"][[0, 6]] = [97, 1]
    for m in ("ngm6", "jh"):
        f[m][:7] = [1, 48, 49, 139, 288, 289, 624]
    scale = dict(strip=.985, twin=.985, ngm6=.75, jh=1.25, empty=1.)
    raw_fields = grid.project(raw.reshape(-1, side, side))
    sp, st = grid.sample(raw_fields)
    sp = sp.reshape(nr, case.horizon+1, 2, -1).swapaxes(0, 1)
    st = st.reshape(nr, case.horizon+1, 6).swapaxes(0, 1)
    generated = {}
    for tag, eta in (("strip", .08), ("ngm6", .31), ("jh", -.17)):
        if not distort:
            generated[tag] = sp, st
            continue
        # A time-varying spectral tilt makes amplitude-invariant diagnostics
        # nondegenerate while preserving the closed-form first-frame error.
        field = raw_fields.reshape(nr, -1, case.n-1, case.n-1).copy()
        t = np.linspace(0., eta, case.horizon-1)
        field[:, 2:] *= np.exp(-t[:, None, None]*grid.q/grid.k**2)
        sh, mo = grid.sample(field.reshape(raw_fields.shape))
        generated[tag] = (sh.reshape(nr, case.horizon+1, 2, -1).swapaxes(0, 1),
                          mo.reshape(nr, case.horizon+1, 6).swapaxes(0, 1))
    generated.update(twin=generated["strip"], empty=(sp, st))
    setup, times, tracks = [], [], {}
    previous = {m: run["input"] for m in methods}
    for m in methods:
        setup.append(dict(tag=m, k=8 if m in early else 48, pulse=6 if m in early else 0,
                          setup_s=.05, buffer_bytes=8192, steps=steps(13, m), fft_units=work(13, m)))
    for b, (t, size) in enumerate(case.blocks()):
        end = t+size
        for slot, m in enumerate(np.random.default_rng(2026125611+b).permutation(methods)):
            factor = scale[m]
            sp, st = generated[m]
            p = sp[t+1:end+1]*factor**2
            q = st[t+1:end+1].copy()
            q[:, :, :3] *= factor**2
            q[:, :, 5] *= factor
            alive = np.array([(f[m] == 0) | (steps(t+i+1, m) < f[m]) for i in range(size)])
            p[~alive], q[~alive] = np.nan, np.nan
            current = np.where(alive[-1], 0, f[m])
            done = np.where(current, current, steps(end, m))
            o = np.zeros((nr, 24))
            o[:, 4], o[:, 5], o[:, 6] = done, current, 1.
            o[:, 8] = 1.
            if m in early:
                use = (done >= 5)
                o[use, 7], o[use, 8], o[use, 19], o[use, 20] = 1., .95, 1., .05
            checks = np.zeros((size, 4))
            checks[alive.any(axis=1), 2] = .75
            payload = dict(shells=p, moments=q, monitor=o, alive=alive, checks=checks)
            if b == 0:
                yy = one*factor
                yy[~alive[0]] = 0.
                payload.update(one=yy)
            path = cache/f"{m}-{b:03}.npz"
            np.savez(path, **payload)
            block_hash = digest(path)
            rate = (steps(end, m)-steps(t, m))//size
            transfer = .05 if t == 6 and m in early else 0.
            wall = (1. if m in early else 2.)+transfer
            times.append(dict(tag=m, slot=slot, block=b, start=t, frames=size,
                              steps_done=steps(end, m), failed=int((~alive[-1]).sum()),
                              batch=nr, projects=int(o[:, 7].sum()), k=rate, dt=case.interval/rate,
                              wall_s=wall, device_s=.9*wall, transfer_s=transfer, transfer_device_s=transfer,
                              fft_units=work(end, m)-work(t, m),
                              full_charge=work(end, m, True)-work(t, m, True),
                              first=previous[m], last=block_hash, forecast=block_hash, reduced=block_hash,
                              spectrum_check=0., moments_check=0., peak_sample=checks[:, 2].max(), hermitian=0.))
            previous[m] = block_hash
            if end != case.horizon:
                continue
            tracks[m] = []
            for i, v in enumerate(o):
                fail = int(f[m][i])
                elapsed = ((min(fail, 96)/16+max(fail-96, 0)/8)
                           if m in early else fail/48)
                tracks[m].append(dict(tag=m, **ids[i], failed_step=fail, steps_done=int(done[i]),
                    failed_time=elapsed*case.interval if fail else None, peak=v[6], rescales=int(v[7]),
                    min_factor=v[8], capped=0, gap=0., attempts=None, largest_excess=None,
                    requests=int(v[19]) if m in early else None, max_correction=v[20] if m in early else None))
    save(out/"setup.csv", setup)
    save(out/"times.csv", times)
    save(out/"tracks.csv", [r for m in methods for r in tracks[m]])
    reseal(out)
    return case, out, lock, cache, raw, seal


class TestReserve(unittest.TestCase):
    def test_calendar(self):
        blocks = CASE.chunks()
        self.assertEqual(len(blocks), 101)
        self.assertEqual(blocks[:3], [(0, 3), (3, 3), (6, 5)])
        self.assertEqual(blocks[-1], (496, 3))
        self.assertEqual(CASE.ids, list(range(30)))

    def test_orientation_and_physical(self):
        g = Physical(64)
        x, y = np.indices((256, 256))*(np.pi/128)
        q = 5**2+8**2
        raw = (2+np.cos(5*x+8*y+.41)+np.cos(32*x)+np.sin(32*y))[None]
        z = g.project(raw)
        amp = math.exp(-q*(2*math.pi/64)**2/6)
        np.testing.assert_allclose(z[0, g.k-1+8, g.k-1+5], amp*np.exp(.41j)/2, atol=1.e-14)
        s, m = g.sample(z)
        self.assertAlmostEqual(s[0, 1, round(math.sqrt(q))], amp**2/4)
        np.testing.assert_allclose(m[0, :5], [amp**2/(4*q), amp**2/4, q*amp**2/4, 0., 1.5],
                                   rtol=2.e-13, atol=1.e-15)
        self.assertLess(np.max(abs(z-g.complete(g.fingerprint_input(raw[0])[None]))), 1.e-14)

    def test_member_mask_cannot_break_ties(self):
        g = Physical(32)
        c = Window("reserve", "kf", "train", 32, 0, 9, 499, 99)
        rng = np.random.default_rng(17)
        s = rng.random((500, 9, 2, g.count))
        m = rng.random((500, 9, 6))
        y = g.project(rng.normal(size=(9, 64, 64)))
        a = reduce(c, g, s, m, y*.9, y, np.zeros(9, bool))
        b = reduce(c, g, s, m, y*.9, y, np.arange(9) < 7)
        for key in ("spectrum", "moments", "first"):
            np.testing.assert_array_equal(a[key][7:], b[key][7:])

    def test_full_synthetic(self):
        with TemporaryDirectory(dir=HERE) as where:
            c, out, lock, cache, raw, info = fake(Path(where))
            header, cfg, jobs, cost, failed, tracks, times, _ = archive(out, lock, c)
            report, tables, data = recompute(c, out, cache, header, cfg, jobs, cost,
                                             failed, tracks, times, enumerate(raw), info, 64)
            self.assertTrue(report["both_registered_pass"])
            self.assertEqual(report["blocks"], 20)
            for m in ("ngm6", "jh"):
                pair = report["primary_vs"][m]
                self.assertEqual(pair["common"], 5)
                self.assertEqual(pair["exact_two_sided"], 1/64)
                self.assertTrue(pair["within"])
            self.assertEqual(report["methods"]["empty"]["scored"], 0)
            self.assertIsNone(report["primary_vs"]["empty"]["gained"])
            self.assertEqual(report["methods"]["strip"]["projects"], 12)
            self.assertAlmostEqual(report["methods"]["strip"]["omega1"], .015, places=13)
            self.assertAlmostEqual(report["methods"]["strip"]["log_E"], -2*math.log(.985))
            self.assertAlmostEqual(report["methods"]["jh"]["d_Z"], .5625)
            tie = next(v for v in tables["pairs"] if v["tag"] == "strip" and
                       v["base"] == "twin" and v["metric"] == "flatness_abs")
            self.assertEqual(tie["ties"], 10)
            for tag, records in tables.items():
                if tag == "reference":
                    records = [dict(**r, max_field=0., max_shell=0., max_moment=0.) for r in records]
                save(out/(tag+".csv"), records)
            q = out/"statistics.npz"
            np.savez(q, available=np.ones(c.count, bool), **{
                k+"_"+name: arr for k, group in data.items() for name, arr in group.items()})
            (out/"statistics.sha256").write_text(digest(q)+"  statistics.npz\n")
            self.assertEqual(compare(out, c, data, tables)["mismatches"], 0)
            with patch("reserve_audit.CASE", c), patch("reserve_audit.opened",
                      return_value=(enumerate(raw), info)), patch("reserve_audit.recompute",
                      wraps=lambda *args: recompute(*args[:-1], 64)):
                from reserve_audit import audit
                result = audit(None, None, out, lock, cache, digest(lock))
                self.assertEqual(result["status"], "ok")
                self.assertGreater(result["tiny_pair_denominators"], 0)
                json.dumps(result, allow_nan=False, default=lambda v: v.item())
            tie["ties"] -= 1
            self.assertEqual(compare(out, c, data, tables)["mismatches"], 1)
            report["primary_vs"]["jh"]["within"] = False
            self.assertFalse(registration(report["primary_vs"]))

    def test_semantic_tampering(self):
        from reserve_checks import rows
        with TemporaryDirectory(dir=HERE) as where:
            c, out, lock, cache, raw, info = fake(Path(where))
            p = out/"times.csv"
            clocks = rows(p)
            clocks[0]["slot"] = "2"
            save(p, clocks)
            reseal(out)
            with self.assertRaisesRegex(ValueError, "time order"):
                archive(out, lock, c)
            clocks[0]["slot"] = "0"
            block = cache/"twin-002.npz"
            with np.load(block, allow_pickle=False) as z:
                arr = {k: z[k] for k in z.files}
            # Member 0 failed on step 97, right after the six-frame prefix.
            self.assertFalse(arr["alive"][0, 0])
            arr["alive"][0, 0] = True
            np.savez(block, **arr)
            row = next(r for r in clocks if r["tag"] == "twin" and r["block"] == "2")
            row["reduced"] = digest(block)
            save(p, clocks)
            reseal(out)
            spec, cfg, jobs, cost, failed, tracks, times, _ = archive(out, lock, c)
            with self.assertRaisesRegex(ValueError, "failure censoring"):
                recompute(c, out, cache, spec, cfg, jobs, cost, failed, tracks, times,
                          enumerate(raw), info, 64, reps=256)

    def test_reject_changes(self):
        with TemporaryDirectory(dir=HERE) as where:
            c, out, lock, cache, raw, info = fake(Path(where))
            p = out/"times.csv"
            original = p.read_text()
            p.write_text(original+"\n")
            with self.assertRaisesRegex(ValueError, "forecast checksum"):
                archive(out, lock, c)
            p.write_text(original)
            from reserve_checks import rows
            values = rows(out/"tracks.csv")
            item = next(v for v in values if v["tag"] == "twin" and v["failed_step"] == "97")
            item["failed_time"] = str(c.interval*97/16)
            save(out/"tracks.csv", values)
            reseal(out)
            with self.assertRaisesRegex(ValueError, "failure clock"):
                archive(out, lock, c)
            item["failed_time"] = str(c.interval*(6+1/8))
            save(out/"tracks.csv", values)
            reseal(out)
            header, cfg, jobs, cost, failed, tracks, times, _ = archive(out, lock, c)
            block = cache/"strip-000.npz"
            block.write_bytes(block.read_bytes()+b"!")
            with self.assertRaisesRegex(ValueError, "prediction hash mismatch"):
                recompute(c, out, cache, header, cfg, jobs, cost, failed,
                          tracks, times, enumerate(raw), info, 64, reps=256)


if __name__ == "__main__":
    unittest.main()
