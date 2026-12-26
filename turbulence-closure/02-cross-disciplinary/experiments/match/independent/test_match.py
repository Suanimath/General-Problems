"""Tiny synthetic match archives. No solver, GPU, real scores or observations."""
from __future__ import annotations

import csv
from dataclasses import asdict, replace
from contextlib import redirect_stdout
from io import StringIO
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from match_ledger import (CASES, COMPARATORS, DETAIL, HERE, LI_DT, LI_SHA, MAC, PRICE, ROSTER,
                          SEED, advances, array_id, charge, digest, inspect, ledger, np, rows,
                          schedule)
from match_fields import canonical
from audit_match import effective, inspect_results, main as audit_main, recompute


def write_csv(path, records):
    with path.open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=records[0].keys())
        table.writeheader()
        table.writerows(records)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, allow_nan=False, default=lambda x: x.item()))


def roster():
    li = dict(tag="li", pulse=0, k=142.5, src="kf", family="interpolation", main=None)
    jobs = {"li": li}
    for tag in ROSTER[1:]:
        if tag in ("small", "micro", "micro_free"):
            layer = tag != "small"
            p = dict(method="line" if layer else "jh", k=56 if layer else 64, cap=.145,
                     guard=tag != "micro_free", rate=1., A=2., every=4 if layer else 1,
                     mapping="clock", scheme="wide4", angular=False, folded=layer)
            jobs[tag] = dict(tag=tag, src="kf", main=p, early=dict(p, k=2*p["k"],cap=.088),
                             baseline=None)
        else:
            j = dict(tag=tag, model="ngm6" if tag == "ngm6" else "jh",
                     family="sweep" if tag == "two_head" else "cn",
                     k=48, pulse=6 if tag == "two_head" else 0)
            jobs[tag] = dict(tag=tag, src="kf", main=None, early=None, baseline=j)
    return jobs


def make_contract(root, case, jobs, header):
    """Frozen development logs with an intentional request on the best raw loss."""
    tune = root/"tuning"
    tune.mkdir(parents=True)
    expected = [f"micro{x}_{y}" for x in (145, 165, 185) for y in (50, 100, 150, 200)]
    expected += [f"small{x}_{y}" for x in (145, 180) for y in (112, 135, 150, 163, 200, 250)]
    np.random.default_rng(SEED+1).shuffle(expected)
    windows, selection, batch, designs = [], [], [], []
    for tag in expected:
        fam = "micro" if tag.startswith("micro") else "small"
        x, y = map(float, tag[len(fam):].split("_"))
        p = dict(jobs[fam]["main"], cap=x/1000)
        p["A" if fam == "small" else "rate"] = y/100
        designs.append(dict(jobs[fam], tag=tag, main=p, early=dict(p, k=2*p["k"], cap=.088)))
        units = 8*sum(charge(designs[-1], 64, t, n)[0] for t, n in ((0, 6), (6, 138)))
        count = int(tag == "micro145_50")
        value = 0.01 if count else .1 if tag in ("micro145_100", "small145_200") else .5
        failed = int(tag == "small145_250")
        batch.append(dict(tag=tag, failed=failed, requests=count, wall_s=1., device_s=.9,
                          setup_s=.2, units=units))
        selection.append(dict(tag=tag, complete=not failed, triggers=count,
                              criterion=value if not failed else None, units=units))
        windows += [dict(tag=tag, origin=q, log_E=value, d_E=value, d_Z=value, drop_pool=value)
                    for q in (0, 40, 90, 140, 190, 240, 300, 355)[:8-failed]]
    write_csv(tune/"selection.csv", selection)
    write_csv(tune/"batches.csv", batch)
    write_csv(tune/"windows.csv", windows)
    write_json(tune/"choice.json", dict(winners=dict(micro="micro145_100",small="small145_200"),
               budget=dict(wall_s=24., device_s=21.6, setup_s=4.8,
                           units=sum(r["units"] for r in batch))))
    write_json(root.parent/"reserve"/"locked"/"reserve.json", dict(jobs=list(jobs.values())[4:]))
    write_json(root.parent/"learned"/"tensors.json", [])
    fit = root.parent/"transport"/"fit"
    fit.mkdir(parents=True)
    write_csv(fit/"calibration_cost.csv", [dict(src="kf", n=64, units=42., total_s=8.)])
    for f in ("competition_set.py", "grade.py", "rules.py", "records.py", "run.py", "bridge.py",
              "tune.py", "backend.py", "REGISTER.md", "TUNE.md", "../learned/checkpoint.py",
              "../learned/li.py", "../reserve/panel.py"):
        (root/f).write_text("fixture")
    write_json(tune/"plan.json", dict(input="a"*64, jobs=designs, code={
        k: digest(root/"tune.py") for k in ("tune.py", "rules.py", "TUNE.md", "panel.py")}))
    count = math.ceil(142.5*case.horizon)
    cfg = dict(group=asdict(case), seed=SEED, primary="micro", reference="li", detail=DETAIL,
               comparators=COMPARATORS, jobs=list(jobs.values()), learned_file=LI_SHA,
               learned_step=LI_DT, nominal_mac=MAC, precision=case.bits, learned_steps=count,
               mac_total=count*case.count*MAC)
    lock = root/"locked"/(case.name+".json")
    write_json(lock, cfg)
    files = {str(p.relative_to(root)): digest(p) for p in root.rglob("*") if p.is_file()}
    files.update({"../"+str(p.relative_to(root.parent)): digest(p)
                  for d in ("learned", "reserve", "transport") for p in (root.parent/d).rglob("*")
                  if p.is_file()})
    meta = dict(jax="0.10.0", bits=case.bits, backend="gpu", precision="highest",
                conv=7, fft=3, ifft=3, graph_mac=MAC, lowered="2"*64, compiled="3"*64)
    hardware = dict(precision=dict(li=f"float{case.bits}", spectral="float64"))
    header.update(config=cfg, li=meta, hardware=hardware, seed=SEED, code=files, li_sha256=LI_SHA,
                  weights=[], prepare_s=1., spectral_compile_s=.5, step_duration=case.interval)
    return lock


def observations(x):
    """Fixture builder uses a real half-plane FFT and direct multiplicity factors."""
    freq = np.rint(np.fft.fftfreq(64)*64)
    q = freq[:, None]**2 + np.arange(33)**2
    bins = np.rint(np.sqrt(q)).astype(int)
    z = abs(x)**2
    z[..., 0] *= .5
    a = np.divide(z, q, where=q > 0, out=np.zeros_like(z))
    def shells(v):
        return np.array([np.bincount(bins.ravel(), y.ravel(), minlength=46) for y in v])
    s = np.stack((shells(a), shells(z)), axis=1)
    real = np.fft.irfft2(x, norm="forward")
    u = (real**2).mean(axis=(-1, -2))
    m = np.column_stack((a.sum((1, 2)), u/2, (q*z).sum((1, 2)), 2*s[:, 1, 17:].sum(1)/u,
                         (real**4).mean(axis=(-1, -2))/u**2, abs(real).max(axis=(-1, -2))))
    return s, m


def fields(case, folder, cache, old):
    rnd = np.random.default_rng(1013)
    w = np.fft.rfft2(rnd.normal(size=(case.count, 64, 64)), norm="forward")
    w[:, 0, 0] = w[:, 32] = w[..., 32] = 0.
    w[:, :, 0] = .5*(w[:, :, 0]+w[:, -np.arange(64), 0].conj())
    ref = w[None]*(1+np.arange(case.horizon+1)[:, None, None, None]*.018)
    s, m = map(np.stack, zip(*(observations(q) for q in ref), strict=True))
    path = cache/"reference_inputs.npz"
    np.savez(path, initial=ref[0], first=ref[1], shells=s, moments=m)
    (folder/"reference_inputs.sha256").write_text(digest(path))
    ids = [dict(trajectory=i, raw=str(i+4)*64, input=array_id(v)) for i, v in enumerate(ref[0])]
    header = dict(ids=ids, input=array_id(ref[0]), source="1"*64)
    write_json(old/"run.json", dict(source=header["source"]))
    write_csv(old/"tracks.csv", [dict(tag="ngm6", **i) for i in ids])
    for d in (old, folder):
        write_csv(d/"reference.csv", [dict(trajectory=i, sha="d"*64, max_field=0.,
                   max_shell=0., max_moment=0.) for i in case.ids])
    h, end = case.burn, case.horizon
    mid = (h+end)//2
    def integrate(a):
        return np.stack([np.trapezoid(a[i:j+1], axis=0)/(j-i)
                         for i,j in ((h,end),(h,mid),(mid,end))], axis=1)
    data = dict(public_moments=integrate(m), public_history=m.mean(1))
    first = np.tile([0., 0., 1.], (case.count, 1))
    if case.split == "test":
        data.update(public_shells=integrate(s)[:, 0], public_short=first)
    else:
        data.update(public_spectrum=integrate(s), public_first=first)
    np.savez(old/"statistics.npz", **data)
    (old/"statistics.sha256").write_text(digest(old/"statistics.npz"))
    return header, ref, m[0]


def fixture(path, case):
    root, old, folder, cache = [path/p for p in ("fake/match","previous","result","cache")]
    for d in (root, old, folder, cache):
        d.mkdir(parents=True)
    header, ref, initial = fields(case, folder, cache, old)
    jobs = roster()
    lock = make_contract(root, case, jobs, header)
    write_json(folder/"run.json", header)
    timings, tracks, setup = [], [], []
    for i, job in enumerate(jobs.values()):
        tag = job["tag"]
        k, pulse = schedule(job)
        li = tag == "li"
        total = int(advances(job, case.horizon))
        base = 1.01 if tag in ("micro","micro_free") else 1.05 + .01*i
        f = np.zeros(case.count, int)
        if li:
            f[1:3] = [143, 999]  # first upper bracket, then late failure after an envelope
        if tag == "micro_free":
            f[-1] = total
        if tag in ("jh", "ngm6"):
            f[:] = 2
        y = ref.copy()
        y[1:] *= base
        if li:
            y[3, 2] *= 11.
            y[5, 0, 1, 0] += 1j*1.e-7
        units = 0.
        for b, (start, size) in enumerate(case.blocks()):
            end = start+size
            period = slice(start+1, end+1)
            steps = int(advances(job, end))
            alive = (f == 0) | (advances(job, np.arange(start+1, end+1))[:, None] < f)
            y[period][~alive] = 0.
            extra = {}
            delta = 0.
            if li:
                extra["li"] = y[period].swapaxes(0, 1).astype(
                    np.complex64 if case.bits == 32 else np.complex128)
                y[period] = extra["li"].swapaxes(0, 1)
                for col in (0, 32):
                    line = y[period, :, :, col]
                    mid = .5*(line+line[..., -np.arange(64)].conj())
                    delta = max(delta, float(abs(line-mid).max()))
                    line[:] = mid
            if not b:
                extra["one"] = y[1]
            s = np.full((size, case.count, 2, 46), np.nan)
            m = np.full((size, case.count, 6), np.nan)
            if alive.any():
                s[alive], m[alive] = observations(y[period][alive])
            masks = alive & (m[..., :2] > 100*initial[:, :2]).any(axis=2)
            o = np.zeros((case.count, 24))
            bad = np.where(f <= steps, f, 0)
            o[:, 4] = np.where(bad, bad, steps)
            o[:, 5], o[:, 6], o[:, 8] = bad, 2., 1.
            if li:
                o[:, 11] = np.where(bad, np.inf, 1.)
                o[:, 12] = delta
                o[:, 6] = np.where(bad, 1.e120, 14.)
            controls = np.zeros((size, 4))
            controls[:, 2] = abs(y[period]).max(axis=(1, 2, 3))
            p = cache/f"{tag}-{b:03}.npz"
            np.savez_compressed(p, shells=s, moments=m, checks=controls, alive=alive,
                                over=masks, monitor=o, **extra)
            normal, high = [v*case.count for v in charge(job, case.n, start, size)]
            units += normal
            rate = k*(1+(start < pulse))
            change = float(start == pulse > 0)
            wall = 1. if li else .3+.003*i
            timings.append(dict(tag=tag, block=b, slot=0, start=start, frames=size,
                  batch=case.count, k=rate, dt=case.interval/rate, steps_done=steps,
                  failed=int((bad > 0).sum()), projects=0, exceedances=int(masks.sum()),
                  fft_units=normal, full_charge=high, wall_s=wall, device_s=wall*.9,
                  transfer_s=change*.01, transfer_device_s=change*.005,
                  spectrum_check=0., moments_check=0., peak_sample=controls[:, 2].max(), hermitian=0.,
                  first=array_id(y[start]), last=array_id(y[end]), forecast=array_id(y[start:end+1]),
                  reduced=digest(p)))
        setup.append(dict(tag=tag, k=k, pulse=pulse, steps=total, fft_units=units,
                          setup_s=.5, compile_s=.3 if li else None, buffer_bytes=None if li else 12))
        for q, hit, ident in zip(o, f, header["ids"], strict=True):
            if hit:
                when = LI_DT*hit if li else case.interval*(hit/(2*k) if hit <= 2*k*pulse
                                                           else hit/k-pulse)
            else:
                when = None
            tracks.append(dict(tag=tag, **ident, steps_done=int(q[4]), failed_step=hit,
                 failed_time=when, peak=q[6], rescales=0, min_factor=1., capped=0, gap=0.,
                 attempts=0. if tag == "two_head" else None,
                 largest_excess=0. if tag == "two_head" else None,
                 requests=0 if job["main"] else None, max_correction=0. if job["main"] else None,
                 peak_is_bound=li, max_speed_squared=q[11] if li else None,
                 roundoff=q[12] if li else None))
    clock = []
    for b, _ in enumerate(case.blocks()):
        sequence = np.random.default_rng(SEED+1000*list(CASES).index(case.name)+b).permutation(list(jobs))
        for slot, tag in enumerate(sequence):
            r, = [v for v in timings if v["tag"] == tag and v["block"] == b]
            clock.append(dict(r, slot=slot))
    for name, values in (("times", clock), ("tracks", tracks), ("setup", setup)):
        write_csv(folder/(name+".csv"), values)
    sealed = {f: digest(folder/f) for f in ("tracks.csv","setup.csv","times.csv","run.json")}
    write_json(folder/"complete.json", dict(data=sealed, resumed=False, elapsed_s=100.))
    return folder, cache, lock, old


def publish_fixture(folder, data, tables, delta):
    # Exercise the archive/table comparator independently of fixture construction.
    for name, t in tables.items():
        write_csv(folder/(name+".csv"), t)
    packed = {tag+"_"+k: val for tag, a in data.items() for k, val in a.items()}
    np.savez(folder/"statistics.npz", worst_roundoff=delta, **packed)
    (folder/"statistics.sha256").write_text(digest(folder/"statistics.npz"))


class MatchAudit(TestCase):
    def test_predeclared_calendars_and_cost(self):
        jobs = roster()
        for case in CASES.values():
            steady = case.split == "test"
            end = 28500 if steady else 71108
            self.assertEqual(advances(jobs["li"], case.horizon), end)
            self.assertEqual(case.even().tolist(), list(range(40, 201, 2) if steady
                                                       else range(100, 499, 2)))
            count = [143 if i % 2 == 0 else 142 for i in range(case.horizon)]
            np.testing.assert_array_equal(advances(jobs["li"], np.arange(1, case.horizon+1)),
                                          np.cumsum(count))
            price = sum(charge(jobs["li"], 64, t, n)[0] for t, n in case.blocks())
            self.assertAlmostEqual(price, (6*end+2*case.horizon+2)*PRICE, places=9)
            ratio, full = np.asarray([charge(jobs["micro"], 64, t, n)
                                     for t, n in case.blocks()]).sum(axis=0)/price
            self.assertAlmostEqual(ratio, .91782 if steady else .90064, places=5)
            self.assertAlmostEqual(full, .99986 if steady else .98085, places=5)
            self.assertLess(ratio, full)
            self.assertLess(full, 1.)
            self.assertEqual(MAC, 1_042_808_832)

    def test_canonical_edges(self):
        case = replace(CASES["stationary"], count=1)
        x = np.zeros((1, 2, 64, 33), np.complex64)
        x[0, 0, 1, 0] = 1.+2.e-6j
        x[0, 0, -1, 0] = 1.
        x[0, 0, 6, 7] = .21-.36j
        a, d = canonical(case, x, 2)
        self.assertAlmostEqual(d, 1.e-6)
        self.assertEqual(a[0, 0, 1, 0], np.conj(a[0, 0, -1, 0]))
        self.assertEqual(a[0, 0, 6, 7], x[0, 0, 6, 7])
        with self.assertRaises(ValueError):
            canonical(case, x.astype(complex), 2)
        for index in ((1, 0), (0, 0), (32, 5), (2, 32)):
            wrong = x.copy()
            wrong[(0, 0, *index)] += .1
            with self.assertRaises(ValueError):
                canonical(case, wrong, 2)

    def test_two_windows(self):
        for kind in ("reserve", "stationary64"):
            case = replace(CASES[kind], count=4, horizon=9 if kind == "reserve" else 10,
                           burn=1 if kind == "reserve" else 2)
            with self.subTest(kind=kind), TemporaryDirectory(dir=HERE) as tmp:
                folder, cache, lock, old = fixture(Path(tmp), case)
                header, cfg, jobs, _ = inspect(case, folder, lock, digest(lock))
                report, data, tables = recompute(case, folder, cache, header, cfg, jobs, old, reps=271)
                self.assertEqual(report["full_vs_li"]["registered"], case.bits == 32)
                self.assertEqual(report["full_vs_li"]["common"], 2)
                self.assertEqual(report["full_vs_li"]["exact_two_sided"], .5)
                self.assertFalse(report["full_vs_li"]["meets_joint"])
                self.assertGreater(report["native_and_effective"]["li"]["worst_roundoff"], 0.)
                self.assertEqual(data["li"]["first_over"].tolist(), [0, 0, 3, 0])
                self.assertTrue(np.isnan(data["li"]["even"][[1,2]]).all())
                self.assertTrue(np.isnan(data["jh"]["history"]).all())
                li = [r for r in tables["effective"] if r["tag"] == "li"]
                self.assertEqual(li[2]["native_step"], 999)
                self.assertEqual(li[2]["failed_step"], 428)
                self.assertAlmostEqual(float(li[2]["failed_time"]), 3*case.interval)
                self.assertEqual(int(li[1]["failed_step"]), 143)
                self.assertAlmostEqual(float(li[1]["failed_time"]), LI_DT*143)
                for name in ("scores", "even"):
                    micro = [r for r in tables[name] if r["tag"] == "micro"]
                    self.assertEqual(len(micro), 4)
                    for r in micro:
                        self.assertAlmostEqual(r["log_E"], 2*math.log(1.01))
                        self.assertAlmostEqual(r["d_E"], 1.01**2-1)
                        self.assertAlmostEqual(r["d_Z"], 1.01**2-1)
                for diagnostic in report["even_vs_li"]:
                    self.assertEqual(diagnostic["n_pairs"], 2)
                    self.assertEqual(diagnostic["wins"], 2)
                ties, = [r for r in tables["pairs"] if r["metric"] == "log_E"
                         and r["tag"] == "micro" and r["base"] == "micro_free"]
                self.assertEqual(ties["ties"], 3)
                empty, = [r for r in tables["even_pairs"] if r["tag"] == "jh"
                          and r["base"] == "ngm6" and r["metric"] == "d_Z"]
                self.assertEqual(empty["n_pairs"], 0)
                self.assertIsNone(empty["gain"])
                even = case.even()
                expected = np.trapezoid((1+.018*even)**2, x=even)/(even[-1]-even[0])
                with np.load(cache/"reference_inputs.npz", allow_pickle=False) as z:
                    s0 = z["shells"][0]
                np.testing.assert_allclose(data["public"]["even"], expected*s0,
                                           rtol=3.e-13, atol=1.e-15)
                delta = report["native_and_effective"]["li"]["worst_roundoff"]
                publish_fixture(folder, data, tables, delta)
                verdict = inspect_results(folder, data, tables, delta)
                self.assertEqual(verdict["mismatches"], 0, verdict["examples"])
                damage = rows(folder/"even.csv")
                damage[0]["log_E"] = 1.
                write_csv(folder/"even.csv", damage)
                self.assertEqual(inspect_results(folder, data, tables, delta)["mismatches"], 1)

    def test_command_line(self):
        # Exercise all 50,000 draws and the CLI using a small synthetic group.
        c = replace(CASES["stationary"], count=4, horizon=10, burn=2)
        with TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp)
            folder, cache, lock, old = fixture(path, c)
            header, cfg, jobs, _ = inspect(c, folder, lock)
            result, data, tables = recompute(c, folder, cache, header, cfg, jobs, old)
            publish_fixture(folder, data, tables, result["native_and_effective"]["li"]["worst_roundoff"])
            for local, base in ((folder, "results"), (cache, "sealed")):
                (path/base).mkdir()
                local.rename(path/base/c.name)
            dest = path/"audit.json"
            argv = ["audit_match.py", c.name, "--cache", path/"sealed",
                    "--results", path/"results", "--previous", old, "--lock", lock,
                    "--pinned", digest(lock), "--out", dest]
            with patch.dict(CASES, {c.name: c}), patch.object(sys, "argv", list(map(str, argv))):
                with redirect_stdout(StringIO()):
                    audit_main()
            report = json.loads(dest.read_text())
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["draws"], 50000)
            self.assertEqual(report["checked_rows"]["even_pairs"], len(ROSTER)*(len(ROSTER)-1)*3)
            self.assertEqual(report["historical"]["sha256"], digest(old/"statistics.npz"))
            self.assertEqual(report["mismatches"], 0)
            self.assertEqual(report["li_native_events"][0]["step"], 143)
            self.assertTrue(report["li_native_events"][0]["nonfinite"])
            self.assertAlmostEqual(report["cold_primary"]["seconds"],
                                   report["methods"]["micro"]["job_s"]+8.5)

    def test_integrity_checks(self):
        c = replace(CASES["reserve"], count=4, horizon=9, burn=1)
        with TemporaryDirectory(dir=HERE) as tmp:
            folder, cache, lock, old = fixture(Path(tmp), c)
            header, cfg, jobs, _ = inspect(c, folder, lock)
            t = rows(folder/"times.csv")
            for key in ("fft_units", "steps_done", "slot", "dt"):
                previous = t[0][key]
                t[0][key] = str(1+int(float(previous)))
                write_csv(folder/"times.csv", t)
                with self.assertRaises(ValueError):
                    ledger(c, folder, header, jobs)
                t[0][key] = previous
            write_csv(folder/"times.csv", t)
            with self.assertRaises(ValueError):
                effective(c, jobs["li"], [dict(failed_step="143")], [2])
            with (cache/"li-000.npz").open("ab") as f:
                f.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "block file"):
                recompute(c, folder, cache, header, cfg, jobs, old, reps=31)
            with self.assertRaisesRegex(ValueError, "pinned"):
                inspect(c, folder, lock, "f"*64)


if __name__ == "__main__":
    main()
