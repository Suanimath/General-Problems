"""Only synthetic fixtures in this directory. No training data, scores, or solver."""
import ast
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, Path)):
        path = Path(args[0]).resolve()
        if (path.is_relative_to(HERE.parents[1]) and not path.is_relative_to(HERE)
                and path.suffix not in (".py", ".pyc", ".md", ".cu", ".sha256")):
            raise PermissionError(path)


if __name__ == "__main__":
    os.chdir(HERE)
    sys.addaudithook(guard)

import registry as s
from registry import digest, rows, np, old, load, host
import audit_memory as audit
import calibration as cal
from test_reserve import fake, save, reseal

SHA = "e"*64
HW = dict(device="mock", precision="float64/complex128", shared=True)


def write(path, **info):
    path.write_text(json.dumps(info, allow_nan=False))


def screen(pool, fail=False):
    rng = np.random.default_rng(20261226)
    batches, windows = [], []
    for i, (t, job) in enumerate(pool.items()):
        lost = (8, 7, 1)[i] if i < 3 else 0
        req = int(fail or i == 3)
        batches.append(dict(tag=t, failed=lost, requests=req, repairs=req, pooled=.03 if lost < 8 else "",
            units=32.*(150*job["main"]["k"]+18), setup_s=.1, device_s=1., wall_s=1.2, output=SHA))
        for origin in s.ORIGINS[lost:]:
            windows.append(dict(tag=t, origin=origin, log_E=rng.random(), d_E=.04, d_Z=.03,
                first_field=.351 if i == 4 else .35, first_velocity=.1, drop_pool="" if lost == 7 else .1,
                energy_abs=.02, enstrophy_abs=.04, energy_drift_abs=.01, enstrophy_drift_abs=.1))
    return batches, windows


def gates():
    return [{k: str(v) for k, v in dict(p, src=src, n=n, member=j, input=str(i*3+j)*64,
             requests=0, rhs=0., rhs_hidden=0., history_hidden=0., all_history=0., observed=1.e-10).items()}
            for i, (src, n, *_) in enumerate(s.GROUPS) for p in s.gates(n) for j in range(3)]


def sets(n):
    k = n//2
    i, t = np.indices((k+1, k+1))
    values = {}
    for subset in s.SUBSETS:
        a = np.zeros((2, 9, k+1, k+1))
        edge = {"upper": (t >= k//2) & (t < k), "odd": t % 2 == 1, "bare": False}[subset]
        inside = (i > 0) & (i < k) & (t <= i) | ((i == k) & edge)
        for m, half in enumerate(a):
            iq = 1/np.maximum(i*i+t*t, 1)
            w = inside*(1+m/10)
            j = (i > 1)*w*.3
            z = w*(.07+.01*m+1.4*(i*i*iq-.75))
            half[0], half[2], half[3] = w, z, z*iq
            half[4], half[5], half[6] = .3*w+z*z, j, -j*np.where(i % 2, .1, .7)
        values[subset] = a
    return values


def fit_fixture(root):
    # A cross-check against the registered scalar routines, only on artificial moments.
    s.pin_static()
    d = root/"halo/fit"
    prior = root/"transport/fit"
    d.mkdir(parents=True)
    prior.mkdir(parents=True)
    env = dict(np=np, TAPS=("flux", "joint"), MIN_BACK=-.05, MIN_GAIN=.5, SUBSETS=s.SUBSETS)
    body = [host.definition(s.EXP/path, f) for path, names in (
            ("transport/profile_fit.py", "coefficients check"), ("transport/angular.py", "radial fit evaluate"),
            ("halo/identify.py", "flux_only collect")) for f in names.split()]
    exec(compile(ast.Module(body=body, type_ignores=[]), "synthetic_fit", "exec"), env)
    calibration, valid, arrays, layers, checks, old_cost = [], [], {}, [], [], []
    for src, n, states, fine in s.GROUPS:
        a = sets(n)
        arrays.update({src+"_"+key: v for key, v in a.items()})
        params, stats = env["collect"](src, n, a)
        layers.extend(params)
        checks.extend(stats)
        fee = lambda m: (m/(1.5*n))**2*np.log(m)/np.log(1.5*n)
        calibration.append(dict(src=src, n=n, batch=5, states=states, source=SHA, read_s=1., setup_s=1.,
            fit_s=2., total_s=4., device_s=1., units=states*(fee(fine)+5*fee(1.5*fine)+12)))
        base = states*(fee(fine)+5*fee(1.5*fine)+5+9+9*fee(25*n/16))
        warm = 5*(25+29+29*fee(25*n/16))
        old_cost.append(dict(src=src, n=n, batch=5, samples=states, total_s=8., units=base+warm,
                             training_fft=base, warmup_fft=warm))
        valid.extend(dict(src=src, n=n, index=i, subset=key, field=0., moments=1.e-11)
                     for i in (0, states//2, states-5) for key in s.SUBSETS)
    for name, data in zip(s.FIT, (layers, checks, calibration, valid)):
        save(d/name, data)
    np.savez(d/"moments.npz", **arrays)
    write(d/"provenance.json", hardware=HW, files={v: digest(d/v) for v in s.FIT},
          code={v: s.PINS["halo/"+v] for v in ("identify.py", "lattice.py")},
          shared={v: s.PINS["transport/"+v] for v in ("angular.py", "device_fit.py", "profile_fit.py")})
    bare = [v for v in layers if v["subset"] == "bare" and v["normal"] < v["n"]//2]
    save(prior/"layers.csv", [{k: t for k, t in v.items() if k not in ("center", "slope")} for v in bare])
    save(prior/"angular.csv", [v for v in bare if v["method"] == "joint"])
    save(prior/"calibration_cost.csv", old_cost)
    return d, prior


class Tests(unittest.TestCase):
    def test_static_manifest(self):
        s.pin_static()
        # Only literal path assembly and control enumeration, no disk reads by those functions.
        env = dict(DEV=s.EXP/"deviator", RESERVE=s.EXP/"reserve", TRANSPORT=s.EXP/"transport",
                   HERE=s.ROOT, make=lambda t, p: SimpleNamespace(**s.entry(t, p)), np=np,
                   Memory=lambda m,k,c,rate: s.design(k,c,rate), SEED=s.SELECTION)
        body = [host.definition(s.ROOT/"calibrate_memory.py", f) for f in ("files", "options")]
        exec(compile(ast.Module(body=body, type_ignores=[]), "static_paths", "exec"), env)
        self.assertEqual(tuple(env["options"]()), tuple(s.candidates()))
        required = {str(p.relative_to(s.EXP)) for p in env["files"]()}
        manifest = dict.fromkeys(required | {"halo/tuning/"+k for k in (*s.TUNING, "choice.json")}, SHA)
        manifest.update(s.PINS)
        code = {k[10:] if k.startswith("transport/") else "../"+k: v for k, v in manifest.items()}
        check = old.bind(s.sources, digest=lambda p: manifest[str(p.relative_to(s.EXP))])
        self.assertEqual(set(check(dict(code=code))), required)
        del code["../halo/fit/moments.npz"]
        with self.assertRaises(ValueError):
            check(dict(code=code))

    def test_gate(self):
        data = gates()
        self.assertEqual(s.gate(data)["observed"], 1.e-10)
        data[0]["observed"] = "1.00001e-10"
        with self.assertRaises(ValueError):
            s.gate(data)

    def test_choice(self):
        pool = s.candidates()
        self.assertEqual(len(pool), 24)
        self.assertEqual(s.winner(s.summarize(pool, *screen(pool, True))), ("odd144_145_150", False))
        b, w = screen(pool)
        with self.assertRaises(ValueError):
            s.summarize(pool, b[::-1], w)
        with self.assertRaises(ValueError):
            s.summarize(pool, b, w[:-1])
        choices = [dict(tag=t, units=u, loss=loss, eligible=True) for t, u, loss in
                   [("c", 3, 0.), ("b", 2, .002), ("a", 2, .002), ("d", 1, .00201)]]
        self.assertEqual(s.winner(choices), ("a", True))

    def test_memory(self):
        for low, valid, win in ((-.01, False, False), (0., True, False), (1.e-18, True, True)):
            pair = dict(common=30, low95=low, high95=1.)
            out = audit.memory(pair, 30, True)
            self.assertEqual((out["within_tolerance"], out["improved"]), (valid, win))
            self.assertFalse(audit.memory(pair, 30, False)["within_tolerance"])
            self.assertIsNone(audit.memory(pair, 31, True)["low95"])
        with TemporaryDirectory(dir=HERE) as tmp:
            path = Path(tmp)
            save(path/"memory.csv", [out])
            save(path/"decision.csv", [dict(pair, tag="halo", base="vector", wall_s_ratio=1.,
                 device_s_ratio=.8, fft_units_ratio=.7)])
            report = dict(vector=out, sections={}, mismatches=0, examples=[], checked_rows={}, checked_hashes={})
            audit.memory_table(report, path, 30)
            self.assertGreater(report["mismatches"], 0)

    def test_replay(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            d, prior = fit_fixture(Path(tmp))
            result, hw = cal.replay(d, prior)
            self.assertEqual(result["prior_max_abs"], 0.)
            self.assertEqual(hw, HW)
            a = sets(64)["odd"]
            a[0, 0, -1, 2] = 1.
            with self.assertRaises(ValueError):
                cal.valid(a, 32, "odd")
            (d/"layers.csv").write_text("bad")
            with self.assertRaises(ValueError):
                cal.replay(d, prior)

    def test_roster(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            d, prior = fit_fixture(root)
            dev, gate = root/"halo/tuning", root/"halo/validation"
            for folder in (dev, gate, root/"reserve/tuning"):
                folder.mkdir(parents=True)
            save(gate/"records.csv", gates())
            write(gate/"proof.json", hardware=HW, size=111, fit=digest(d/"provenance.json"),
                restarts=[dict(src=source,k=k,host=[failure,0,0],device=[failure,0,0],injected=k+1)
                          for source,k,failure in (("kf",144,288),("kf",288,576),("case1",112,0))],
                records=digest(gate/"records.csv"), code={f: s.PINS["halo/"+f] for f in
                ("padded.py", "physical.py", "lattice.py", "identify.py", "validate_memory.py")})
            mocked = {"halo/fit/provenance.json": digest(d/"provenance.json"),
                      "halo/validation/records.csv": digest(gate/"records.csv")}
            pool = s.candidates()
            b, w = screen(pool)
            trials = s.summarize(pool, b, w)
            tag, passed = s.winner(trials)
            for f, data in zip(s.TUNING, (b, w, trials)):
                save(dev/f, data)
            write(dev/"compile.json", shared_s=.05)
            write(root/"reserve/tuning/plan.json", origins=list(s.ORIGINS), input=SHA)
            write(dev/"plan.json", hardware=HW, seed=s.SELECTION, origin=list(s.ORIGINS), horizon=144,
                  burn=40, fields=SHA, sources=mocked, entrants=list(pool.values()))
            write(dev/"choice.json", tag=tag, passed=passed, files={f: digest(dev/f) for f in s.TUNING},
                  budget={k: sum(v[k] for v in b) for k in s.BUDGET})
            p = dict(s.design(144, .14), method="line", folded=True, every=4)
            del p["subset"]
            control = {t: dict(s.entry(t, p), compressed=True, channels=4) for t in s.CONTROLS}
            control["clock_ngm6"] = dict(s.entry("clock_ngm6", dict(p, method="ngm6", folded=False,
                                           every=1)), compressed=True, channels=10)
            cfg = s.roster(control, pool[tag], passed, digest(dev/"choice.json"))
            spec = dict(config=cfg, compile_s=0., prepare_s=1., hardware=HW,
                code={"fit/calibration_cost.csv": digest(prior/"calibration_cost.csv"),
                      "../halo/fit/calibration.csv": digest(d/"calibration.csv")})
            call = old.bind(s.registration, ROOT=root/"halo", EXP=root, sources=lambda _: mocked)
            info = call(spec, cfg, control)
            self.assertEqual((info["eligible"], info["selected"]), (19, tag))
            jobs = {v["tag"]: v for v in cfg["jobs"]}
            self.assertEqual(audit.verify_plans(s.CASE, jobs), 180)
            data = audit.totals(s.CASE, jobs)
            self.assertEqual(data["halo"]["calls"], 505*pool[tag]["main"]["k"]+18)
            self.assertEqual(data["bare"]["hidden_real"], 0)
            self.assertEqual(data["twin_ngm6"]["bracket_inverse"], 8)
            costs = {t: dict(setup_s=2., wall_s=10., job_s=12., fft_units=100.) for t in jobs}
            cold = audit.amortized(s.CASE, spec, cfg, jobs, costs, root)
            self.assertEqual(len(cold), 455)
            by = {r["tag"]: r["offline_s"] for r in cold}
            self.assertEqual([by[k] for k in ("halo", "odd_jh", "odd_scaled", "vector")], [4., 8., 0., 8.])
            cfg["jobs"][-1]["early"]["cap"] = .089
            with self.assertRaisesRegex(ValueError, "roster"):
                call(spec, cfg, control)

    def test_offline(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            exercise(Path(tmp), self)


def exercise(root, test):
    case, folder, lock, cache, raw, seal = fake(root, True)
    cfg = load(lock)
    cfg.update(primary="halo", detail=["halo", "vector"], comparators=["ngm6", "jh", "vector", "empty"])
    cfg["jobs"][0] = s.entry("halo", s.design(8, .145))
    cfg["jobs"][1]["tag"] = "vector"
    for j in cfg["jobs"][1:]:
        j.update(compressed=True, channels=10 if j["tag"] == "ngm6" else 4)
    jobs = {j["tag"]: j for j in cfg["jobs"]}
    write(lock, **cfg)
    header = load(folder/"run.json")
    header.update(config=cfg)
    header["code"]["../reserve/locked/reserve.json"] = digest(lock)
    write(folder/"run.json", **header)
    rename = {"strip": "halo", "twin": "vector"}
    for name in ("setup", "times", "tracks"):
        path = folder/(name+".csv")
        table = rows(path)
        for v in table:
            t = v["tag"] = rename.get(v["tag"], v["tag"])
            if name == "setup":
                v["fft_units"] = case.count*sum(audit.workload(jobs[t], case.n, a, b)[0]
                                               for a, b in case.blocks())
            if name == "times":
                normal, high = audit.workload(jobs[t], case.n, int(v["start"]), int(v["frames"]))
                v.update(fft_units=normal*case.count, full_charge=high*case.count)
        save(path, table)
    for old_name, new_name in rename.items():
        for path in cache.glob(old_name+"-*.npz"):
            path.rename(cache/path.name.replace(old_name, new_name))
    reseal(folder)
    spec, cfg, jobs, costs, failed, tracks, times, info = audit.archive(folder, lock, case, digest(lock))
    args = (case, folder, cache, spec, cfg, jobs, costs, failed, tracks, times)
    _, tables, data = audit.base.Orders(jobs).compute(args, enumerate(raw), seal, 64)
    for name, table in tables.items():
        if name == "reference":
            table = [dict(r, max_field=0., max_shell=0., max_moment=0.) for r in table]
        save(folder/(name+".csv"), table)
    stats = folder/"statistics.npz"
    np.savez(stats, available=np.ones(case.count, bool),
             **{t+"_"+k: v for t, rec in data.items() for k, v in rec.items()})
    (folder/"statistics.sha256").write_text(digest(stats))
    deployment = [dict(tag=a, base=b, with_fit_s=2., with_fit_fft=4.)
                  for a, b in (("halo", "vector"), ("vector", "halo"))]
    save(folder/"amortized.csv", deployment)
    save(folder/"memory.csv", [dict(tag="halo", base="vector", all_scored=False, strictly_lower_cost=False,
         low95=None, high95=None, within_tolerance=False, improved=False)])
    report = audit.finish(args, info, deployment, enumerate(raw), seal, 64)
    test.assertEqual((report["status"], report["blocks"], report["primary"]), ("ok", 20, "halo"))
    test.assertTrue(report["both_registered_pass"])
    test.assertFalse(report["vector"]["all_scored"])
    test.assertEqual(report["methods"]["empty"]["failed"], case.count)
    json.dumps(report, allow_nan=False, default=lambda a: a.item())
    times["halo"][0]["reduced"] = "0"*64
    with test.assertRaisesRegex(ValueError, "prediction hash"):
        audit.finish(args, info, deployment, enumerate(raw), seal, 64)


if __name__ == "__main__":
    unittest.main()
