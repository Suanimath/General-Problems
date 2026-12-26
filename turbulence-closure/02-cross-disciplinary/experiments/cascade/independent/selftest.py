"""Synthetic tests on one CPU core. Refuse external experiment artifacts and network I/O."""
import ast
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from numbers import Integral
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
            and path.suffix not in (".py", ".pyc", ".md", ".cu", ".sha256")
            and path != HERE.parent/"blind/metadata.json"):
            raise PermissionError(path)
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise PermissionError("no network")


if __name__ == "__main__":
    os.chdir(HERE)
    sys.addaudithook(guard)

import clocking as c
import certify as cert
import design as d
import audit_tail as a
from clocking import load, digest, rows, np, prev, old
from test_reserve import fake, save, reseal

SHA = "c"*64


def screen(pool):
    b, w = [], []
    rng = np.random.default_rng(59)
    for i, (tag, j) in enumerate(pool.items()):
        failed = {0: 8, 1: 1, 2: 7}.get(i, 0)
        req = i % 3
        b.append(dict(tag=tag, failed=failed, repairs=req, requests=req, pooled=.04 if failed < 8 else "",
                      output=SHA, wall_s=2., setup_s=.01, device_s=1.5, units=8*c.charge(j, 144)))
        for t in prev.ORIGINS[failed:]:
            w.append(dict(tag=tag, origin=t, first_field=.35+i%2*.01, first_velocity=.01,
                          log_E=rng.random(), d_E=.02, d_Z=.03, drop_pool=.02 if failed != 7 else "",
                          energy_abs=.02, enstrophy_abs=.1, energy_drift_abs=.01, enstrophy_drift_abs=.3))
    return b, w


def deployment(selected):
    pool = d.pool()
    line = d.entry("line", d.model("line", 144, .145, 1.5), 2)
    del line["multiple"]
    controls = {t: dict(line, tag=t) for t in d.OLD}
    base = {t: dict(line, tag=t) for t in d.EXTRA}
    for row in base.values():
        del row["compressed"], row["channels"]
    cfg = d.roster(controls, base, pool, selected, SHA)
    return {j["tag"]: j for j in cfg["jobs"]}, cfg


def csv_jobs():
    options = d.pool()
    batch, windows = screen(options)
    choices = d.trials(options, batch, windows)
    return options, batch, windows, choices


def scalar_reference():
    """Cross-check only the locked parameter constructors, without solver imports or any I/O."""
    c.pin_static()
    env = dict(dataclass=dataclass, Trial=SimpleNamespace, Integral=Integral, replace=replace, asdict=asdict,
               np=np, math=math, SOURCES=("kf",), SIZES=(64,), HERE=c.ROOT, ROOT=c.EXP,
               DEV=c.EXP/"deviator", RESERVE=c.EXP/"reserve", TRANSPORT=c.EXP/"transport")
    body = []
    for path, items in (("transport/law.py", "Model METHODS MULTISTEP RINGS"),
                        ("transport/contract.py", "Entrant"), ("deviator/generate.py", "degree units price"),
                        ("deviator/roster.py", "Route"), ("cascade/config.py",
                        "Cascade Multi proposed tag options choose family GROUPS RNG FALLBACK BUDGET T"),
                        ("cascade/roster_tail.py", "NAME BASES EXTRA GROUP_TAGS equiv configure"),
                        ("cascade/validate_tail.py", "templates"), ("cascade/select_rates.py", "files")):
        names = items.split()
        for v in ast.parse((c.EXP/path).read_text()).body:
            if (isinstance(v, (ast.ClassDef, ast.FunctionDef)) and v.name in names or
                    isinstance(v, ast.Assign) and ast.unparse(v.targets[0]) in names):
                body.append(v)
    exec(compile(ast.Module(body=body, type_ignores=[]), "registered_scalar_checks", "exec"), env)
    return env


class Tests(unittest.TestCase):
    def test_static(self):
        env = scalar_reference()
        pool, _, _, data = csv_jobs()
        original = env["options"]()
        self.assertEqual(d.LIMIT, env["BUDGET"])
        self.assertEqual(list(pool.values()), [asdict(j) for j in original.values()])
        self.assertEqual(cert.templates(pool), [asdict(v) for v in env["templates"]()])
        for tag, job in original.items():
            for horizon in (144, 499):
                cost = job.work(64, horizon)
                self.assertLessEqual(abs(c.charge(pool[tag], horizon)-cost), math.ulp(cost))
        self.assertEqual(d.select(data), env["choose"](data))
        model = env["Model"]("line", 144, .145, rate=1.5, scheme="wide4", every=4, folded=True)
        line = env["proposed"]("line", model, 2)
        prior = {k: env["Route"](k, "kf", line.main, line.early) for k in d.OLD}
        older = {k: env["Entrant"](k, "kf", line.main, line.early) for k in d.EXTRA}
        env["previous"] = SimpleNamespace(plan=lambda: (prior, None), Route=env["Route"])
        env["authorized"] = lambda: (older, None)
        for select in (d.select(data), d.select([])):
            chosen = {k: original[v["tag"]] for k, v in select.items()}
            expected = [asdict(v) for v in env["configure"](chosen).values()]
            self.assertEqual(prev.canonical(deployment(select)[1]["jobs"]), prev.canonical(expected))
        required = {str(p.relative_to(c.EXP)) for p in env["files"]()}
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            path = root/cert.VISIBLE
            path.parent.mkdir(parents=True)
            path.write_bytes(b"synthetic")
            stamp = dict.fromkeys(required | set(cert.HISTORY) |
                                  {"cascade/tuning/"+f for f in (*prev.TUNING, "choice.json")}, SHA)
            stamp.update(c.PINS)
            stamp[cert.VISIBLE] = digest(path)
            code = {(k[10:] if k.startswith("transport/") else "../"+k): h for k,h in stamp.items()}
            simulate = old.bind(cert.evidence, ROOT=root/"cascade", EXP=root,
                      VISIBLE_BLOB=cert.hashlib.sha1(b"blob 9\0synthetic").hexdigest(),
                      digest=lambda p: stamp[str(p.relative_to(root))])
            self.assertEqual(set(simulate(dict(code=code))), required)
            del code["../cascade/fit/coarse.csv"]
            with self.assertRaises(ValueError):
                simulate(dict(code=code))

    def test_selection(self):
        pool, b, w, data = csv_jobs()
        self.assertEqual(sum(not r["within"] for r in data), 4)
        self.assertTrue(all(r["tag"].startswith("ngm6_32_") for r in data if not r["within"]))
        self.assertEqual(d.select([]), {f: dict(passed=False, tag=v) for f, v in d.FALLBACK.items()})
        options = [dict(tag=t, family="jh", complete=True, within=True, loss=l, work=u, requests=r, first=v)
                   for t, l, u, r, v in (("a", .01, 3, 1, .1), ("b", .01, 4, 0, .351),
                       ("q", .11, 3, 0, .35), ("z", .112, 2, 0, .35), ("y", .112, 2, 0, .35),
                       ("x", .11201, 1, 0, .35))]
        self.assertEqual(d.select(options)["jh"]["tag"], "y")
        self.assertEqual(d.select(options[:2])["jh"]["tag"], "b")
        with self.assertRaises(ValueError):
            d.trials(pool, b, w[1:])
        b[7]["units"] -= 1
        with self.assertRaises(ValueError):
            d.trials(pool, b, w)

    def test_schedule(self):
        pool, _, _, data = csv_jobs()
        self.assertEqual(c.verify_plans(c.CASE, pool), 620)
        jobs, cfg = deployment(d.select(data))
        self.assertEqual((len(jobs), len(cfg["detail"])), (45, 21))
        self.assertEqual(c.verify_plans(c.CASE, jobs), 210)
        self.assertEqual(c.totals(c.CASE, jobs)["ngm6_border"]["calls"], 32*(499+36)+18)
        self.assertTrue(c.charge(jobs["ngm6_border"]) < d.LIMIT)
        for m in range(2, 11):
            for family, q in (("ngm6", 10), ("ladder", 4)):
                job = d.entry("test", d.model(family, 28, .145), m)
                expected = (28*(499+6*(m-1))+18)*q
                self.assertEqual(sum(c.workload(job, 64, *x)[0] for x in c.CASE.blocks()), expected)
                self.assertEqual(c.count(job, 6), 168*m)
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            code = {}
            for name, price in (("fit/calibration_cost.csv", 11.), ("../cascade/fit/cost.csv", 3.)):
                path = root/"transport"/name
                path.parent.mkdir(parents=True)
                save(path, [dict(src="kf", n=64, total_s=price, units=4.)])
                code[name] = digest(path)
            costs = {t: dict(setup_s=.5, job_s=2.5, wall_s=2., fft_units=1.) for t in jobs}
            cold = a.amortized(c.CASE, dict(code=code), cfg, jobs, costs, root)
            self.assertEqual(len(cold), 924)
            by = {r["tag"]: r["offline_s"] for r in cold}
            self.assertEqual([by[t] for t in ("ladder", "outward", "flux", "twin_ngm6")], [3., 3., 11., 0.])

    def test_gate(self):
        jobs = d.pool()
        fields = cert.templates(jobs)
        checks, restarts = [], []
        for i, (src, n, *_) in enumerate(cert.SOURCES):
            for j, p in enumerate(fields if not i else [d.model("ladder", 112, .145)]*2):
                for m in range(2):
                    checks.append(dict(src=src, n=str(n), model=str(j), probe=str(m), method=p["method"],
                         k=str(p["k"]), input=str(i*2+m)*64, guards=0, relative=1.e-14))
        for g, t in d.FALLBACK.items():
            notes = [dict(start=s, images=SHA, monitor=SHA, steps=c.count(jobs[t], s+1)) for s in (6, 7)]
            restarts.append(dict(group=g, tag=t, restarts=notes))
        log = dict(settings=fields, notes=restarts, count=len(checks))
        self.assertEqual(cert.gate(jobs, checks, log, "1"*64), 1.e-14)
        checks[4]["relative"] = 1.e-10
        with self.assertRaises(ValueError):
            cert.gate(jobs, checks, log, "1"*64)

    def test_training(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            data = np.random.default_rng(23).standard_normal((500, 80, 80), dtype="<f4")
            (root/"validation.header").write_bytes(b"x")
            for i in range(0, 500, 4):
                data[i:i+4].tofile(root/f"frames-{i:03d}.raw")
            result = cert.training(root, sha256(b"x"+data.tobytes()).hexdigest(), side=80)
            self.assertEqual(result["raw"], old.reserve.array_id(data[10:].astype(float).swapaxes(1, 2)))
            self.assertEqual(result["first"]["raw"], old.reserve.array_id(data[0]))
            with self.assertRaises(ValueError):
                cert.training(root, SHA, side=80)

    def test_reliability(self):
        fail = np.zeros(50, bool)
        fail[0] = True
        masks = {"ladder": fail, "jh": np.zeros_like(fail)}
        errors = {"ladder": np.full(50, .1), "jh": np.full(50, .11)}
        costs = {t: dict(wall_s=1., device_s=1., fft_units=1.) for t in errors}
        data = a.reliability(errors, masks, costs)
        self.assertEqual(data["0.10"]["ladder"]["hits"], 49)
        self.assertEqual(data["0.15"]["jh"]["other_only"], 1)
        self.assertTrue(data["0.10"]["jh"]["primary_within"])
        first = dict(trajectory=0, raw=SHA, input=SHA)
        self.assertEqual(len(a.duplicate_records([first, dict(first, trajectory=1)], dict(old=[first]))), 6)

    def test_coarse_balances(self):
        for k in (32, 64):
            j = np.arange(1, k)
            p = np.diag(np.r_[0., 1/j**2])
            flow = 3*(j[:-1]*(j[:-1]+1.))**2/(2*j[:-1]+1.)*(-np.diff(1/j**3))
            action = -np.diff(np.r_[0., 0., flow, 0.])
            theta = .2/k**2
            u, m = [.5*(1/j[:k//2]**4).sum(), (1/j[:k//2]**2).sum()]
            direct = .1/(k-1)**2
            old_ratio = .5/(k-1)**2
            gain = direct*(old_ratio-theta)/(u-m*old_ratio)
            scale = 1+gain*m/direct
            d0 = np.r_[np.zeros(k-1), .1]
            d1 = scale*d0-gain*((np.arange(k) > 0) & (np.arange(k) <= k//2))
            cost = dict(theta=theta, D=1.5, c=2., multiplier=scale, return_rate=gain)
            rows_ = [dict(outward=x, paired=y) for x, y in zip(d0, d1)]
            cert.profile(p, action, rows_, cost, k)
            rows_[1]["paired"] = 0.
            with self.assertRaises(ValueError):
                cert.profile(p, action, rows_, cost, k)

    def test_starts(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            history, prior, starts, dest = (root/v for v in ("history", "prior", "starts", "out"))
            for folder in (history, prior, starts, dest):
                folder.mkdir()
            def records(group, count_):
                return [dict(trajectory=i, raw=f"{group*100+i:064x}", input=f"{group*100+1000+i:064x}")
                        for i in range(count_)]
            groups = dict(test=records(0,30), validate=records(1,40), reserve=records(2,30))
            save(history/"short.csv", [dict(r, n=64, origin=0, steps=190, model="bare") for r in groups["test"]])
            (history/"more.json").write_text(json.dumps(dict(ids=groups["validate"][1:])))
            (prior/"starts.json").write_text(json.dumps(dict(ids=groups["reserve"], plan=c.PINS[prev.START])))
            x = np.zeros((50,64,33), complex)
            x[:,1,2] = np.arange(50)
            x[49] = x[48]
            np.save(starts/"input.npy", x)
            ids = records(3,50)
            for r,v in zip(ids,x):
                r["input"] = old.reserve.array_id(v)
            ids[3]["raw"] = groups["reserve"][6]["raw"]
            spec = dict(source=SHA, input=old.reserve.array_id(x), ids=ids)
            record = dict(**spec, plan=SHA, previous_inputs=digest(prior/"starts.json"),
                          groups_compared={k:len(v) for k,v in groups.items()},
                          duplicates=a.duplicate_records(ids, groups))
            run = old.bind(a.starts_check, EXP=history, HISTORY=("short.csv","more.json"))
            for good in (True, False):
                for target in (starts,dest):
                    (target/"starts.json").write_text(json.dumps(record))
                args = dest, starts, prior, spec, SHA, groups["validate"][0]
                if good:
                    self.assertEqual(len(run(*args)["duplicates"]), 2)
                    record["duplicates"] = []
                else:
                    with self.assertRaisesRegex(ValueError, "duplicate accounting"):
                        run(*args)

    def test_archive(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            exercise(Path(tmp), self)


def exercise(root, test):
    # Modify the independent miniature fixture only: 6x/10x startup, exact
    # handoff failure, failure one step afterwards, and a completely lost method.
    prepare = c.specialize(fake, {
        'Window("reserve", "kf", "train", 32': 'Window("next50", "kf", "train", 64',
        "side = 64": "side = 80", "2026125611+b": "2026126611+b",
        "8*(t+min(t, 6))": "8*(t+min(t, 6)*(5 if m == 'strip' else 9))",
        'f["twin"][[0, 6]] = [97, 1]': 'f["twin"][[0, 6, 7]] = [481, 1, 480]',
        "min(fail, 96)/16+max(fail-96, 0)/8": "min(fail, 480)/80+max(fail-480, 0)/8"})
    case, folder, lock, cache, raw, meta = prepare(root, True)
    cfg = load(lock)
    cfg.update(primary="ladder", detail=["ladder", "twin"], comparators=["ngm6", "jh", "twin", "empty"])
    cfg["jobs"][0] = d.entry("ladder", d.model("ladder", 8, .145), 6)
    cfg["jobs"][1] = d.entry("twin", d.model("line", 8, .145, 1.5), 10)
    for j in cfg["jobs"][2:]:
        j.update(compressed=j["tag"] != "empty", channels={"jh": 4, "ngm6": 10, "empty": 0}[j["tag"]])
    jobs = {v["tag"]:v for v in cfg["jobs"]}
    lock.write_text(json.dumps(cfg))
    spec = load(folder/"run.json")
    spec.update(config=cfg)
    spec["code"]["../reserve/locked/reserve.json"] = digest(lock)
    (folder/"run.json").write_text(json.dumps(spec))
    for name in ("tracks", "times", "setup"):
        path = folder/(name+".csv")
        table = rows(path)
        for v in table:
            if v["tag"] == "strip":
                v["tag"] = "ladder"
            job = jobs[v["tag"]]
            if name == "times":
                work, full = c.workload(job, 64, int(v["start"]), int(v["frames"]))
                v.update(fft_units=work*case.count, full_charge=full*case.count)
            if name == "setup":
                v["fft_units"] = c.charge(job, case.horizon)*case.count
        save(path, table)
    for p in cache.glob("strip-*.npz"):
        p.rename(cache/p.name.replace("strip", "ladder"))
    reseal(folder)
    spec, cfg, jobs, costs, failed, tracks, times, info = c.archive(folder, lock, case, digest(lock))
    info["duplicates"] = [dict(trajectory=0)]
    args = (case, folder, cache, spec, cfg, jobs, costs, failed, tracks, times)
    _, tables, data = c.Orders(jobs).compute(args, enumerate(raw), meta, 80)
    for name, table in tables.items():
        if name == "reference":
            table = [dict(v, max_field=0., max_shell=0., max_moment=0.) for v in table]
        save(folder/(name+".csv"), table)
    path = folder/"statistics.npz"
    np.savez(path, available=np.ones(case.count, bool),
             **{tag+"_"+k:v for tag, entry in data.items() for k,v in entry.items()})
    (folder/"statistics.sha256").write_text(digest(path))
    charges = [dict(tag="ladder", base="jh", with_fit_s=4.)]
    save(folder/"amortized.csv", charges)
    report = a.finish(args, info, charges, enumerate(raw), meta, side=80)
    test.assertEqual((report["status"], report["blocks"], report["primary"]), ("ok", 20, "ladder"))
    test.assertEqual(report["deduplicated"]["count"], 11)
    test.assertEqual(report["methods"]["twin"]["failed"], 3)
    test.assertTrue(report["both_registered_pass"])
    test.assertEqual(report["methods"]["empty"]["failed"], 12)
    json.dumps(report, allow_nan=False, default=lambda x: x.item())
    times["ladder"][0]["reduced"] = SHA
    with test.assertRaisesRegex(ValueError, "prediction hash"):
        a.finish(args, info, charges, enumerate(raw), meta, side=80)


if __name__ == "__main__":
    unittest.main()

