"""Small synthetic CPU tests. Do not open any external archive, roster or score tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
import ast
import inspect
import json
import os
import sys
import unittest

HERE = Path(__file__).resolve().parent


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, Path)):
        p = Path(args[0]).resolve()
        if (p.is_relative_to(HERE.parents[1]) and not p.is_relative_to(HERE)
                and p.suffix not in (".py", ".pyc", ".md", ".cu")):
            raise PermissionError(p)


if __name__ == "__main__":
    # On Linux rmtree issues plain child names relative to a directory file
    # descriptor. The audit API omits that descriptor. Keep those names inside
    # the isolated test directory regardless of the caller's working directory.
    os.chdir(HERE)
    sys.addaudithook(guard)

import counts as c
import selection as s
import audit_color as audit
from test_reserve import fake, save, reseal, Window
from counts import old, np, digest, load, rows

SHA = "e"*64


def controls():
    p = s.design("line", "checker", k=144)
    for k in ("formula", "rule", "mode", "aligned"):
        del p[k]
    return {t: dict(s.entrant(t, p), compressed=True, channels=4) for t in s.CONTROLS}


def screen(pool, none=False):
    rng = np.random.default_rng(6212)
    batches, windows = [], []
    for i, (name, j) in enumerate(pool.items()):
        fail = 8 if none else 8 if not i else 1 if i%7 == 0 else 0
        req = int(i%11 == 0)
        batches.append(dict(tag=name, failed=fail, repairs=req, requests=req, wall_s=1., device_s=.8,
                            setup_s=.5, units=8*c.price(j, 144), output=SHA, pooled=.1 if fail<8 else ""))
        for origin in s.ORIGINS[fail:]:
            windows.append(dict(tag=name, origin=origin, first_field=.35, first_velocity=.1,
                log_E=rng.random(), d_E=.02, d_Z=.03, drop_pool=.04, energy_abs=.1,
                enstrophy_abs=.1, energy_drift_abs=.1, enstrophy_drift_abs=.1))
    return batches, windows


class Tests(unittest.TestCase):
    def test_screen(self):
        pool = s.candidates(controls())
        batches, windows = screen(pool, True)
        picks = s.winners(s.summarize(pool, batches, windows))
        self.assertEqual(picks, dict.fromkeys(picks))
        cfg = s.roster(controls(), pool, picks, SHA)
        jobs = {j["tag"]: j for j in cfg["jobs"]}
        self.assertEqual(jobs["color"]["main"], jobs["rep_checker"]["main"])
        self.assertEqual(jobs["color_jh"]["main"]["A"], 1.63)
        batches, windows = screen(pool)
        trial = s.summarize(pool, batches, windows)
        self.assertTrue(all(s.winners(trial).values()))
        first = [dict(family="line", rule="checker", fraction=f, eligible=True, loss=x, tag=t)
                 for t, x, f in (("a", 0., .6), ("z", .002, .5), ("y", .002, .5), ("b", .00201, .3))]
        self.assertEqual(s.winners(first)["line"], "y")
        with self.assertRaises(ValueError):
            s.summarize(pool, batches, windows[:-1])
        with self.assertRaises(ValueError):
            s.summarize(pool, list(reversed(batches)), windows)
        with TemporaryDirectory(dir=HERE) as root:
            p = Path(root)/"selection.csv"
            save(p, trial)
            published = rows(p)
            s.compare_selection(trial, published)
            published[0]["eligible"] = "True"
            with self.assertRaises(ValueError):
                s.compare_selection(trial, published)

    def test_gate(self):
        configs = list(s.gated())
        paths = "two_grid.py design.py colors.cu emit.py direct_color.py gatecheck.py probe.py".split()
        log = dict(methods=configs, repair=dict(count=7, error=.0),
                   code={v: digest(c.ROOT/v) for v in paths})
        cases = [dict(case=i, member=j, input=str(j)*64, frame1=SHA, requests=0,
                      failed_no_prefix=(2*configs[i]["k"] if j == 1 else
                            {9: 21, 23: 29, 37: 31}.get(i, 0) if j == 2 else
                            38 if (i,j) == (9,3) else 0),
                      colors=0., high=0., pair=0., trajectory=1.e-12)
                 for i in range(49) for j in range(4)]
        self.assertEqual(s.gate(log, cases)["trajectory"], 1.e-12)
        cases[9*4+2]["failed_no_prefix"] = 29
        with self.assertRaises(ValueError):
            s.gate(log, cases)

    def test_calls(self):
        for name, sha in s.PINS.items():
            if name.endswith((".py", ".cu", ".md")):
                self.assertEqual(digest(c.EXP/name), sha, name)
        pool = s.candidates(controls())
        jobs = {name: j for name, j in pool.items() if "compressed" not in j}
        for p in s.gated():
            if p["rule"] in c.WIDTH:
                jobs[str(len(jobs))] = s.entrant("probe", p)
        for j in jobs.values():
            c.trace(j, 64, 0, 1)
            c.trace(j, 64, 6, 1)
            for key in (0, 1):
                parts = [c.workload(j, 64, a, b)[key] for a, b in c.CASE.blocks()]
                whole = c.workload(j, 64, 0, 6)[key] + c.workload(j, 64, 6, 493)[key]
                self.assertAlmostEqual(sum(parts)/whole, 1., places=12)
        example = pool["line_checker_second_144_145"]
        first = c.count(example, 64, 0, 1)
        self.assertEqual((first.steps, first.color_evaluations, first.refreshes), (288, 344, 102))
        self.assertEqual(c.count(example, 64, 3, 1).refreshes, 72)
        self.assertEqual(c.count(example, 64, 6, 1).refreshes, 66)

    def test_registration(self):
        """Round-trip the screen metadata, then alter an unselected ablation."""
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            dev, validation = root/"alternating/tuning", root/"alternating/validation"
            for folder in (dev, validation, root/"reserve/tuning"):
                folder.mkdir(parents=True)
            old_jobs = controls()
            pool = s.candidates(old_jobs)
            batches, windows = screen(pool)
            summary = s.summarize(pool, batches, windows)
            for name, data in zip(s.TUNING, (batches, windows, summary)):
                save(dev/name, data)
            def write(path, **v):
                path.write_text(json.dumps(v, allow_nan=False))
            hw = dict(device="mock", precision="float64/complex128", shared=True)
            write(dev/"compile.json", shared_s=5.)
            write(dev/"plan.json", seed=s.SHUFFLE, origins=list(s.ORIGINS), horizon=144, burn=40,
                  entrants=list(pool.values()), fields=SHA, source={"test": SHA}, hardware=hw)
            write(root/"reserve/tuning/plan.json", input=SHA, origins=list(s.ORIGINS))
            write(validation/"validation.json", hardware=hw)
            save(validation/"validation.csv", [dict(test=True)])
            picks = s.winners(summary)
            write(dev/"choice.json", winners=picks, fingerprints={k: digest(dev/k) for k in s.TUNING},
                  budget={k: sum(v[k] for v in batches) for k in s.BUDGET})
            cfg = s.roster(old_jobs, pool, picks, digest(dev/"choice.json"))
            spec = dict(hardware=hw, config=cfg, compile_s=5., prepare_s=1.)
            check = old.bind(s.registration, EXP=root, ROOT=root/"alternating",
                             sources=lambda _: {"test": SHA}, gate=lambda *_: {})
            info = check(spec, cfg, old_jobs)
            self.assertEqual(info["selected"], picks)
            self.assertEqual(c.verify_plans(c.CASE, {j["tag"]: j for j in cfg["jobs"]}), 170)
            cfg["jobs"][-1]["early"]["cap"] = .089
            with self.assertRaisesRegex(ValueError, "deployed roster"):
                check(spec, cfg, old_jobs)

    def test_duplicate_decision(self):
        p = s.design("line", "checker")
        tags = ["color", "rep_checker", "vector"]
        jobs = {t: s.entrant(t, p) for t in tags[:2]}
        times = {t: [dict(tag=t, slot=i, wall_s=i+1, forecast=SHA)] for i, t in enumerate(tags)}
        costs = {t: dict(wall_s=1+i, job_s=1.1+i, device_s=1+i, fft_units=1+i,
                         failed=0, requested=0) for i, t in enumerate(tags)}
        self.assertEqual(len(audit.repeated(jobs, times, times, costs)), 1)
        times[tags[0]][0]["forecast"] = "a"*64
        with self.assertRaises(ValueError):
            audit.repeated(jobs, times, times, costs)
        pair = dict(all_paired=True, common=30, gained=.1, low95=.01, high95=.2)
        self.assertTrue(audit.vector_decision(costs, pair)["both"])
        costs["vector"]["wall_s"] = 1
        self.assertFalse(audit.vector_decision(costs, pair)["lower_cost"])
        self.assertFalse(audit.vector_decision(costs, dict(pair, all_paired=False))["higher_accuracy"])

    def test_offline(self):
        with TemporaryDirectory(dir=HERE) as root:
            exercise(Path(root), self)


def exercise(root, test):
    """Adapt the independent miniature reserve fixture to 64² and a color prefix."""
    template = ast.parse(inspect.getsource(fake))
    [side] = [stmt for stmt in template.body[0].body if isinstance(stmt, ast.Assign)
              and ast.unparse(stmt.targets[0]) == "side"]
    side.value.value = 80
    env = dict(fake.__globals__, Window=lambda name, src, split, n, *a: Window(name, src, split, 64, *a))
    exec(compile(template, "synthetic_fixture", "exec"), env)
    make = env["fake"]
    case, folder, lock, cache, raw, seal = make(root, True)
    cfg = load(lock)
    rename = {"strip": "color", "twin": "vector"}
    cfg["primary"], cfg["detail"] = "color", ["color", "vector"]
    cfg["comparators"] += ["vector", "empty"]
    cfg["jobs"][0] = s.entrant("color", s.design("line", "checker", k=8))
    cfg["jobs"][1]["tag"] = "vector"
    for j in cfg["jobs"][1:]:
        j.update(compressed=False, channels=0)
    jobs = {j["tag"]: j for j in cfg["jobs"]}
    lock.write_text(json.dumps(cfg))
    header = load(folder/"run.json")
    header.update(config=cfg)
    header["code"]["../reserve/locked/reserve.json"] = digest(lock)
    (folder/"run.json").write_text(json.dumps(header))
    for name in ("setup", "times", "tracks"):
        path = folder/(name+".csv")
        items = rows(path)
        for v in items:
            tag = v["tag"] = rename.get(v["tag"], v["tag"])
            if name == "tracks":
                continue
            if name == "setup":
                v.update(fft_units=case.count*c.price(jobs[tag], case.horizon))
                continue
            a, b = int(v["start"]), int(v["frames"])
            normal, high = c.workload(jobs[tag], 64, a, b)
            v.update(fft_units=normal*case.count, full_charge=high*case.count)
        save(path, items)
    for a, b in rename.items():
        for p in cache.glob(a+"-*.npz"):
            p.rename(cache/p.name.replace(a, b))
    reseal(folder)
    spec, cfg, jobs, costs, failed, tracks, times, info = c.archive(folder, lock, case, digest(lock))
    args = (case, folder, cache, spec, cfg, jobs, costs, failed, tracks, times)
    _, tables, data = audit.base.Orders(jobs).compute(args, enumerate(raw), seal, 80)
    for name, table in tables.items():
        if name == "reference":
            table = [dict(r, max_field=0., max_shell=0., max_moment=0.) for r in table]
        save(folder/(name+".csv"), table)
    path = folder/"statistics.npz"
    np.savez(path, available=np.ones(case.count, bool),
             **{t+"_"+k: v for t, rec in data.items() for k, v in rec.items()})
    (folder/"statistics.sha256").write_text(digest(path))
    deployment = [dict(tag=a, base=b, with_fit_s=2., with_fit_fft=4.)
                  for a, b in (("color", "vector"), ("vector", "color"))]
    save(folder/"amortized.csv", deployment)
    report = audit.finish(args, info, deployment, enumerate(raw), seal, 80)
    test.assertEqual(report["status"], "ok")
    test.assertEqual(report["blocks"], 20)
    test.assertEqual(report["primary"], "color")
    test.assertFalse(report["vector"]["higher_accuracy"])
    test.assertTrue(report["both_registered_pass"])
    test.assertEqual(report["checked_hashes"]["scores.csv"], digest(folder/"scores.csv"))
    json.dumps(report, allow_nan=False, default=lambda x: x.item())
    times["color"][0]["reduced"] = "0"*64
    with test.assertRaisesRegex(ValueError, "prediction hash"):
        audit.finish(args, info, deployment, enumerate(raw), seal, 80)


if __name__ == "__main__":
    unittest.main()
