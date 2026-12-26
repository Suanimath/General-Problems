"""CPU-only, generated archives. No arguments or loaders for production runs."""
from contextlib import chdir, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from recount import HERE, EXPERIMENTS, archive, bind, layout, workload
from audit_deviator import ROSTER, DETAIL, receipt, finish
from host_trace import trace, verify_plans
from orders import half_plane, trapezoids
from reserve_fields import recovered
from reserve_checks import CASE, SEED, check, costs_csv, digest, load, np, rows
from reserve_fields import Physical
from test_reserve import fake, reseal, save


def offline(event, args):
    if event == "socket.connect" or event == "import" and args[0].startswith(("cupy", "cuda")):
        raise PermissionError("offline CPU test")
    if event == "open" and isinstance(args[0], str):
        path = Path(args[0]).resolve()
        if (path.is_relative_to(EXPERIMENTS) and not path.is_relative_to(HERE)
                and path.suffix not in (".py", ".pyc", ".cu")):
            raise PermissionError(f"synthetic files only: {path}")


def invalid(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("undetected mutation")


def full(job):
    if not job.main or not job.main.folded:
        return job
    return replace(job, main=replace(job.main, folded=False),
                   early=replace(job.early, folded=False) if job.early else None)


def static(jobs):
    check(list(jobs) == ROSTER, "static labels")
    discrepancy = 0.
    traced = blocks = 0
    for j in jobs.values():
        spec = asdict(j)
        alternate = full(j)
        for start, size in CASE.blocks():
            actual = workload(spec, CASE.n, start, size)
            expected = [r.charge(CASE.n, start, size) for r in (j, alternate)]
            discrepancy = max(discrepancy, *(abs(a/b-1.) for a, b in zip(actual, expected, strict=True)))
            if j.compressed and start in (0, 3, 6, 11, 496):
                trace(spec, CASE.n, start, size)
                traced += 1
            blocks += 1
        invalid(layout, dict(spec, channels=True))
        invalid(layout, dict(spec, compressed=1))
        invalid(layout, dict(spec, channels=1))
    check(discrepancy < 2.e-12 and traced == 100, "static mismatch")
    for tag in ("ngm6", "ngm4", "jh"):
        j = asdict(jobs[tag])
        invalid(layout, dict(j, baseline=dict(j["baseline"], family="sweep")))
    shapes = verify_plans(CASE, {m: asdict(j) for m, j in jobs.items()})
    print("static", len(jobs), "routes", blocks, "blocks", traced, "traces,", shapes,
          "distinct cases, max relative", discrepancy)


def complete_window():
    """Test both 201- and 401-frame endpoint sums and two success masks."""
    import assess_sweep as reference
    c = replace(CASE, count=3)
    w = SimpleNamespace(**asdict(c), ids=lambda: c.ids, blocks=c.chunks)
    f = Physical(c.n)
    raw = np.random.default_rng(451).standard_normal((3, 500, 80, 80), dtype=np.float32)
    data = [half_plane(f, z) for z in raw]
    ours = [np.stack(part, axis=ax) for part, ax in zip(zip(*data), (1, 1, 0))]
    standard, _ = reference.observed(raw, w, reference.FullGrid(c.n, c.cells))
    check(all(np.array_equal(a, b) for a, b in zip(ours, standard, strict=True)), "half-plane arrays")
    for mask in (np.ones(3, bool), np.array([False, True, True])):
        matched = reference.reduce_group(*standard, standard[2], mask, w)
        for key, x in zip(("spectrum", "moments"), ours[:2]):
            check(np.array_equal(matched[key], trapezoids(x, c, mask), equal_nan=True), key)
    print("matched arithmetic: 3 synthetic trajectories of 500 frames, both masks bitwise equal")


def shrink(job):
    # Make the synthetic clock fit the four-block template, leaving all transform
    # settings, model labels and options intact.
    if job.main:
        return replace(job, main=replace(job.main, k=8), early=replace(job.early, k=16))
    return replace(job, baseline=replace(job.baseline, k=48, pulse=0))


def synthetic(root, base, configure):
    c, folder, old, cache, raw, seal = fake(root, distort=True)
    base = {k: shrink(j) for k, j in base.items() if k in ROSTER or k in ("lean_free", "lean_every")}
    jobs = configure(base)
    lock = root/"deviator"/"locked"/"reserve.json"
    lock.parent.mkdir(parents=True)
    first = dict(group=asdict(c), seed=SEED, jobs=[asdict(j) for j in base.values()], primary="lean",
                 comparators=[m for m in base if m != "lean"], detail=["lean"])
    old.write_text(json.dumps(first))
    cfg = dict(group=asdict(c), seed=SEED, jobs=[asdict(j) for j in jobs.values()], primary="vector",
               comparators=[m for m in jobs if m != "vector"], detail=DETAIL, input_plan=digest(old))
    lock.write_text(json.dumps(cfg))
    fixed = root/"transport"/"fit"/"calibration_cost.csv"
    fixed.parent.mkdir()
    save(fixed, [dict(src="kf", n=c.n, total_s=3., units=100.)])
    run = load(folder/"run.json")
    run["config"] = cfg
    run["code"].update({"../reserve/locked/reserve.json": digest(old),
                        "../deviator/locked/reserve.json": digest(lock),
                        "fit/calibration_cost.csv": digest(fixed)})
    (folder/"run.json").write_text(json.dumps(run))
    starts = root/"prepare"
    starts.mkdir()
    original = {k: run[k] for k in ("source", "ids", "input")}
    original.update(plan=digest(old), duplicates=[])
    for dest in (folder, starts):
        (dest/"starts.json").write_text(json.dumps(original))
    (folder/"verified.json").write_text(json.dumps(seal))
    physical = Physical(c.n)
    np.save(starts/"input.npy", np.stack([physical.fingerprint_input(x[0]) for x in raw]))
    setup = {r["tag"]: r for r in rows(folder/"setup.csv")}
    tracks = rows(folder/"tracks.csv")
    times = {(int(r["block"]), r["tag"]): r for r in rows(folder/"times.csv")}
    records, loads, schedule, template = [], [], [], {}
    prev = {tag: run["input"] for tag in jobs}
    for tag, m in jobs.items():
        if m.main:
            src = "strip" if tag in ("strip", "vector", "lean") else "twin"
        else:
            src = "empty" if tag == "band" else "jh" if m.operator == "jh" else "ngm6"
        template[tag] = src
        loads.append(dict(setup[src], tag=tag, fft_units=c.count*m.work(c.n, c.horizon)))
        for r in tracks:
            if r["tag"] == src:
                entry = dict(r, tag=tag)
                if m.main and not m.main.guard:
                    entry.update(rescales=0, min_factor=1.)
                records.append(entry)
    for b, (start, size) in enumerate(c.blocks()):
        order = np.random.default_rng(SEED+3000+b).permutation(list(jobs))
        for slot, tag in enumerate(order):
            model, src = jobs[tag], template[tag]
            original = cache/f"{src}-{b:03}.npz"
            target = cache/f"{tag}-{b:03}.npz"
            row = dict(times[b, src], slot=slot, tag=tag,
                       fft_units=c.count*model.charge(c.n, start, size),
                       full_charge=c.count*full(model).charge(c.n, start, size))
            if tag in ("ngm6_mixed", "old_jh", "lean"):
                # Include near-identical deployments: signs of differences
                # between them can depend on the reduction order alone.
                with np.load(original, allow_pickle=False) as data:
                    values = dict(data)
                factor = np.nextafter(1., 0. if tag == "lean" else 2.)
                if "one" in values:
                    values["one"] *= factor
                values["shells"] *= factor**2
                values["moments"][..., :3] *= factor**2
                values["moments"][..., 5] *= factor
                np.savez(target, **values)
            elif model.main and not model.main.guard:
                with np.load(original, allow_pickle=False) as data:
                    values = dict(data)
                values["monitor"][:, 7:9] = [0., 1.]
                np.savez(target, **values)
                row["projects"] = 0
            elif original != target:
                copyfile(original, target)
            out = digest(target)
            row.update(first=prev[tag], last=out, forecast=out, reduced=out)
            prev[tag] = out
            schedule.append(row)
    save(folder/"setup.csv", loads)
    save(folder/"times.csv", schedule)
    save(folder/"tracks.csv", records)
    reseal(folder)
    return (c, folder, lock, cache, digest(lock), starts), raw, seal, jobs


def score(root, params, raw, models):
    # Reference scorer is imported **only** for this disposable fixture.
    import tally
    import assess_sweep as main
    from study import certify
    c, folder, lock, cache, *_ = params
    _, cfg, _, cost, failed, tracks, times, _ = archive(folder, lock, c)
    prices = {r["tag"]: r for r in costs_csv(c, rows(folder/"setup.csv"), cost)}
    w = SimpleNamespace(**asdict(c), ids=lambda: c.ids, blocks=c.chunks)
    obs, refs = main.observed(raw, w, main.FullGrid(c.n, c.cells))
    save(folder/"reference.csv", refs)
    compact = dict(available=np.ones(c.count, bool))
    for tag in ("public", *models):
        if tag == "public":
            fields = obs
            keep = np.ones(c.count, bool)
        else:
            fields = main.recovered(cache, w, models[tag], tracks[tag], times[tag],
                                    (obs[0][0], obs[1][0]))
            keep = ~failed[tag]
        stats = main.reduce_group(*fields, obs[2], keep, w)
        compact.update({tag+"_"+k: v for k, v in stats.items()})
    path = folder/"statistics.npz"
    np.savez(path, **compact)
    (folder/"statistics.sha256").write_text(digest(path)+"  statistics.npz\n")
    scores, flags = main.summarize(w, folder, models, tracks, prices)
    with redirect_stdout(StringIO()):
        tally.compare_kf(folder, w, models, cfg, prices, times, scores, flags)
    save(folder/"decision.csv", [certify(tally.decision(w, "vector", t, prices, scores, flags))
                                 for t in models if t != "vector"])
    tally.frontier(w, folder, models, scores, prices, flags)
    bind(tally.amortize, HERE=root/"transport")(w, folder, models, cfg, prices)


def tamper(params):
    c, folder, lock, cache, pinned, starts = params
    wrong = params[:4]+("0"*64, starts)
    invalid(receipt, *wrong)
    for path in (starts/"starts.json", folder/"times.csv", folder/"statistics.sha256"):
        initial = path.read_bytes()
        if path.suffix == ".json":
            path.write_text(json.dumps(dict(load(path), plan=digest(lock))))
        elif path.suffix == ".csv":
            schedule = rows(path)
            schedule[0]["fft_units"] = float(schedule[0]["fft_units"])+1
            save(path, schedule)
            reseal(folder)
        else:
            path.write_text("0"*64)
        invalid(receipt, *params)
        path.write_bytes(initial)
        reseal(folder)
    original = np.load(starts/"input.npy", allow_pickle=False)
    np.save(starts/"input.npy", -original)
    invalid(receipt, *params)
    np.save(starts/"input.npy", original)
    args, _, _ = receipt(*params)
    _, _, _, _, _, jobs, _, _, track, times = args
    packet = cache/"vector-000.npz"
    saved = packet.read_bytes()
    packet.write_bytes(saved+b"!")
    grid = Physical(c.n)
    invalid(recovered, c, grid, cache, jobs["vector"], track["vector"], times["vector"],
            np.zeros((c.count, 2, grid.count)), np.zeros((c.count, 6)))
    packet.write_bytes(saved)


def main():
    sys.addaudithook(offline)
    sys.path.insert(0, str(HERE.parent))
    from roster import configure
    from proposals import proposed
    base = proposed(dict(layer="layer128_145_125", ijh="ijh160_163", safe="safe150", rapid="rapid135"))
    static(configure(base))
    complete_window()
    with TemporaryDirectory(dir=HERE) as temp:
        root = Path(temp)
        params, raw, seal, jobs = synthetic(root, base, configure)
        score(root, params, raw, jobs)
        tamper(params)
        report = finish(*receipt(*params), enumerate(raw), seal, 64)
        json.dumps(report, allow_nan=False, default=lambda a: a.item())
        cells = sum(v["values"] for v in report["sections"].values())
        print("synthetic", report["blocks"], "blocks", cells, "cells, differences", report["mismatches"])
        sensitivity = report["reduction_order"]
        print("directional pair/metric rows with a rounding-dependent rank:",
              sensitivity["changed_pairs"], "max", sensitivity["max_abs"])
        check(not report["mismatches"], report["examples"])
        check(report["both_registered_pass"] and report["blocks"] == 96
              and report["checked_rows"]["amortized"] == 184
              and report["provenance"]["explicit_inputs"] and sensitivity["changed_pairs"]
              and report["status"] == "ok", "missing fixture coverage")


if __name__ == "__main__":
    with chdir(HERE):
        main()
