"""Optional synthetic interoperability check, separate from the independent auditor.

This test alone runs the earlier CPU scorer on a disposable synthetic fixture.
It accepts no real paths. The reserve audit does not import the production scorer.
"""
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from reserve_checks import (CASE, EXPERIMENTS, HERE, TRANSPORT, archive, asdict,
                            check, clock, costs_csv, digest, load, np, rows)
from reserve_audit import compare, recompute
from test_reserve import fake, save
from audit_ledger import workload


def fixture_check(root, distort, main, tally):
    c, folder, lock, cache, raw, seal = fake(root, distort=distort)
    spec, cfg, jobs, cost, failed, tracks, times, _ = archive(folder, lock, c)
    report, expected, reduced = recompute(c, folder, cache, spec, cfg, jobs, cost,
                                          failed, tracks, times, enumerate(raw), seal, 64)
    check(report["both_registered_pass"], "expected two positive synthetic controls")

    def job(j):
        k, pulse = clock(j)
        return SimpleNamespace(tag=j["tag"], pulse=pulse, k=k,
                 family="transport" if j["main"] else "cn",
                 steps=lambda t: k*(t+min(t, pulse)),
                 first_time=lambda f: None if not f else c.interval*(
                     min(f, 2*k*pulse)/(2*k)+max(0, f-2*k*pulse)/k))

    models = {m: job(j) for m, j in jobs.items()}
    prices = {r["tag"]: r for r in costs_csv(c, rows(folder/"setup.csv"), cost)}
    w = SimpleNamespace(**asdict(c), ids=lambda: c.ids, blocks=c.chunks)
    obs, refs = main.observed(raw, w, main.FullGrid(c.n, c.cells))
    save(folder/"reference.csv", refs)
    init = (obs[0][0], obs[1][0])
    compact = dict(available=np.ones(c.count, bool))
    for tag in ("public", *jobs):
        if tag == "public":
            fields = obs
            keep = np.ones(c.count, bool)
        else:
            fields = main.recovered(cache, w, models[tag], tracks[tag], times[tag], init)
            keep = ~failed[tag]
        stats = main.reduce_group(*fields, obs[2], keep, w)
        compact.update({tag+"_"+k: v for k, v in stats.items()})
    archive_path = folder/"statistics.npz"
    np.savez(archive_path, **compact)
    (folder/"statistics.sha256").write_text(digest(archive_path)+"  statistics.npz\n")
    scores, flags = main.summarize(w, folder, models, tracks, prices)
    with redirect_stdout(StringIO()):
        main.comparisons(folder, w, models, cfg, prices, times, scores, flags)
    # The pre-existing scorer registers two controls only under this name.
    # This alias is local to the generated fixture.
    w.name = "extended"
    save(folder/"decision.csv", [tally.decision(w, "strip", t, prices, scores, flags)
                                for t in jobs if t != "strip"])
    tally.frontier(w, folder, models, scores, prices, flags)
    return compare(folder, c, reduced, expected)


def block_external(event, args):
    if event == "socket.connect":
        raise PermissionError("offline test")
    if event == "import" and args[0].startswith(("cupy", "cuda")):
        raise PermissionError("no device modules")
    if event == "open" and isinstance(args[0], str):
        path = Path(args[0]).resolve()
        if path.is_relative_to(EXPERIMENTS) and not path.is_relative_to(HERE):
            if path.suffix not in (".py", ".pyc"):
                raise PermissionError(f"not synthetic: {path}")


def main():
    # This locked JSON contains method parameters only.
    static = load(TRANSPORT.parent/"locked"/"whole.json")
    sys.addaudithook(block_external)
    sys.path.insert(0, str(TRANSPORT.parent))
    from dataclasses import replace
    from contract import restore_spec
    import tally
    import assess_sweep as reference
    largest = 0.
    for spec in static["jobs"]:
        j = alt = restore_spec(spec)
        if j.main and j.main.folded:
            alt = replace(j, main=replace(j.main, folded=False),
                          early=replace(j.early, folded=False) if j.early else None)
        for start, size in CASE.blocks():
            measured = workload(spec, CASE.n, start, size)
            standard = (j.charge(CASE.n, start, size), alt.charge(CASE.n, start, size))
            largest = max(largest, *(abs(x/y-1) for x, y in zip(measured, standard, strict=True)))
    check(largest < 2.e-12, "synthetic FFT accounting mismatch")
    print(f"static plans: {len(static['jobs'])}, {len(CASE.chunks())} blocks, max relative {largest:.3g}")
    for tilt in (True, False):
        with TemporaryDirectory(dir=HERE) as name:
            r = fixture_check(Path(name), tilt, reference, tally)
        cells = sum(s["values"] for s in r["sections"].values())
        print("tilted" if tilt else "scale-only", "cells", cells, "differences", r["mismatches"])
        if tilt:
            check(not r["mismatches"], ("ordinary synthetic discrepancy", r["examples"]))
        else:
            # Exact scale transformations leave hi_Z and flatness unchanged.
            # Relative improvements divide by a value that is zero up to roundoff.
            for item in r["examples"][:2]:
                print("  ", item)
            check(not any(s["mismatched"] for k, s in r["sections"].items() if k != "pairs"),
                  "unexpected non-pair discrepancy")


if __name__ == "__main__":
    # shutil removes subdirectories using names relative to a directory fd.
    # Resolve those harmless audit events inside the fixture base as well.
    with chdir(HERE):
        main()
