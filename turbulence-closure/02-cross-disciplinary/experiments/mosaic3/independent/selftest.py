"""CPU synthetic negative controls. No access to real inputs, predictions or targets."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from verify import run, save
from bridge import HERE, previous, offline
from contract import (Bundle, CALLS, RUNS, GRIDS, SEEDS, SOLVERS, TRIALS, digest, metadata,
                      read, csv_rows, require, verify_sources)
from assess import stats1
from replay import field
import numpy as np

test = previous("selftest")
rejects = test.rejects


def mutations(bundle):
    pins = verify_sources(bundle)
    old = bundle.prior_inputs.read_bytes()
    fake = read(bundle.prior_inputs)
    fake["ids"]["5"]["raw"] = "0"*64
    bundle.prior_inputs.write_text(json.dumps(fake))
    rejects(lambda: metadata(bundle, pins), "inputs differ from round one")
    bundle.prior_inputs.write_bytes(old)
    clock, seal, final = (bundle.out/f for f in ("times-32.csv", "seal-32.json", "complete.json"))
    snapshot = [p.read_bytes() for p in (clock, seal, final)]
    cases = {"input": ("0"*64, "wrong input"), "output": ("1"*64, "non-identical repetition"),
             "slot": ("-1", "call order"), "wall_s": ("nan", "bad timing"),
             "identical": ("False", "non-identical repetition"), "plan_s": ("1.", "setup accounting")}
    for key, (bad, reason) in cases.items():
        rows = csv_rows(clock)
        row = next(x for x in rows if x["solver"] == "fourier" and x["repeat"] == "7")
        row[key] = bad
        with clock.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        rejects(lambda: metadata(bundle, pins), "corrupted times")
        seal.write_text(json.dumps(dict(read(seal), times=digest(clock))))
        final.write_text(json.dumps({**read(final), seal.name: digest(seal)}))
        rejects(lambda: metadata(bundle, pins), reason)
        for p, data in zip((clock, seal, final), snapshot):
            p.write_bytes(data)
    p = bundle.cache/"fourier-32-5.npy"
    with p.open("ab") as stream:
        stream.write(b"bad")
    rejects(lambda: run(bundle), "prediction file hash")
    return ["missing metrics", "missing audit", "changed prior ID", "changed file", "changed clock"] + [
        f"re-signed {x}" for x in cases]


def crossing_cases(bundle):
    """All scoreboard branches, including a failed intermediate grid and warm seed exclusion."""
    data, times = {}, {}
    for m in SOLVERS:
        for j, n in enumerate(GRIDS):
            for i, s in enumerate(SEEDS):
                fail = m == "jax-cfd" or (m == "fourier" and n == 64 and s == 5)
                last = {"etd2": .09, "rk4": .12}.get(m, .45*2**(-j))
                x = [1./n, .1, .1, last*(1+.1*(i-1))]
                data[m, n, s] = dict(errors=x if not fail else [x[0], 2., 2., 2.],
                                     failure="synthetic" if fail else None)
                times[m, n, s] = [100. if s == 5 else .001*n*(s+t) for t in TRIALS]
    stats = stats1.statistics(data, times)
    api = field.Official(bundle.source, verify_sources(bundle))
    api.rules(stats, times)
    costs = stats[-1]
    states = {m: costs[m][0]["state"] for m in ("jax-cfd", "fourier", "etd2", "rk4")}
    require(states == {"jax-cfd": "diverged", "fourier": "reached", "etd2": "coarsest",
                       "rk4": "not_reached"} and not stats[2]["fourier"], "scoreboard branches")
    return states


def exercise(root, work):
    cold = Bundle(root, root, root, root, root, root)
    with patch.object(np, "load", side_effect=AssertionError("protected array read")):
        rejects(lambda: run(cold), "final metrics.json absent")
        (root/"metrics.json").write_text("{}")
        rejects(lambda: run(cold), "final audit.json absent")
    sys.path.insert(0, str(HERE.parent))
    import run as entry
    from mosaic2.run import ensure_ledger
    # The third-round launcher delegates to the second-round ledger checker.
    with patch.object(entry, "ensure_ledger", ensure_ledger, create=True):
        bundle = test.fixture(root, work)
    report, tables = run(bundle)
    save(report, tables, root)
    checked = read(root/"verification.json")
    require(all(digest(root/k) == v for k, v in checked["derived_files"].items()), "table checksums")
    require(report["calls"] == CALLS and report["frames"] == 4*RUNS, "cardinality")
    require(report["designated_reference"] == "fourier" and
            report["primary"] == "octagon" and
            not report["main_results"]["fourier"]["registered"]["both_questions_with_both_checks"],
            "auxiliary victory must not replace the primary")
    broken = report["solvers"]["outer"]["grids"][64]["seeds"][2]
    require(broken["failed"] and broken["t3"] == broken["t4"] == 2.
            and broken["identical_calls"] == 8, "failure propagation")
    comparisons = tables["same_grid"]
    for n in (32, 64, 128, 256):
        strict = comparisons["diagonal", "fourier", n]
        require(strict["reference_allowance"] == 10*(25*n//4) and
                strict["reference_peer_with_io"] == strict["reference_allowance"]+35, "FFT allowance")
    a = comparisons["diagonal", "exponax", 64]
    b = comparisons["diagonal", "etd2", 64]
    require(a["simultaneous_repeats"] == 7 and a["simultaneous"] and b["median_error_lower"]
            and not b["no_slower"] and not b["simultaneous"], "must beat the same opponent")
    return dict(synthetic=True, calls=CALLS, frames=4*RUNS, checked_csv_rows=report["checked_csv_rows"],
                direct_upstream=report["diagnostics"]["upstream_checks"],
                double_check=report["diagnostics"]["max_difference"], branches=crossing_cases(bundle),
                controls=mutations(bundle))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    work = p.parse_args().work
    offline(work)
    with TemporaryDirectory(dir=HERE) as temp:
        print(json.dumps(exercise(Path(temp), work), indent=2, allow_nan=False))
