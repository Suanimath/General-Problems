"""Independent CPU verification of the completed, registered second Mosaic campaign."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false")

import numpy as np
from contract import (BASES, Bundle, FIXED, GRIDS, HERE, PRIMARY, REFERENCE, SEEDS, SOLVERS, TRIALS,
                      digest, gate, identity, metadata, name, prior, read, require, verify_sources)
from assess import assess, changed, stats1, summary
from replay import reload


compare1 = prior("verify")
require(compare1.SOLVERS == SOLVERS, "wrong comparison registry")


def compare_main(bundle, scores, truth, stats, sheets, extra, max_pack_gap):
    gate(bundle)
    out = bundle.out
    packed = out/"scored_fields.npz"
    assessment = read(out/"assessment.json")
    require(assessment["forecast"] == digest(out/"complete.json")
            and assessment["fields"] == digest(packed) and assessment["jax"] == "0.12.1",
            "scored pack hashes")
    lookup = {name(*k): v for k, v in scores.items()}
    require(assessment["scores"] == lookup, "official FP32 scores or field identities differ")
    with np.load(packed, allow_pickle=False) as data:
        inventory = {f"target_{s}" for s in SEEDS} | {key[:-4] for key in lookup}
        require(set(data.files) == inventory and len(inventory) == len(data.files), "packed inventory")
        for key in sorted(inventory):
            array = data[key]
            expected = (identity(truth[int(key[-1])]) if key.startswith("target_") else
                        lookup[key+".npy"]["coarse"])
            require(array.shape == (4, 64, 64, 1, 2) and array.dtype == np.float32
                    and identity(array) == expected, ("packed target or field", key))
    metrics, _, gates, costs = stats
    compare1.compare(metrics, read(out/"metrics.json"), "all metrics")
    compare1.compare(gates, assessment["checks"], "refinement gate")
    compare1.compare([{m: costs[m][r] for m in SOLVERS} for r in TRIALS],
                     assessment["cost"], "first and repeated costs")
    ratios = {}
    for ref in BASES:
        row = extra["cost_ratios"][PRIMARY, ref]
        if row["warm_ratio"] is not None:
            ratios[ref] = {k: row[k] for k in ("warm_ratio", "low", "high")}
    compare1.compare(dict(calls=2304, repeats=7, primary_cost_ratios=ratios,
                          max_double_difference=max_pack_gap), read(out/"audit.json"), "audit")
    return compare1.compare_sheets(out, sheets)


def run(bundle):
    initial = gate(bundle)
    pins = verify_sources(bundle)
    header, hardware, files, clocks, outputs, plans = metadata(bundle, pins)
    scores, alternate, truth, diagnostics, api = reload(bundle, pins, header, files, outputs)
    stats = stats1.statistics(scores, clocks)
    high = stats1.statistics(alternate, clocks)
    diagnostics["upstream_checks"] = api.rules(stats, clocks)
    metrics, timing, gates, costs = stats
    sheets = stats1.make_tables(scores, clocks, *stats)
    comparisons = assess(scores, stats)
    numerical = compare1.sensitivity(stats, high)
    numerical["additional_rank_or_gate_changes"] = changed(comparisons, assess(alternate, high))
    # Compare supplied summaries only after building every independent decision.
    rows = compare_main(bundle, scores, truth, stats, sheets, comparisons,
                        diagnostics["max_difference"]["packed_to_fp64_error"])
    require(initial == gate(bundle), "final bundle changed while reading")
    require(rows == dict(solver=24, grids=96, runs=288, matches=428, timing_repeats=192),
            ("incorrect row counts", rows))
    full = {}
    for m in SOLVERS:
        full[m] = dict(sheets["solver"][m,], cost_trials=costs[m], grids={})
        for n in GRIDS:
            full[m]["grids"][n] = dict(
                sheets["grids"][m, n], plan_first_s=plans.get((m, n)),
                normalized_each_trial_s=timing[m, n]["normalized"],
                warm_triples_s=timing[m, n]["triples"][1:],
                seeds=[dict(sheets["runs"][m, n, s], fp64=alternate[m, n, s]["errors"],
                            wall_trials_s=clocks[m, n, s]) for s in SEEDS])
    result = dict(
        verified=True, primary=PRIMARY, designated_reference="exponax",
        source_submission=pins["submission"], first_input_git_blob=(
            FIXED["prior_inputs_blob"] if bundle.expected_reference == REFERENCE
            else None),
        final_hashes=initial, reference_sha256=bundle.expected_reference,
        evidence_sha256={f: digest(HERE/f) for f in ("pins.json", "synthetic_budget.json")},
        cpu_affinity=sorted(os.sched_getaffinity(0)), hardware=hardware,
        initial_ids_match_first=True, calls=2304, raw_predictions=len(files), frames=4*len(files),
        checked_csv_rows=rows, derived_rows={k: len(v) for k, v in comparisons.items()},
        prior_incomplete_clocks=sorted(p.name for p in bundle.out.glob("interrupted-*.csv")),
        failures_by_solver=Counter(x["solver"] for x in diagnostics["failures"]),
        numerical=numerical, diagnostics=diagnostics, main_results=summary(comparisons), solvers=full)
    return result, comparisons


def save(report, comparisons, dest=HERE):
    """Write only independent tables. Put their checksums into the final JSON."""
    checks = {}
    for label, table in comparisons.items():
        temp = dest/(label+".tmp")
        path = dest/(label+".csv")
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(next(iter(table.values()))), lineterminator="\n")
            writer.writeheader()
            for row in table.values():
                writer.writerow({k: json.dumps(v) if isinstance(v, (list, tuple)) else v
                                 for k, v in row.items()})
        temp.replace(path)
        checks[path.name] = digest(path)
    out = dest/"verification.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(report, derived_files=checks), allow_nan=False, indent=2)+"\n")
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--save", action="store_true", help="Save checksummed tables and verification.json")
    args = parser.parse_args()
    try:
        report, tables = run(Bundle.production(args.work))
        if args.save:
            save(report, tables)
    except Exception as exc:
        print(f"INCOMPLETE OR MISMATCH: {type(exc).__name__}: {exc}", file=sys.stderr)
        if "upstream initial mismatch" in str(exc) or "official FP32" in str(exc):
            print("Use the same CPU affinity as the original JAX scoring process.", file=sys.stderr)
        return 2
    keys = ("verified", "calls", "frames", "checked_csv_rows", "prior_incomplete_clocks",
            "failures_by_solver", "numerical", "main_results")
    print(json.dumps({k: report[k] for k in keys}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
