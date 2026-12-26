"""Read-only independent audit of a finalized Mosaic trajectory and timing bundle."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

# Prevent accidental runtime discovery of an accelerator even in a GPU shell.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false")

import numpy as np
from contract import (Bundle, HERE, GRIDS, SOLVERS, SEEDS, BASES, METHODS, TRIALS,
                      csv_rows, digest, gate, identity, metadata, name, read, require, verify_sources)
from aggregate import additional_ratios, comparisons, make_tables, statistics
from fields import Official, replay


def compare(want, got, label):
    if isinstance(want, dict):
        require(isinstance(got, dict) and set(want) == set(got), ("different keys", label))
        for k in want:
            compare(want[k], got[k], f"{label}/{k}")
    elif isinstance(want, (list, tuple)):
        require(isinstance(got, (list, tuple)) and len(want) == len(got), ("length", label))
        for j, (u, v) in enumerate(zip(want, got, strict=True)):
            compare(u, v, f"{label}[{j}]")
    elif isinstance(want, float):
        require(type(got) in (float, int) and math.isclose(want, got, rel_tol=3e-12, abs_tol=3e-14),
                (label, "mismatched value", want, got))
    elif isinstance(want, bool):
        require(want is got, (label, want, got))
    else:
        require(want == got, (label, want, got))


def compare_sheets(out, sheets):
    keys = {"solver": ("solver",), "runs": ("solver", "grid", "seed"),
            "grids": ("solver", "grid"), "matches": ("solver", "base", "grid"),
            "timing_repeats": ("solver", "repeat")}
    counts = {}
    for label, columns in keys.items():
        rows = csv_rows(out/f"{label}.csv")
        by_key = {tuple(row[c] for c in columns): row for row in rows}
        ref = sheets[label]
        require(len(by_key) == len(rows) == len(ref), ("size or duplicate", label))
        for index, expected in ref.items():
            observed = by_key[tuple(map(str, index))]
            require(set(observed) == set(expected), ("columns", label, index))
            for k, value in expected.items():
                item = observed[k]
                if isinstance(value, float):
                    compare(value, float(item), f"{label}/{index}/{k}")
                else:
                    require(item == ("" if value is None else str(value)),
                            ("CSV mismatch", label, index, k, item, value))
        counts[label] = len(rows)
    return counts


def recorded(bundle, scores, truth, stats, tables, ratios, limit):
    """Read the main team's score tables only after recomputing from raw arrays."""
    gate(bundle)
    metrics, _, gates, cost = stats
    out = bundle.out
    expected_f = {name(*k): v for k, v in scores.items()}
    assessment = read(out/"assessment.json")
    packed = out/"scored_fields.npz"
    require(assessment["forecast"] == digest(out/"complete.json")
            and assessment["fields"] == digest(packed) and assessment["jax"] == "0.12.1",
            "invalid packed score chain")
    # No tolerance on the FP32 official per-frame scores or coarse array identities.
    require(assessment["scores"] == expected_f, "official FP32 scores or array ids differ")
    with np.load(packed, allow_pickle=False) as data:
        labels = {f"target_{s}" for s in SEEDS} | {f[:-4] for f in expected_f}
        require(set(data.files) == labels and len(data.files) == len(labels), "scoring inventory")
        for key in labels:
            a = data[key]
            expected = (identity(truth[int(key[-1])]) if key.startswith("target_")
                        else expected_f[key+".npy"]["coarse"])
            require(a.shape == (4, 64, 64, 1, 2) and a.dtype == np.float32 and identity(a) == expected,
                    ("packed field or target mismatch", key))
    compare(metrics, read(out/"metrics.json"), "metrics")
    compare(gates, assessment["checks"], "refinement")
    compare([{m: cost[m][r] for m in SOLVERS} for r in TRIALS], assessment["cost"], "interpolation")
    compare(dict(calls=1152, repeats=7, primary_cost_ratios=ratios, max_double_difference=limit),
            read(out/"audit.json"), "audit")
    return compare_sheets(out, tables)


def sensitivity(stats, high_stats):
    """A second numerical path can differ at a ranking boundary; report such cases."""
    metrics, _, gates, costs = stats
    other, _, alt_gate, alt_costs = high_stats
    flags = []
    largest = dict(median_error_abs=0., order_abs=0., cost_ratio_abs=0.)
    for m in SOLVERS:
        a, b = metrics[m], other[m]
        largest["order_abs"] = max(largest["order_abs"], abs(a["order"]-b["order"]))
        if gates[m] != alt_gate[m]:
            flags.append([m, "gate"])
        for row, ref in zip(a["runs"], b["runs"], strict=True):
            largest["median_error_abs"] = max(
                largest["median_error_abs"],
                *(abs(v-w) for v, w in zip(row["median_errors"], ref["median_errors"], strict=True)))
        for trial, (x, y) in enumerate(zip(costs[m], alt_costs[m], strict=True)):
            if (x["state"], x.get("grids")) != (y["state"], y.get("grids")):
                flags.append([m, "bracketing", trial])
            elif "seconds" in x:
                largest["cost_ratio_abs"] = max(largest["cost_ratio_abs"],
                                                abs(x["seconds"]/y["seconds"]-1))
    for m in METHODS:
        for ref in BASES:
            for i, n in enumerate(GRIDS):
                def beats(table):
                    return (table[m]["runs"][i]["median_errors"][-1] <
                            table[ref]["runs"][i]["median_errors"][-1])
                if beats(metrics) != beats(other):
                    flags.append([m, ref, "median_t4", n])
                for j, s in enumerate(SEEDS):
                    def seed_margin(table):
                        return (table[ref]["runs"][i]["per_seed"][j]["errors"][-1]
                                - table[m]["runs"][i]["per_seed"][j]["errors"][-1])
                    if np.sign(seed_margin(metrics)) != np.sign(seed_margin(other)):
                        flags.append([m, ref, "seed_t4", n, s])
            if all("seconds" in comparison[k][0] for k in (m, ref)
                   for comparison in (costs, alt_costs)):
                def rank(comparison):
                    u, v = [np.array([x["seconds"] for x in comparison[k]]) for k in (m, ref)]
                    return bool(u[0] < v[0]), bool(np.median(u[1:]) < np.median(v[1:]))
                if rank(costs) != rank(alt_costs):
                    flags.append([m, ref, "cost_rank"])
    return dict(max_difference=largest, decisions_changed=flags)


def run(bundle):
    first = gate(bundle)
    pins = verify_sources(bundle)
    header, hardware, files, clocks, outputs, plans = metadata(bundle, pins)
    scores, alternate, truth, diagnostics = replay(bundle, pins, header, files, outputs)
    stats = statistics(scores, clocks)
    diagnostics["upstream_checks"] = Official(bundle.source, pins).rules(stats, clocks)
    high_stats = statistics({k: dict(errors=alternate[k], failure=v["failure"])
                             for k, v in scores.items()}, clocks)
    metrics, timing, gates, costs = stats
    tables = make_tables(scores, clocks, *stats)
    ratios, primary, strong = comparisons(tables, timing, gates, costs)
    counts = recorded(bundle, scores, truth, stats, tables, ratios,
                      diagnostics["max_difference"]["packed_to_fp64_error"])
    require(gate(bundle) == first, "score bundle changed during audit")

    full = {}
    for m in SOLVERS:
        full[m] = dict(tables["solver"][m,], cost_trials=costs[m], grids={})
        for n in GRIDS:
            cold, *totals = timing[m, n]["triples"]
            full[m]["grids"][n] = dict(
                tables["grids"][m, n], warm_triples_s=totals,
                normalized_each_trial_s=timing[m, n]["normalized"],
                plan_first_s=plans.get((m, n)), seeds=[
                    dict(tables["runs"][m, n, s], independent_fp64=alternate[m, n, s],
                         wall_trials_s=clocks[m, n, s]) for s in SEEDS])
    return dict(verified=True, reference_sha256=bundle.expected_reference, hardware=hardware,
                registered_submission=pins["submission"], final_hashes=first,
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                evidence_sha256={k: digest(HERE/k) for k in ("pins.json", "synthetic_budget.json")},
                pinned_code={k: len(pins[k]) for k in ("local", "upstream", "exponax", "jax_cfd")},
                prior_incomplete_clocks=sorted(p.name for p in bundle.out.glob("interrupted-*.csv")),
                calls=len(clocks)*8, raw_predictions=len(files), frames=len(files)*4,
                checked_csv_rows=counts, diagnostics=diagnostics, numerical=sensitivity(stats, high_stats),
                designated_primary="compact", designated_reference="exponax", primary=primary,
                secondary_cost_ratios=additional_ratios(costs, gates),
                same_grid=strong, solvers=full)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--save", action="store_true", help="Save independent/verification.json")
    options = parser.parse_args()
    try:
        report = run(Bundle.production(options.work))
    except Exception as exc:
        print(f"INCOMPLETE OR MISMATCH: {type(exc).__name__}: {exc}", file=sys.stderr)
        if "upstream initial mismatch" in str(exc) or "official FP32" in str(exc):
            print("Check the original CPU affinity. JAX FFT results here depended on taskset. "
                  "Use the same allowed CPU list as the original scoring process.", file=sys.stderr)
        return 2
    if options.save:
        final = HERE/"verification.json"
        temporary = final.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
        temporary.replace(final)
    highlights = {k: report[k] for k in ("verified", "calls", "frames", "checked_csv_rows",
                                          "prior_incomplete_clocks", "numerical", "primary")}
    highlights.update(failures_by_solver=Counter(x["solver"] for x in report["diagnostics"]["failures"]),
                      secondary_cost_ratios=report["secondary_cost_ratios"],
                      compact_vs_exponax={r["grid"]: r["strong_and_nominal"] for r in report["same_grid"]
                                          if r["solver"] == "compact" and r["base"] == "exponax"})
    print(json.dumps(highlights, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
