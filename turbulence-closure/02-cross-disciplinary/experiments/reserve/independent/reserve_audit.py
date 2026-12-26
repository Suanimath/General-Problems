"""Offline CPU audit of the sealed reserve window. No download or simulation."""
from __future__ import annotations

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from reserve_checks import (CASE, CONTROLS, EXPERIMENTS, HERE, RESERVE, SWEEP, TRANSPORT,
                            archive, check, clock, costs_csv, digest, np, rows)
from reserve_fields import Physical, recovered, reduce, source
from audit_stats import contrasts, summary
from audit_sweep import ATOL, RTOL, Checks, KEYS
from sweep_contract import DRAWS
from sweep_scores import marginal, pairs

KEYS.update(frontier=("tag",), decision=("tag", "base"))


def registration(contrasts_table):
    for base, row in contrasts_table.items():
        registered = base in CONTROLS
        joint = (registered and row["within"] and row["candidate_failed"] == 0
                 and row["base_failed"] > 0 and row["exact_two_sided"] < .025
                 and row["common"] > 0 and row["low975"] > 0.)
        row.update(registered=registered, meets_joint=bool(joint))
    return all(contrasts_table[c]["meets_joint"] for c in CONTROLS)


def frontier(methods):
    """Only fully surviving methods may dominate another deployment."""
    budgets = ("wall_s", "device_s", "fft_units")
    pool = {m for m, r in methods.items() if not r["failed"] and r["scored"]}
    result = []
    for m, row in methods.items():
        def rank(other):
            v = methods[other]
            return (v["log_E"], *(v[k] for k in budgets), other)
        eligible = sorted((other for other in pool
                           if all(methods[other][k] <= row[k] for k in budgets)), key=rank)
        lower = [t for t in eligible if t != m and (m not in pool or
                 (methods[t]["log_E"] <= row["log_E"] and
                  any(methods[t][k] < row[k] for k in (*budgets, "log_E"))))]
        best = eligible[0] if eligible else None
        check(row["frontier"] == (m in pool and not lower), "inconsistent frontier")
        row["best_within"] = best
        result.append(dict(tag=m, successful=row["successful"], scored=row["scored"],
                           log_E=row["log_E"] if m in pool else None,
                           **{k: row[k] for k in budgets}, n_available=len(eligible),
                           best_within=best, best_error=methods[best]["log_E"] if best else None,
                           better=" ".join(lower), frontier=row["frontier"]))
    return result


def recompute(case, folder, cache, header, cfg, jobs, cost, failed, track, times,
              stream, seal, side, reps=DRAWS):
    grid = Physical(case.n, case.cells)
    sp, st, observed, refs, duplicates = source(case, grid, stream, header, seal, side)
    good = np.ones(case.count, bool)
    data = {"public": reduce(case, grid, sp, st, observed, observed, ~good)}
    masks = {"public": ~good, **failed}
    s0, t0 = sp[0].copy(), st[0].copy()
    n_missing, peak = 0, np.zeros(2)
    del sp, st
    for tag, job in jobs.items():
        try:
            s, a, one, max_diff, missing = recovered(
                case, grid, cache, job, track[tag], times[tag], s0, t0)
            data[tag] = reduce(case, grid, s, a, one, observed, failed[tag])
            n_missing += missing
            peak = np.maximum(peak, max_diff)
            del s, a, one
        except (ValueError, KeyError, OSError) as error:
            raise ValueError(f"reserve/{tag}: {error}") from error
    losses, tables = marginal(case, data, masks, track)
    tags = {t: dict(pulse=clock(j)[1]) for t, j in jobs.items()}
    tables.update(pairs(case, tags, cfg, losses, masks, cost, times, reps=reps))
    # Reuse the transport independent bootstrap (direct indices), distinct from
    # sweep_scores.pairs (multiplicities). Do not draw missing tracks as zeros.
    scores = {t: losses[t] for t in jobs}
    primary = cfg["primary"]
    metrics = summary(case, scores, failed, cost, good)
    vs = contrasts(case, primary, scores, failed, cost, good)
    passed = registration(vs)
    tables.update(cost=costs_csv(case, rows(folder/"setup.csv"), cost),
                  reference=refs, frontier=frontier(metrics),
                  decision=[dict(tag=primary, base=t, **r) for t, r in vs.items()])
    result = dict(group=case.name, primary=primary, trajectories=case.count,
                  observations=[0, case.horizon], scored=[case.burn, case.horizon],
                  method_count=len(jobs), blocks=len(jobs)*len(case.chunks()),
                  censored_samples=n_missing, duplicate_initial_pairs=duplicates,
                  first_max_shell=peak[0], first_max_moment=peak[1],
                  first_physical_errors_max_difference=grid.cross.tolist(),
                  physical_moment_max_difference=grid.worst.tolist(),
                  ifft_imaginary_max=grid.reality, methods=metrics, primary_vs=vs,
                  both_registered_pass=passed, draws=DRAWS,
                  rtol=RTOL, atol=ATOL)
    return result, tables, data


def compare(folder, case, data, tables):
    tests = Checks()
    path = folder/"statistics.npz"
    expected = {tag+"_"+k: value for tag, stats in data.items() for k, value in stats.items()}
    expected["available"] = np.ones(case.count, bool)
    check(digest(path) == (folder/"statistics.sha256").read_text().split()[0],
          "published statistics digest mismatch")
    with np.load(path, allow_pickle=False) as archive:
        check(set(archive.files) == set(expected), "statistics roster")
        for k, value in expected.items():
            actual = archive[k]
            check(actual.dtype == value.dtype, ("statistics dtype", k))
            if k == "available":
                check(np.array_equal(value, actual), "unexpected missing public reference")
            else:
                tests.array(k, value, actual)
    hashes = {"statistics.npz": digest(path)}
    for name, table in tables.items():
        p = folder/(name+".csv")
        archive = rows(p)
        hashes[p.name] = digest(p)
        tests.table(name, table, archive)
        if name == "reference":
            for row in archive:
                for k in ("max_field", "max_moment", "max_shell"):
                    check(np.isfinite(float(row[k])) and float(row[k]) >= 0.,
                          ("invalid main projection discrepancy", row["trajectory"], k))
    small = [r for r in tables["pairs"] if abs(r["reference"]) <= ATOL]
    return dict(mismatches=tests.count(), sections=dict(tests.stats), examples=tests.examples,
                tiny_pair_denominators=len(small),
                denominator_examples=[{k: q[k] for k in ("tag", "base", "metric", "reference")}
                                       for q in small[:6]],
                checked_rows={k: len(v) for k, v in tables.items()}, checked_hashes=hashes)


def opened(work, spool):
    """This interface only iterates a local verified member. No HTTP entry point."""
    sys.path.insert(0, str(EXPERIMENTS))
    from reserve.source import iter_trajectories, verified_info
    info = verified_info(work, spool=spool)
    check(info["crc32"] == "425038a7" and info["uncompressed_bytes"] == 3932160128
          and info["shape"] == [30, 500, 256, 256] and info["dtype"] == "<f4"
          and info["fortran_order"] is False, "unexpected archive member")
    return iter_trajectories(work, spool=spool), info


def audit(work, spool, folder, lock, cache, pinned=None):
    spec, cfg, jobs, costs, failed, track, times, provenance = archive(folder, lock, CASE, pinned)
    stream, metadata = opened(work, spool)
    report, tables, data = recompute(CASE, folder, cache, spec, cfg, jobs, costs, failed,
                                     track, times, stream, metadata, 256)
    # No published observable or comparison is read before this point.
    report.update(compare(folder, CASE, data, tables))
    report["status"] = "ok" if not report["mismatches"] else "mismatch"
    report["provenance"] = provenance
    code = ([HERE/k for k in ("reserve_audit.py", "reserve_checks.py", "reserve_fields.py", "PLAN.md")]
            + [TRANSPORT/k for k in ("audit_ledger.py", "audit_stats.py")]
            + [SWEEP/k for k in ("sweep_contract.py", "sweep_fields.py", "sweep_scores.py",
                                 "audit_sweep.py")])
    report["independent_sha256"] = {str(k.relative_to(EXPERIMENTS)): digest(k) for k in code}
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path, help="local verified catalogue root")
    p.add_argument("--spool", required=True, type=Path, help="local verified spool parent")
    p.add_argument("--cache", required=True, type=Path, help="directory with tag-NNN.npz files")
    p.add_argument("--folder", type=Path, default=RESERVE/"results"/"reserve")
    p.add_argument("--lock", type=Path, default=RESERVE/"locked"/"reserve.json")
    p.add_argument("--pinned", help="optionally require a given lock SHA-256")
    p.add_argument("--out", type=Path, help="optional JSON file (default stdout)")
    args = p.parse_args()
    report = audit(**{k: v for k, v in vars(args).items() if k != "out"})
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda x: x.item())+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(args.out)
        print(report["status"], report["primary"], "blocks", report["blocks"],
              "both_registered_pass", report["both_registered_pass"],
              "mismatches", report["mismatches"])
    else:
        print(text, end="")
    if report["mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
