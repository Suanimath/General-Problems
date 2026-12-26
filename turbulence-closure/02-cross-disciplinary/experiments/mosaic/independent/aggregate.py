"""Aggregate sealed arrays and raw stopwatch readings. No ledger or runner imports."""

from functools import lru_cache
from math import exp, isfinite, log, log2
from statistics import median

import numpy as np
from contract import GRIDS, SEEDS, SOLVERS, BASES, METHODS, RANDOM, TRIALS, nominal, require


def crossing(points):
    """Mosaic's first passing grid in resolution order, skipping invalid runs."""
    good = [(n, e, s) for n, e, s, fail in sorted(points)
            if not fail and s is not None and isfinite(s) and isfinite(e)]
    if not good:
        return dict(state="diverged")
    for pos, (n, e, seconds) in enumerate(good):
        if e > 0.10:
            continue
        if pos == 0:
            return dict(state="coarsest", grids=[n], seconds=seconds)
        previous, error0, time0 = good[pos-1]
        weight = log(error0/.1) / log(error0/e) if e else 1.
        return dict(state="reached", grids=[previous, n],
                    seconds=exp((1-weight)*log(time0)+weight*log(seconds)))
    return dict(state="not_reached", best=min(p[1] for p in good))


@lru_cache(maxsize=1)
def indices():
    return np.random.Generator(np.random.PCG64(RANDOM)).integers(0, 7, (20_000, 7))


@lru_cache(maxsize=80)
def boot(values):
    require(len(values) == 7 and all(v > 0 for v in values), "incomplete paired clock")
    return np.partition(np.asarray(values)[indices()], 3, axis=1)[:, 3]


def paired(left, right):
    """Resample whole rounds, divide their medians, then linearly interpolate ranks."""
    ratios = np.sort(boot(tuple(left))/boot(tuple(right)))

    def quantile(q):
        pos = q*(len(ratios)-1)
        i = int(pos)
        return float(ratios[i]+(pos-i)*(ratios[i+1]-ratios[i]))

    return median(left)/median(right), quantile(.025), quantile(.975)


def per_grid(m, n, scores, times):
    failures = [scores[m, n, s]["failure"] for s in SEEDS]
    curves = [scores[m, n, s]["errors"] for s in SEEDS]
    middle = list(map(median, zip(*curves, strict=True)))
    durations = [times[m, n, s] for s in SEEDS]
    triples = [sum(clock) for clock in zip(*durations, strict=True)]
    warm = [d for d, f in zip(durations[1:], failures[1:], strict=True) if not f]
    normalized = [median(d[r] for d in warm)/4 if warm else None for r in TRIALS]
    entries = [dict(seed=s, seconds=durations[j][0], failure=failures[j], errors=curves[j])
               for j, s in enumerate(SEEDS)]
    record = dict(grid=n, dt=.64/n, per_seed=entries, median_errors=middle, diverged=any(failures),
                  seconds_per_time=normalized[0])
    return record, dict(triples=triples, normalized=normalized)


def statistics(scores, clocks):
    metrics, timing, gates, costs = {}, {}, {}, {}
    for m in SOLVERS:
        runs = []
        for n in GRIDS:
            row, timing[m, n] = per_grid(m, n, scores, clocks)
            runs.append(row)
        a, b = runs[1]["median_errors"][0], runs[3]["median_errors"][0]
        require(a > 0 and b > 0, ("undefined refinement ratio", m))
        order = .5*log2(a/b)
        gates[m] = order >= .8 and not any(row["diverged"] for row in runs[1:])
        metrics[m] = dict(times=[1, 2, 3, 4], seeds=list(SEEDS), coarse_grid=64, runs=runs,
                          error=runs[-1]["median_errors"][-1], order=order, valid=True)
        costs[m] = [crossing((q["grid"], q["median_errors"][-1],
                              timing[m, q["grid"]]["normalized"][trial], q["diverged"])
                             for q in runs) for trial in TRIALS]
        require(len({c["state"] for c in costs[m]}) == 1, "repetition-dependent accuracy")
    return metrics, timing, gates, costs


def time_columns(values):
    return {f"t{j}": val for j, val in enumerate(values, start=1)}


def warm_costs(costs, m):
    return [t["seconds"] for t in costs[m][1:]] if "seconds" in costs[m][0] else None


def make_tables(scores, clocks, metrics, timing, gates, costs):
    """Expected keyed CSV rows, including the individual measurements behind each comparison."""
    sheets = {k: {} for k in ("solver", "grids", "runs", "matches", "timing_repeats")}
    for m in SOLVERS:
        c = costs[m][0]
        w = warm_costs(costs, m)
        sheets["solver"][m,] = dict(
            solver=m, passed=gates[m], order=metrics[m]["order"], error=metrics[m]["error"],
            status=c["state"], cost_s=c.get("seconds"), warm_median_s=median(w) if w else None,
            low_s=min(w) if w else None, high_s=max(w) if w else None)
        for r, item in enumerate(costs[m]):
            sheets["timing_repeats"][m, r] = dict(solver=m, repeat=r, state=item["state"],
                                                   seconds=item.get("seconds"))
        for row in metrics[m]["runs"]:
            n = row["grid"]
            cold, *totals = timing[m, n]["triples"]
            rhs, pad, core, with_io = nominal(m, n)
            sheets["grids"][m, n] = dict(
                solver=m, grid=n, steps=25*n//4, rhs=rhs, quadrature=pad, core_fft=core,
                with_io_fft=with_io, diverged=row["diverged"], **time_columns(row["median_errors"]),
                seconds_per_time=row["seconds_per_time"], cold_three_s=cold,
                warm_three_s=median(totals), all_warm_seconds=sum(totals))
            for s in SEEDS:
                trace = scores[m, n, s]
                first, *warm = clocks[m, n, s]
                sheets["runs"][m, n, s] = dict(
                    solver=m, grid=n, seed=s, failed=bool(trace["failure"]),
                    **time_columns(trace["errors"]), first_s=first, warm_s=median(warm))

    pairs = sheets["matches"]
    for m in METHODS:
        for ref in (*BASES, "rk4", "etd2", "etd2_wide"):
            if m == ref:
                continue
            for n in GRIDS:
                x = sheets["grids"][m, n]["t4"]
                y = sheets["grids"][ref, n]["t4"]
                gains = [scores[ref, n, s]["errors"][-1]-scores[m, n, s]["errors"][-1]
                         for s in SEEDS]
                ratio, lo, hi = paired(timing[m, n]["triples"][1:], timing[ref, n]["triples"][1:])
                lhs, rhs = nominal(m, n)[2], nominal(ref, n)[2]
                pairs[m, ref, n] = dict(
                    solver=m, base=ref, grid=n, candidate=x, reference=y,
                    improvement_pct=(1-x/y)*100, wins=sum(g > 0 for g in gains),
                    losses=sum(g < 0 for g in gains), min_gain=min(gains), max_gain=max(gains),
                    wall_ratio=ratio, low=lo, high=hi, core_ratio=lhs/rhs if rhs else None,
                    vs_two_advections=lhs/(10*(25*n//4)) if ref == "exponax" else None)
    return sheets


def comparisons(sheets, timing, gates, costs):
    """Separate official gate, cost target, and same-grid strong conditions."""
    raw_ratios, primary = {}, {}
    for ref in BASES:
        x, y = warm_costs(costs, "compact"), warm_costs(costs, ref)
        if x and y:
            ratio, lo, hi = paired(x, y)
            raw_ratios[ref] = dict(warm_ratio=ratio, low=lo, high=hi)
            first = costs["compact"][0]["seconds"]/costs[ref][0]["seconds"]
            decisive = all(costs[m][0]["state"] == "reached" for m in ("compact", ref))
            loo = [median(x[:i]+x[i+1:])/median(y[:i]+y[i+1:]) for i in range(7)]
            primary[ref] = dict(
                first_ratio=first, **raw_ratios[ref], compact_gate=gates["compact"],
                reference_gate=gates[ref], both_bracketed=decisive,
                lower_both=bool(first < 1 and ratio < 1),
                unambiguous_success=bool(decisive and gates["compact"] and first < 1 and ratio < 1),
                cheaper_repeats=sum(a < b for a, b in zip(x, y, strict=True)),
                omit_one_ratio_range=[min(loo), max(loo)])
        else:
            primary[ref] = dict(compact_state=costs["compact"][0]["state"],
                                reference_state=costs[ref][0]["state"],
                                compact_gate=gates["compact"], reference_gate=gates[ref],
                                both_bracketed=False,
                                unambiguous_success=False if not x or not gates["compact"] else None)

    strong = []
    for (m, ref, n), row in sheets["matches"].items():
        if ref not in BASES:
            continue
        finite = not any(sheets["grids"][k, n]["diverged"] for k in (m, ref))
        time_ok = row["wall_ratio"] <= 1
        better = row["candidate"] < row["reference"]
        entry = dict(row, finite_both=finite, median_error_better=better,
                     warm_median_no_slower=time_ok, strong_wall=finite and time_ok and better,
                     faster_rounds=sum(a < b for a, b in zip(
                         timing[m, n]["triples"][1:], timing[ref, n]["triples"][1:], strict=True)))
        if ref == "exponax":
            io = nominal(m, n)[3]/(10*(25*n//4))
            entry.update(with_io_vs_ten=io,
                         strong_and_nominal=entry["strong_wall"] and row["core_ratio"] <= 1,
                         strong_and_ten=entry["strong_wall"] and row["vs_two_advections"] <= 1,
                         strong_and_ten_including_io=entry["strong_wall"] and io <= 1)
        strong.append(entry)
    return raw_ratios, primary, strong


def additional_ratios(costs, gates):
    """Secondary cost comparisons, restricted to pairs with proper brackets and valid runs."""
    result = {}
    for m in METHODS:
        for ref in BASES:
            if not all(gates[k] and costs[k][0]["state"] == "reached" for k in (m, ref)):
                continue
            x, y = warm_costs(costs, m), warm_costs(costs, ref)
            ratio, lo, hi = paired(x, y)
            result.setdefault(m, {})[ref] = dict(
                first=costs[m][0]["seconds"]/costs[ref][0]["seconds"],
                warm=ratio, low=lo, high=hi,
                cheaper_repeats=sum(a < b for a, b in zip(x, y, strict=True)))
    return result
