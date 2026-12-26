"""Keep cost, same-grid, same-reference and physical survival decisions separate."""

from functools import lru_cache
from statistics import median

from contract import BASES, GRIDS, METHODS, PRIMARY, RANDOM, SEEDS, SOLVERS, nominal, prior, require


stats1 = prior("aggregate")
require(stats1.SOLVERS == SOLVERS and stats1.RANDOM == RANDOM, "wrong paired bootstrap seed")
KEY_REFS = (*BASES, "etd2")
PAIRS = tuple((m, ref) for m in METHODS for ref in SOLVERS if m != ref and
              (m == PRIMARY or ref in (*KEY_REFS, PRIMARY, "rk4", "etd2_wide")))


@lru_cache(maxsize=900)
def ratio(x, y):
    r, lo, hi = stats1.paired(x, y)
    faster = sum(u < v for u, v in zip(x, y, strict=True))
    nonincreasing = sum(u <= v for u, v in zip(x, y, strict=True))
    return dict(warm_ratio=r, low=lo, high=hi, faster_repeats=faster, faster_rate=faster/7,
                nonincreasing_repeats=nonincreasing)


def costs_pair(m, ref, gates, costs):
    c, d = costs[m], costs[ref]
    detail = dict(solver=m, base=ref, candidate_gate=gates[m], reference_gate=gates[ref],
                  candidate_status=c[0]["state"], reference_status=d[0]["state"],
                  candidate_bracket=c[0].get("grids"), reference_bracket=d[0].get("grids"),
                  bracketed=False, first_ratio=None, warm_ratio=None, low=None, high=None,
                  faster_repeats=None, faster_rate=None, nonincreasing_repeats=None,
                  lower_first_and_warm=None, registered_conditions=False, both_checks_and_lower=False)
    if not all("seconds" in row for row in (*c, *d)):
        return detail
    first = c[0]["seconds"]/d[0]["seconds"]
    x, y = [tuple(z["seconds"] for z in series[1:]) for series in (c, d)]
    timing = ratio(x, y)
    bracketed = c[0]["state"] == d[0]["state"] == "reached"
    lower = first < 1 and timing["warm_ratio"] < 1
    accepted = bracketed and gates[m] and lower
    detail.update(first_ratio=first, **timing, bracketed=bracketed,
                  lower_first_and_warm=lower if bracketed else None,
                  registered_conditions=accepted, both_checks_and_lower=accepted and gates[ref])
    return detail


def grid_pair(m, ref, n, scores, stats):
    metrics, timing, gates, _ = stats
    left, right = [metrics[k]["runs"][GRIDS.index(n)] for k in (m, ref)]
    finite = not (left["diverged"] or right["diverged"])
    err, other = left["median_errors"][-1], right["median_errors"][-1]
    a, b = [tuple(timing[k, n]["triples"][1:]) for k in (m, ref)]
    times = ratio(a, b)
    time_pass = median(a) <= median(b)
    lhs = nominal(m, n)
    rhs = nominal(ref, n)
    # Exponax gets the strict two-advection allowance; every custom candidate pays I/O.
    bound = 10*(25*n//4) if ref == "exponax" else rhs[2]
    peer = rhs[3] if ref in METHODS else bound
    under = lhs[3] <= bound if bound else None
    under_both_io = lhs[3] <= peer if peer else None
    gains = [scores[ref, n, s]["errors"][-1]-scores[m, n, s]["errors"][-1] for s in SEEDS]
    common = [idx for idx, s in enumerate(SEEDS)
              if not any(scores[k, n, s]["failure"] for k in (m, ref))]
    accuracy = finite and err < other
    exact = accuracy and time_pass
    passes = exact and under if under is not None else None
    passing_repeats = (int(accuracy and under)*times["nonincreasing_repeats"]
                       if under is not None else None)
    return dict(
        solver=m, base=ref, grid=n, candidate_error=err, reference_error=other,
        improvement_pct=100*(1-err/other) if other else None, finite_both=finite,
        survival_candidate=sum(not scores[m, n, s]["failure"] for s in SEEDS)/3,
        survival_reference=sum(not scores[ref, n, s]["failure"] for s in SEEDS)/3,
        median_error_lower=err < other, seed_wins=sum(v > 0 for v in gains),
        seed_losses=sum(v < 0 for v in gains), common_finite=len(common),
        common_finite_wins=sum(gains[i] > 0 for i in common),
        candidate_s=median(a), reference_s=median(b), **times, no_slower=time_pass,
        candidate_core=lhs[2], candidate_with_io=lhs[3], reference_core=rhs[2],
        reference_allowance=bound, reference_peer_with_io=peer,
        core_ratio=lhs[2]/rhs[2] if rhs[2] else None,
        strict_ratio=lhs[3]/bound if bound else None, peer_ratio=lhs[3]/peer if peer else None,
        fft_pass=under, fft_pass_both_io=under_both_io, strong_wall=exact, simultaneous=passes,
        simultaneous_both_io=(exact and under_both_io if peer else None),
        simultaneous_and_gate=(passes and gates[m] if passes is not None else None),
        simultaneous_repeats=passing_repeats,
        simultaneous_rate=passing_repeats/7 if passing_repeats is not None else None)


def rates(scores, stats):
    metrics, timing, gates, costs = stats
    rows = {}
    for m in SOLVERS:
        for n in GRIDS:
            runs = [scores[m, n, s] for s in SEEDS]
            v = metrics[m]["runs"][GRIDS.index(n)]
            alive = [q for q in runs if not q["failure"]]
            hit = sum(q["errors"][-1] <= .1 for q in alive)
            rows[m, n] = dict(solver=m, grid=n, survived=len(alive), survived_rate=len(alive)/3,
                              t4_hit_10pct=hit, t4_hit_rate=hit/3,
                              median_error=v["median_errors"][-1],
                              finite_and_median_hit=not v["diverged"] and v["median_errors"][-1] <= .1,
                              warm_three_s=median(timing[m, n]["triples"][1:]),
                              passed_forward=gates[m], cost_status=costs[m][0]["state"])
    return rows


def assess(scores, stats):
    _, _, gates, costs = stats
    expense = {(m, r): costs_pair(m, r, gates, costs) for m, r in PAIRS}
    side = {(m, r, n): grid_pair(m, r, n, scores, stats) for m, r in PAIRS for n in GRIDS}
    counts = rates(scores, stats)
    return dict(cost_ratios=expense, same_grid=side, rates=counts)


def changed(before, after):
    """Report all threshold and rank changes in the auxiliary FP64 path."""
    keys = dict(cost_ratios=("candidate_status", "reference_status", "candidate_bracket",
                             "reference_bracket", "lower_first_and_warm", "registered_conditions"),
                same_grid=("median_error_lower", "seed_wins", "seed_losses", "simultaneous",
                           "simultaneous_both_io", "simultaneous_and_gate"),
                rates=("passed_forward", "t4_hit_10pct", "finite_and_median_hit"))
    out = []
    for table, fields in keys.items():
        for index, a in before[table].items():
            b = after[table][index]
            for key in fields:
                if a[key] != b[key]:
                    out.append(dict(index=index, key=key, official=a[key], fp64=b[key]))
    return out


def summary(rows):
    return {ref: dict(cost=rows["cost_ratios"][PRIMARY, ref],
                      grid64=rows["same_grid"][PRIMARY, ref, 64])
            for ref in KEY_REFS}
