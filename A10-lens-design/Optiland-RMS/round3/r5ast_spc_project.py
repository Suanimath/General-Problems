"""Finite-pupil compensated transfer test for structural SPC.

Before paying for full branching and homotopy, project finite transfer of a
specific old element onto the physical residual of the null structure. A
new trial must change the ordered material spectrum and survive nonlinear
re-aiming. The transfer value is a ranking statistic, never a valid score.
"""

import numpy as np
from r5ast_spc5 import step, relax, value, host, Five, qc
from r5ast_spc_select import Bad, sweep, direct_root
from r5ast_spc_exchange import edges, candidate_targets


def representatives(pool, old, count=12):
    """Cover bend and dispersion, starting with neighbouring real substitutes."""
    if len(pool) <= count:
        return pool
    mats = np.array([t["mat"] for t in pool])
    spec = qc.G[mats]
    dn = spec[:, 0] - spec[:, 2]
    vec = np.column_stack((spec[:, 1], dn, spec[:, 0] - spec[:, 1] - 0.7 * dn, [t["z"] for t in pool]))
    vec /= np.maximum(vec.std(0), 1.0e-8)
    key = np.array([t["slope_power"] * np.sqrt(max(t["min_cos2"], 0.0)) for t in pool])
    idx = [int(np.argmax(key))]
    for m in old:
        # Match dispersion after eliminating d-index power. Physical normalization
        # uses p=(nd-1)c, so the important chromatic mismatch is (nλ-nd)/(nd-1).
        n = qc.G[m]
        source = (n - n[1]) / (n[1] - 1.0)
        chrom = (spec - spec[:, 1:2]) / (spec[:, 1:2] - 1.0)
        distance = np.sum((chrom - source) ** 2, axis=1)
        distance += (0.001 * (spec[:, 1] - n[1])) ** 2
        distance[distance < 1.0e-20] = np.inf
        if np.any(np.isfinite(distance)):
            idx.append(int(np.argmin(distance)))
    idx = list(dict.fromkeys(idx))
    minimum = np.full(len(pool), np.inf)
    for j in idx:
        minimum = np.minimum(minimum, np.sum((vec - vec[j]) ** 2, axis=1))
    while len(idx) < count:
        j = int(np.argmax(minimum))
        if minimum[j] < 1.0e-12:
            break
        idx.append(j)
        minimum = np.minimum(minimum, np.sum((vec - vec[j]) ** 2, axis=1))
    return [pool[j] for j in idx]


def relaxed(slack, old, new, k, frac):
    out = relax(slack, old, 1.0 - frac)
    out = relax(out, new, frac)
    if k % 2:
        out = relax(out, k, frac)
    return out


def project(C, R, q, clock, rid):
    """Linear solve with exact first-order transfer of two thicknesses and one power."""
    x = C.withcurv(R["b"])
    f = host(C.slot, 4, len(x))
    t = f(x, 26, 5, clock=clock)
    if t is None:
        return []
    y, s = (a.copy() for a in t)
    proposals = []
    for target in candidate_targets(C):
        ids = np.delete(C.I, target)
        if np.max(abs(qc.G[ids] - qc.G[q.ids])) < 1.0e-8:
            continue
        old, new, P = edges(C, x, target)
        d0 = np.zeros(29)
        d0[old : old + 2] = 0.5 * (x[old] - x[old + 1]) * np.array([-1.0, 1.0])
        d0[old + 14] = -x[old + 14]
        d0[new + 14] = x[old + 14]
        # One linear step toward the final allocation. Then trace a finite
        # fraction without the linear approximation, including chief ray aiming.
        work = s.copy()
        work[0] = relaxed(work[0], old, new, C.k, 1.0)
        u = step(y, work, P, 3.0, 0.0003, d0)
        if u is None:
            continue
        delta = d0 + u
        assert (
            max(
                abs(delta[14 + old] + x[14 + old]),
                abs(delta[14 + new] - x[14 + old]),
                abs(x[old] + delta[old] - x[old + 1] - delta[old + 1]),
            )
            < 1.0e-8
        )
        linear = y[0] + delta @ y[1:]
        feas = work[0] + delta @ work[1:]
        linear_cost = value(linear, feas, 3.0) + 0.0003 * (u @ u)
        frac = (0.08, 0.18, 0.32)[rid % 3]
        test = x.copy()
        test[:29] += frac * delta
        v = f(test, 1, 5, clock=clock)
        if v is None:
            continue
        nonlinear_cost = value(v[0][0], relaxed(v[1][0], old, new, C.k, frac), 3.0)
        # Consistent squared RMS units. The nonlinear excess divided by frac²
        # discourages extrapolating a low-cost tangent far past its valid range.
        model = y[0] + frac * (linear - y[0])
        excess = max(0.0, nonlinear_cost - model @ model)
        error = np.linalg.norm(v[0][0] - model)
        energy = linear_cost + excess / (frac * frac)
        if not np.isfinite(energy):
            continue
        proposals.append(
            dict(
                outgoing=int(target),
                cost=float(energy),
                pred=float(linear_cost),
                actual=float(nonlinear_cost),
                frac=frac,
                error=float(error),
                step_norm=float(np.linalg.norm(delta)),
                incoming_power=float(delta[C.k] - delta[C.k + 1]),
                terminal_tuple=tuple(map(int, ids)),
            )
        )
    return sorted(proposals, key=lambda t: t["cost"])


def proposals(a, k, where, kind, clock, info, priority, rng, rid, D):
    q = Five.load(a["q"])
    assert len(q.ids) == 6
    pool, summary = sweep(a, k, where, clock)
    shortlist = representatives(pool, priority)
    record = dict(
        k=k, where=where, round=rid, **summary, representatives=len(shortlist), valid=0, projections=0
    )
    D["slots"].append(record)
    choices = []
    for t in shortlist:
        clock.check()
        try:
            C, R = direct_root(a, t, clock)
        except Bad:
            D["failures"]["root rescore"] += 1
            continue
        if not R["simple"]:
            D["failures"]["identity or stationarity"] += 1
            continue
        record["valid"] += 1
        avail = project(C, R, q, clock, rid)
        record["projections"] += len(avail)
        for z in avail:
            choices.append((C, R, dict(**t, transfer=z)))
    choices.sort(key=lambda triple: triple[-1]["transfer"]["cost"])
    seen = set()
    for C, R, t in choices:
        ids = t["transfer"]["terminal_tuple"]
        if ids in seen:
            continue
        yield C, R, t
        seen.add(ids)
        if len(seen) == 2:
            break
