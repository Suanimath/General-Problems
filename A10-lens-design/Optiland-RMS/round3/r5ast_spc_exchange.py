"""Virtual seventh-lens growth with an existing lens transferred out.
All terminal designs are regular six-element, real glass systems.
"""

import numpy as np, sys
from r5ast_spc5 import fit, remove, Five, Clock, write, read
from r5ast_spc_kkt import Bad
from r5ast_spc_lift import six_x
from r5ast_spc_select import barrier, sweep, direct_root, reduction
from r5ast_spc_grow import launch, refine


def edges(C, z, target):
    """Thickness and power coordinates with one fixed old gauge."""
    old = 2 * int(target)
    assert len(z) == 50 and C.slot - 6 not in (old, old + 1)
    if C.k % 2:
        # An air insertion split a lens. Transfer the eliminated part to its twin.
        split = C.k // 2
        incoming = 2 * (split + int(target == split))
        if target not in (split, split + 1):
            incoming = 2 * (split + 1)
    else:
        incoming = C.k
    assert old != incoming
    possible = np.setdiff1d(np.arange(14), [old, old + 1, incoming, incoming + 1])
    gauge = possible[abs(z[possible]).argmax()]
    cols = np.setdiff1d(np.r_[0:27, 28], [gauge, old + 1, 14 + old, 14 + incoming])
    P = np.eye(29)[cols]
    P[cols == old, old + 1] = 1.0
    P[(cols >= 14) & (cols < 27)] *= 4.0
    return old, incoming, P


def exchange(C, start, target, clock, phases="paired", short=False):
    x = start.copy()
    old, new, P = edges(C, start, target)
    p0 = start[old] - start[old + 1]
    t0 = start[old + 14]
    t1 = start[new + 14]
    # Distances are reduced lengths. Hold the sum constant on the paired route.
    if phases == "sequential":
        path = [(1.0, 0.0), (1.0, 0.5), (1.0, 0.85), (1.0, 1.0)]
    else:
        path = [
            (t, t)
            for t in ([0.25, 0.55, 0.82, 1.0] if short else [0.08, 0.2, 0.38, 0.58, 0.77, 0.91, 1.0])
        ]
    records = []
    for rise, fall in path:
        d0 = np.zeros(29)
        d0[14 + old] = t0 * (1.0 - fall) - x[14 + old]
        d0[14 + new] = t1 + t0 * rise - x[14 + new]
        d0[old : old + 2] = np.array([0.5, -0.5]) * (p0 * (1.0 - fall) - (x[old] - x[old + 1]))
        contacts = [(old, 1.0 - fall), (new, rise)]
        if C.k % 2:
            contacts.append((C.k, rise))
        out = fit(x, C.slot, P, 4, 14 if short else 23, 4.0, grow=contacts, clock=clock, d0=d0, lm=0.001)
        if out is None:
            raise Bad("transfer failed")
        x, s = out
        records.append(s)
        if s["penalty"] > 20.0:
            raise Bad("transfer lost power")
    x[old + 1] = x[old]
    x[14 + old] = 0.0
    q = remove(x, C.I, C.slot, old)
    z = six_x(q)
    return z, q.ids, q.face + 6, records


def candidate_targets(C):
    stop = (C.slot - 6) // 2
    k = C.k // 2
    ids = np.arange(7)
    if not C.k % 2:
        ids = ids[ids != k]
    ids = ids[ids != stop]
    power = abs(C.x[:14:2] - C.x[1:14:2])
    neighbors = [k, k + 1] if C.k % 2 else [k - 1, k + 1]
    order = [j for j in neighbors if j in ids] + ids[np.argsort(power[ids])].tolist()
    return list(dict.fromkeys(order))


def finish(C, x, target, clock, route="paired", short=False):
    from r5ast_spc5 import physical

    z, I, slot, path = exchange(C, x, target, clock, route, short)
    P = physical(z)
    for level, steps, w, lm in [(4, 30, 5.0, 0.0003), (7, 40, 20.0, 0.00007), (13, 30, 120.0, 0.00001)]:
        out = fit(z, slot, P, level, steps, w, lm=lm, clock=clock)
        if out is None:
            raise Bad("recovery failed")
        z, s = out
        path.append(s)
        if s["penalty"] > 12.0:
            raise Bad("recovery lost target")
    return z, I, slot, path


def audit(src, tag):
    clock = Clock(180)
    a = read(src)["trials"][0]["anchor"]
    info = barrier(a, clock)
    q = Five.load(a["q"])
    results = []
    for k, ratio in [(1, 0.5), (0, 0.1), (2, 0.1), (6, 0.4), (7, 0.5), (8, 0.5), (9, 0.5), (10, 0.4)]:
        try:
            pool, _ = sweep(a, k, ratio, clock, materials=q.ids, info=info)
            if not pool:
                continue
            t = max(pool, key=lambda x: x["astig"])
            C, R = direct_root(a, t, clock)
            if not R["simple"]:
                continue
            red = reduction(C, a, R, info, clock)
        except Bad as e:
            print("root", k, e)
            continue
        for method in ("spc", "schur"):
            for sign in (-1.0, 1.0):
                row = dict(k=k, ratio=ratio, method=method, sign=sign, t=t, root=R, red=red)
                start = clock.used()
                try:
                    x, row["virtual"] = launch(C, a, R, red, method, sign, clock)
                    row["target"] = int(candidate_targets(C)[0])
                    z, I, slot, row["growth"] = finish(C, x, row["target"], clock)
                    z, row["result"] = refine(z, slot, clock)
                    row.update(x=z, I=I, slot=slot)
                    print(
                        k,
                        method,
                        sign,
                        row["result"]["rms_um"],
                        row["result"]["slack"],
                        clock.used() - start,
                    )
                except Bad as e:
                    row.update(reason=str(e))
                    print(k, method, sign, e)
                results.append(row)
                write(tag, dict(src=src, tests=results, clock=clock.report()))
        if len(results) >= 16:
            break
    print(clock.report())


if __name__ == "__main__":
    audit(*sys.argv[1:])
