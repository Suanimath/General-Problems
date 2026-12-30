"""Extended screen for a positive K branch under exact X,Y,ABCD.
All trims are necessary conditions. Persist unresolved boxes explicitly.
"""

from pathlib import Path
import json, sys, time
from collections import Counter
from r5ast_snell import witnesses, gate
from r5ast_interval import I, Q, setup, step, Nonpropagating
from r5ast_lines import loadsrc


def constants(key):
    rep, sig, M, pet, N, W = loadsrc(key)
    c = [1 / Q(v["radius_mm"]) for v in rep["prescription"]["surfaces"]]
    t = [Q(v["thickness_after_mm"]) for v in rep["prescription"]["surfaces"]]
    x = c[6] - c[7]
    y = c[8] - c[9]
    n, m = N[1], W[1]
    A, B, C, D = M
    a = A + B * (n - 1) * x
    d = D + B * (m - 1) * y
    G = B * (2 - a - d) / (1 - a * d)
    length = Q(80) - sum(t[:6]) - sum(t[9:]) + t[-1] - 10
    vals = (a, d, B, n, m, x, y, length, G, (1 - a * d) / B)
    return tuple(map(I.exact, vals))


def clip_values(optics, rays, q, t):
    a, d, B, n, m, x, y, length, G, rate = optics
    # Lower bound on necessary common clear radius via any incident ray.
    radius = 0.0
    traced = []
    for j, (h, u, w, N) in enumerate(rays):
        try:
            z, v, f, point = step(h, u, w, -q, 1.0, N, 0.0)
        except Nonpropagating:
            return None
        except ArithmeticError:
            continue
        radius = max(radius, point.lo, -point.hi)
        traced.append((j, z, v, f, N))
    c = q + x
    if (c * radius).lo >= 1.0:
        return None
    try:
        R = I(radius).sq()
        delta = c * R / (1.0 + (1.0 - c.sq() * R).root()) - q * R / (1.0 + (1.0 - q.sq() * R).root())
        t = I(max(t.lo, (1.0 + delta).lo), t.hi)
    except ArithmeticError:
        pass
    if t.lo > t.hi:
        return None
    return t, traced


def one(optics, rows, traced, alpha, g, T):
    a, d, B, n, m, x, y, length, G, rate = optics
    c = -(alpha + x)
    p = (n - 1.0) * (alpha + x)
    P = 1.0 - a + (B - g) * p
    if P.hi <= 0.0:
        return "P"
    P = I(max(P.lo, 0.0), P.hi)
    H = (G - g) * rate
    if H.hi <= 0.0:
        return "T"
    H = I(max(0.0, H.lo), H.hi)
    W = P * ((B - d * g) * p + d - 1.0) + (1.0 - g * p) * H
    if W.hi <= 0.0:
        return "thickness"
    W = I(max(W.lo, 0.0), W.hi)
    u = n * (B - g) * H
    v = m * (B - g) * P.sq()
    if (u - T.lo * W).hi < 0.0 or (u - T.hi * W).lo > 0.0:
        return "CT4"
    if (v - 2.0 * W).hi < 0.0:
        return "CT5"
    if (u + v - (length - g) * W).lo > 0.0:
        return "TTL"
    if P.lo <= 0.0 or W.lo <= 0.0:
        return None
    t4 = u / W
    t4 = I(max(t4.lo, T.lo), min(t4.hi, T.hi))
    if t4.lo > t4.hi:
        return "CT4"
    t5 = v / W
    t5 = I(max(t5.lo, 2.0), min(t5.hi, (length - g - t4).hi))
    if t5.lo > t5.hi:
        return "CT5"
    c9 = (d - 1.0 + H / P) / ((m - 1.0) * (B - g))
    c10 = c9 - y
    for j, z, v, f, N in traced:
        k = j % 3
        wave = (0, 2, 1)[k]
        r = rows[wave]
        M = r[8][2]
        try:
            Y, U, F, H8 = step(z + t4 * v / f, v, f, c, N, 1.0, g)
            Y, U, F, H9 = step(Y, U, F, c9, 1.0, M, t5)
            Y, U, F, H10 = step(Y, U, F, c10, M, 1.0, r[9][3])
            Y, U, F, H11 = step(Y, U, F, *r[10])
            Y, U, F, H12 = step(Y, U, F, *r[11])
            # Strict E5/E6 interference at the minimum required radius.
            s5 = max(0.0, H9.lo, -H9.hi, H10.lo, -H10.hi)
            s6 = max(0.0, H11.lo, -H11.hi, H12.lo, -H12.hi)
            R = I(min(s5, s6)).sq()

            def sag(c):
                return c * R / (1.0 + (1.0 - c.sq() * R).root())

            free = r[9][3] + sag(r[10][0]) - sag(c10)
            if free.hi < 0.0:
                return "S10-S11"
        except Nonpropagating:
            return "Snell"
        except ArithmeticError:
            pass
    return None


def run(tag="r5ast_positive", key="f4n1", level="8", extra="8"):
    t = time.monotonic()
    optics = constants(key)
    rays, x, alpha, root, data = witnesses(key)
    rows = setup(key)[0]
    full = I(0.0, optics[-2].hi)
    todo = [(alpha.lo, alpha.hi, 0)]
    result = []
    uncertain = []
    counts = Counter()
    while todo:
        lo, hi, k = todo.pop()
        q = I(lo, hi)
        possible, j, reason, V, details = gate(rays, x, q)
        panel = clip_values(optics, rays, q, V) if possible else None
        if panel is None:
            counts["gate"] += 1
            result.append([lo, hi, full.lo, full.hi, "gate", j])
            continue
        V, traced = panel
        reject = one(optics, rows, traced, q, full, V)
        if reject is None and k < int(level):
            m = 0.5 * (lo + hi)
            todo.extend([(m, hi, k + 1), (lo, m, k + 1)])
            continue
        actions = [(full.lo, full.hi, 0)]
        while actions:
            a, b, d = actions.pop()
            why = one(optics, rows, traced, q, I(a, b), V)
            if why is None and d < int(extra):
                m = 0.5 * (a + b)
                actions.extend([(m, b, d + 1), (a, m, d + 1)])
                continue
            row = [lo, hi, a, b, why or "live", j]
            result.append(row)
            counts[row[4]] += 1
            if not why:
                uncertain.append(row)
    # Cross-check the rectangular cover exactly as binary rationals.
    area = sum((Q(row[1]) - Q(row[0])) * (Q(row[3]) - Q(row[2])) for row in result)
    assert area == (Q(alpha.hi) - Q(alpha.lo)) * (Q(full.hi) - Q(full.lo))
    data.update(
        g=[full.lo, full.hi],
        level=int(level),
        extra=int(extra),
        counts=dict(counts),
        rows=len(result),
        live=len(uncertain),
        elapsed=time.monotonic() - t,
    )
    print(
        "positive",
        data["counts"],
        len(result),
        len(uncertain),
        uncertain[:1],
        uncertain[-1:],
        data["elapsed"],
        flush=True,
    )
    assert tag.startswith("r5ast_")
    Path("runs/" + tag + "_boxes.json").write_text(json.dumps(result, allow_nan=False))
    Path("runs/" + tag + ".json").write_text(json.dumps(data, indent=1, allow_nan=False))


if __name__ == "__main__":
    run(*sys.argv[1:])
