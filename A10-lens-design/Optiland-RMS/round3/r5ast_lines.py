"""Exact three-colour Petzval support at fixed outer lenses.

All ratios are formed over the actual binary64 catalog values and
reconstruction report. Their canonical projective slopes let us
enumerate all pairs without determinant cancellations or tolerances.
"""

from fractions import Fraction as Q
from pathlib import Path
from itertools import combinations, permutations
from collections import defaultdict
from decimal import Decimal as D, localcontext
from r5ast_rational import power, space, stack
import json, sys, hashlib


def load(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def catalog():
    source = {**load("glass.json"), **load("runs/q4_catalog.json")["new"]}
    excluded = set(load("excluded.json"))
    aliases = defaultdict(list)
    for name, n in source.items():
        if name not in excluded:
            aliases[tuple(n)].append(name)
    spectra = sorted(aliases)
    assert len(spectra) == 1501
    return [[*map(Q, row)] for row in spectra], [aliases[row] for row in spectra]


def loadsrc(key):
    p = "models/" + key + ".report.json"
    data = load(p)
    z = data["prescription"]["surfaces"]
    n, m = [[Q(a) for a in e["refractive_indices_FdC"]] for e in data["geometry"]["elements"][3:5]]
    c, d, e, f = [1 / Q(r["radius_mm"]) for r in z[6:10]]
    t, g, h = [Q(r["thickness_after_mm"]) for r in z[6:9]]
    a, b = n[1], m[1]
    M = stack(
        power((a - 1) * c),
        space(t / a),
        power((1 - a) * d),
        space(g),
        power((b - 1) * e),
        space(h / b),
        power((1 - b) * f),
    )
    alpha = c - d
    beta = e - f
    target = tuple(alpha * (1 - 1 / x) + beta * (1 - 1 / y) for x, y in zip(n, m))
    return data, sha(p), M, target, n, m


def incidence(pts, target):
    F, d, C = target
    assert d
    lines = defaultdict(list)
    zero = []
    slopes = []
    for i, (f, a, c) in enumerate(pts):
        dx = f * d - a * F
        dy = c * d - a * C
        if not dx and not dy:
            zero.append(i)
            slopes.append(None)
            continue
        slope = dx / dy if dy else "vertical"
        slopes.append(slope)
        lines[slope].append(i)
    pairs = {tuple(sorted(p)) for g in lines.values() for p in combinations(g, 2)}
    for i in zero:
        for k in range(len(pts)):
            if i != k:
                pairs.add(tuple(sorted((i, k))))
    nonzero = [j for j in lines if j != "vertical"]
    finite = sorted(nonzero)
    spacing = min((v - u for u, v in zip(finite, finite[1:])), default=Q(0))
    return sorted(pairs), dict(
        classes=len(lines),
        singles=len(zero),
        pairs=len(pairs),
        largest=max(map(len, lines.values())),
        distinct_slope_separation=float(spacing),
    )


def diffs(P, u, v):
    for i, j in combinations(range(3), 2):
        det = u[i] * v[j] - v[i] * u[j]
        if not det:
            continue
        a = (P[i] * v[j] - P[j] * v[i]) / det
        b = (u[i] * P[j] - u[j] * P[i]) / det
        assert all(a * x + b * y == p for p, x, y in zip(P, u, v))
        return a, b
    return None


def dec(q):
    return D(q.numerator) / D(q.denominator)


def roots(M, n, m, alph, beta):
    A, B, C, H = M
    T = 2 - A - H - B * ((n - 1) * alph + (m - 1) * beta)
    L = (m - n) * (1 - A) + (n - 1) * T - B * (m - n) * (n - 1) * alph
    disc = L * L - 4 * (m - 1) * (n - 1) * T
    q = dict(T=float(T), linear=float(L), discriminant=float(disc), solutions=[])
    if T < 0 or disc < 0:
        return q
    assert T > 0 and B and n != m
    with localcontext() as ctx:
        ctx.prec = 65
        n, m, A, B, C, H, T, L, disc = map(dec, (n, m, A, B, C, H, T, L, disc))
        values = []
        for sg in (-1, 1):
            z = (L + sg * disc.sqrt()) / (2 * (m - 1))
            s = T / (z * z)
            r = 1 - z
            assert 1 + r * s != 0
            p4 = (r - A) / B
            K = z * (1 + r * s) / B
            p5 = (1 - H - z * s) / B
            c4 = p4 / (n - 1)
            cm = K / (m - n)
            c5 = p5 / (1 - m)
            t4 = n * B * s / (1 + r * s)
            t5 = m * B / (1 + r * s)
            err = max(abs(c4 - cm - dec(alph)), abs(cm - c5 - dec(beta)))
            assert err < D("1e-56")
            vals = [r, s, c4, cm, c5, t4, t5]
            values.append(vals)
            q["solutions"].append(
                dict(sign=sg, rho=str(r), s=str(s), shape=[str(t) for t in vals[2:]], max_error=str(err))
            )
        r, s = values[0][:2]
        R, W = values[-1][:2]
        eta = (n - 1) / (m - 1)
        assert abs(s * W * eta * eta - 1) < D("1e-55") and abs(R - (1 - eta * (1 - r) * s)) < D("1e-55")
    return q


def run(tag="r5ast_lines", key="f4n1"):
    data, sig, M, P, n, m = loadsrc(key)
    catalogue, aliases = catalog()
    pts = [[1 - 1 / x for x in g] for g in catalogue]
    known = [catalogue.index(g) for g in (n, m)]
    pairs, stats = incidence(pts, P)
    assert tuple(sorted(known)) in pairs
    trials = []
    for pair in pairs:
        for i, j in permutations(pair):
            delta = diffs(P, pts[i], pts[j])
            q = dict(i=i, j=j, glass=[aliases[i], aliases[j]])
            if delta is not None:
                q.update(
                    roots(M, catalogue[i][1], catalogue[j][1], *delta), diff=[float(v) for v in delta]
                )
            else:
                q.update(singular=True)
            trials.append(q)
    meta = dict(
        key=key,
        release_digest=sig,
        sources={p: sha(p) for p in ("glass.json", "runs/q4_catalog.json", "excluded.json")},
        matrix=[float(x) for x in M],
        petzval=[float(x) for x in P],
        catalogue=len(pts),
        total_unordered=len(pts) * (len(pts) - 1) // 2,
        anchor=known,
        statistics=stats,
        cases=trials,
    )
    assert tag.startswith("r5ast_")
    Path("runs/" + tag + ".json").write_text(json.dumps(meta, indent=1) + "\n")
    print("projective", stats, flush=True)
    for v in trials:
        print(
            "ordered",
            v["glass"],
            v.get("discriminant"),
            [[round(float(w), 8) for w in row["shape"]] for row in v.get("solutions", [])],
            flush=True,
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
