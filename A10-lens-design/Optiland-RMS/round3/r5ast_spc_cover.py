"""Independent checker of rounded first-order material/geometry model cuts.

Only the Gram matrix, the catalogue, the band archives, and the anchor enter
this arithmetic. The saved floating oracle scores never enter a comparison.
Run from round3 with r5ast_run.sh TAG r5ast_spc_cover.py Init End.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

D = 10**12
THRESHOLD = 13235480000
GEO = 23
NL = 6
COLS = 41
BANDS = ("0", "1", "2", "3a", "3b", "3c", "4", "5", "6", "7", "8")


def read(path):
    return json.loads(Path(path).read_text())


def saved(name):
    return read(f"runs/r5ast_v8{name}.json")


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def scaled(x):
    """ECMAScript Math.round(x*1e12), including negative ties."""
    p, q = (float(x) * D).as_integer_ratio()
    return (2 * p + q) // (2 * q)


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def adjugate(H):
    # Verify all leading minors and the inverse by multiplication.
    idx = range(GEO)
    T = [row[:GEO] + [int(i == j) for j in idx] for i, row in enumerate(H[:GEO])]
    prev = 1
    for k in idx:
        pivot = T[k][k]
        check(pivot > 0, "nonpositive principal minor")
        for i in idx:
            if i == k:
                continue
            r = T[i][k]
            for j in range(2 * GEO):
                if j == k:
                    continue
                v, left = divmod(pivot * T[i][j] - r * T[k][j], prev)
                check(left == 0, "Bareiss remainder")
                T[i][j] = v
            T[i][k] = 0
        prev = pivot
    adj = [row[GEO:] for row in T]
    for i, j in itertools.product(idx, repeat=2):
        check(dot(adj[i], H[j][:GEO]) == prev * (i == j), "adjugate mismatch")
    return prev, adj


def paths(which):
    if which == "Init":
        return [
            (
                "InitWideTree6"
                if h == "6"
                else "InitBandTree2Final"
                if h == "2"
                else "InitBandTree" + h
            )
            for h in BANDS
        ]
    check(which == "End", "use Init or End")
    return ["BandTree" + h for h in BANDS]


def verify(which):
    start = time.process_time()
    values = {**read("glass.json"), **read("runs/q4_catalog.json")["new"]}
    excluded = read("excluded.json")
    names = list(values)
    unique = {}
    for j, name in enumerate(names):
        if name not in excluded:
            unique.setdefault(tuple(values[name]), j)
    ids = tuple(unique.values())
    check(len(ids) == 1501, "different catalogue")
    G = [tuple(map(scaled, v)) for v in values.values()]
    data = saved("Gram" + which)["data"][0]
    gram = data["integerGram"]
    check(gram["D"] == D and gram["rows"] == 900, "Gram shape")
    B = [list(map(int, row)) for row in gram["B"]]
    check(len(B) == COLS + 1 and all(len(row) == i + 1 for i, row in enumerate(B)), "Gram triangle")
    g = [row[0] for row in B[1:]]
    H = [[B[max(i, j) + 1][min(i, j) + 1] for j in range(COLS)] for i in range(COLS)]
    det, adj = adjugate(H)
    A = [tuple(map(scaled, row)) for row in data["A"]]
    s = tuple(map(scaled, data["margin"]))
    check(len(s) == len(A) == 37 and all(len(row) == COLS for row in A), "mechanical rows")
    material = [tuple(map(scaled, row)) for row in data["mat"]]
    delta = [[tuple(a - b for a, b in zip(gl, x, strict=True)) for gl in G] for x in material]
    den = 2 * D**4 * det**2
    threshold = 2 * D**3 * det**2 * THRESHOLD

    def cut(plane):
        nonlocal count
        count += 1
        u = list(map(scaled, plane["u18"]))
        check(len(u) == 18, "spectral witness")
        mech = [0] * len(s)
        for k, m in zip(plane["indices"], plane["mu"], strict=True):
            check(0 <= k < len(s), "unrecognized multiplier")
            mech[k] += max(0, scaled(m))
        # The scaled affine equation is H*u = D*(A^T*lambda - g).
        b = [D * (dot(mech, col) - gi) for gi, col in zip(g, zip(*A, strict=True), strict=True)]
        rhs = [bi - dot(row[GEO:], u) for bi, row in zip(b[:GEO], H[:GEO], strict=True)]
        primal = [dot(row, rhs) for row in adj] + [det * x for x in u]
        product = [dot(row, primal) for row in H]
        grad = [2 * det * (v - det * t) for v, t in zip(product, b, strict=True)]
        check(not any(grad[:GEO]), "geometry not cancelled")
        intercept = (B[0][0] - 2 * dot(s, mech)) * D**2 * det**2 - dot(primal, product)
        return intercept, [grad[i : i + 3] for i in range(GEO, COLS, 3)]

    unions = set()
    count = 0
    survivors = []
    lowest = None
    rejected = 0
    for filename in paths(which):
        arc = saved(filename)
        order = arc["order"]
        opt = arc["options"]
        check(
            sorted(order) == list(range(NL))
            and set(opt["labels"]) == {"3"}
            and not opt.get("radius"),
            "unexpected domain",
        )
        bands = tuple(opt["labels"]["3"])
        check(
            set(bands) <= set(ids) and not set(bands) & unions and len(bands) == len(set(bands)),
            "band overlap",
        )
        unions.update(bands)
        domain = [ids] * NL
        domain[3] = bands

        def prefix(row):
            obj = row["prefix"]
            return tuple(obj[str(j)] for j in order[: len(obj)])

        tree = {prefix(rec): rec for rec in arc["saved"]}
        check(len(tree) == len(arc["saved"]), "duplicate prefix")
        queue = [()]
        while queue:
            previous = queue.pop()
            node = tree[previous]
            depth = len(previous)
            lens = order[depth]
            check(node["lens"] == lens, "lens order")
            tail = order[depth + 1 :]
            left = set(domain[lens])
            for plane in node["planes"]:
                intercept, prices = cut(plane)
                for j, i in zip(order[:depth], previous, strict=True):
                    intercept += dot(prices[j], delta[j][i])
                for j in tail:
                    a, b, c = prices[j]
                    v = delta[j]
                    intercept += min(a * v[i][0] + b * v[i][1] + c * v[i][2] for i in domain[j])
                a, b, c = prices[lens]
                v = delta[lens]
                keep = set()
                for j in left:
                    value = intercept + a * v[j][0] + b * v[j][1] + c * v[j][2]
                    if value < threshold:
                        keep.add(j)
                    elif lowest is None or value < lowest:
                        lowest = value
                left = keep
                if not left:
                    break
            rejected += (len(domain[lens]) - len(left)) * math.prod(len(domain[k]) for k in tail)
            for j in left:
                if tail:
                    queue.append(previous + (j,))
                else:
                    assignment = dict(zip(order, previous + (j,), strict=True))
                    survivors.append([names[assignment[k]] for k in range(NL)])
    check(unions == set(ids), "uncovered catalogue")
    total = len(ids) ** NL
    check(total == len(survivors) + rejected, "coverage total")
    expected = saved("Cover" + which)
    check(
        sorted(survivors) == sorted(r["names"] for r in expected["survivors"]), "different survivors"
    )
    return {
        "model": which,
        "total": str(total),
        "excluded": str(rejected),
        "unresolved": sorted(survivors),
        "planes_checked": count,
        "minimum_first_sufficient_bound": lowest / den,
        "seconds": time.process_time() - start,
    }


if __name__ == "__main__":
    for model in sys.argv[1:] or ["Init", "End"]:
        print(json.dumps(verify(model), ensure_ascii=False), flush=True)
