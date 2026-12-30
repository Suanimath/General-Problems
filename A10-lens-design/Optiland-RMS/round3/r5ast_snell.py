"""Aiming and interval necessary conditions for all K>=0.
Use the meridional verification rim. This is a test of an explicitly
restricted family at exact ordinary aiming, never an aperture waiver.
"""

from r5ast_interval import I, Q, setup, trace, step, Nonpropagating, up, down
from r5ast_lines import loadsrc
from pathlib import Path
import json, sys, math, time


def atan_small(k, n):
    h = Q(1, k)
    s = sum((-1) ** j * h ** (2 * j + 1) / (2 * j + 1) for j in range(n))
    z = s + (-1) ** n * h ** (2 * n + 1) / (2 * n + 1)
    return min(s, z), max(s, z)


def trig(theta):
    if not theta:
        return I(0.0), I(1.0)
    a, b = atan_small(5, 24)
    c, d = atan_small(239, 10)
    lo = Q(31415926535897932384626, 10**22)
    hi = lo + Q(1, 10**22)
    assert lo < 16 * a - 4 * d <= 16 * b - 4 * c < hi
    lo *= Q(theta, 180)
    hi *= Q(theta, 180)

    def bound(x, j, n):
        return sum((-1) ** i * x ** (2 * i + j) / math.factorial(2 * i + j) for i in range(n))

    v = I(down(float(bound(lo, 1, 10))), up(float(bound(hi, 1, 11))))
    w = I(down(float(bound(hi, 0, 10))), up(float(bound(lo, 0, 11))))
    return v, w


def outside(rows, target, v, w):
    def val(x):
        return trace(rows[:6], I(x), v, w)[-1] - target

    # Select the central physical branch. The entire final bracket
    # is checked with interval arithmetic, not only its endpoints.
    prior = None
    for j in range(-75, 76):
        x0 = 0.2 * j
        try:
            q = val(x0)
        except ArithmeticError:
            prior = None
            continue
        if prior is not None and prior[1] < 0.0 < q.lo:
            lo, hi = prior[0], x0
            break
        if q.hi < 0.0:
            prior = x0, q.hi
    else:
        raise AssertionError("no ordinary bracket")
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        y = val(mid)
        if y.hi < 0.0:
            lo = mid
        elif y.lo > 0.0:
            hi = mid
        else:
            break
    assert hi - lo < 1.0e-7 and val(lo).hi < 0.0 < val(hi).lo
    a, b, e, p = trace(rows[:6], I(lo, hi), v, w)
    return a, b, e, I(lo, hi)


def witnesses(key):
    rows, stop, _, __, ___, meta = setup(key)
    rep, sig, M, pet, N, W = loadsrc(key)
    m = rep["prescription"]["surfaces"]
    c = [1 / Q(r["radius_mm"]) for r in m]
    x = c[6] - c[7]
    y = c[8] - c[9]
    n, m = N[1], W[1]
    A, B, C, D = M
    a = A + B * (n - 1) * x
    d = D + B * (m - 1) * y
    limit = B * (2 - a - d) / (1 - a * d)
    alpha0 = (A - 1) / (B * (n - 1))
    assert 1 - a * d > 0 and x > 0 and B > limit > 0 and alpha0 > 0
    alow = down(float(alpha0))
    ahigh = math.inf
    # Official verification ring radius. Include decimal 0.999999
    # as well as the binary64 representation.
    r = stop * I.exact(Q(999999, 1000000))
    rays = []
    info = []
    for theta in (14, 0, 7, 12):
        v, w = trig(theta)
        for side in (1, -1) if theta else (1,):
            for k in (0, 2, 1):
                h, u, f, origin = outside(rows[k], r * side, v, w)
                if h.lo > 0.0:
                    ahigh = min(ahigh, ((1.0 + u) / (h * f)).hi)
                else:
                    assert h.hi < 0.0
                    ahigh = min(ahigh, ((1.0 - u) / (-h * f)).hi)
                rays.append((h, u, f, I.exact(N[k])))
                info.append(
                    dict(
                        theta=theta,
                        side=side,
                        wave=k,
                        entrance=origin.vec(),
                        height=h.vec(),
                        vertical=u.vec(),
                        axial=f.vec(),
                    )
                )
    root = (a - 1) / (B - limit) / (n - 1) - x
    data = dict(
        source=sig,
        gmax=float(limit),
        minimum_curve=float(alpha0),
        singular=float(root),
        alpha=[alow, ahigh],
        x=float(x),
        y=float(y),
        witness=info,
    )
    return rays, I.exact(x), I(alow, ahigh), I.exact(root), data


def clip(z, A, B):
    # Necessary condition A+B*t<=1 with t positive.
    if B.lo > 0.0:
        cap = ((1.0 - I(A.lo)) / B.lo).hi
        return I(z.lo, min(z.hi, cap))
    if B.lo < 0.0:
        cap = ((1.0 - I(A.lo)) / B.lo).lo
        return I(max(z.lo, cap), z.hi)
    if A.lo > 1.0:
        return I(1.0, 0.0)
    return z


def gate(rays, x, alpha):
    t = I(2.0, 80.0)
    info = []
    for i, (h, u, f, N) in enumerate(rays):
        try:
            v, s, w, _ = step(h, u, f, -alpha, 1.0, N, 0.0)
        except Nonpropagating:
            return False, i, "S7", t, info
        except ArithmeticError:
            continue
        c = -(alpha + x)
        A = N * (s + c * v * w)
        B = N * c * s
        t = clip(t, A, B)
        t = clip(t, -A, -B)
        info.append((i, A.vec(), B.vec(), t.vec()))
        if t.lo > t.hi:
            return False, i, "S8", t, info
    return True, -1, "possible", t, info


def run(tag="r5ast_snell", key="f4n1", depth="10"):
    start = time.monotonic()
    rays, x, alpha, K0, meta = witnesses(key)
    z = gate(rays, x, K0)
    print("K0", meta["alpha"], meta["singular"], z[:3], z[3].vec(), flush=True)
    meta.update(at_zero=dict(uncertain=z[0], index=z[1], reason=z[2], range=z[3].vec(), steps=z[4]))
    todo = [(alpha.lo, alpha.hi, 0)]
    out = []
    live = []
    while todo:
        lo, hi, level = todo.pop()
        keep, i, reason, r, info = gate(rays, x, I(lo, hi))
        if keep and level < int(depth):
            mid = 0.5 * (lo + hi)
            todo.extend([(mid, hi, level + 1), (lo, mid, level + 1)])
            continue
        row = [lo, hi, i, reason, r.lo, r.hi]
        out.append(row)
        if keep:
            live.append(row)
    assert (
        out[0][0] == alpha.lo
        and out[-1][1] == alpha.hi
        and all(a[1] == b[0] for a, b in zip(out, out[1:]))
    )
    meta.update(depth=int(depth), count=len(out), live=len(live), elapsed=time.monotonic() - start)
    print("Snell", len(out), len(live), live[:1], live[-1:], meta["elapsed"], flush=True)
    assert tag.startswith("r5ast_")
    Path("runs/" + tag + "_boxes.json").write_text(json.dumps(out, allow_nan=False))
    Path("runs/" + tag + ".json").write_text(json.dumps(meta, indent=1, allow_nan=False))


if __name__ == "__main__":
    run(*sys.argv[1:])
