"""Conditional, one-dimensional interval check at K=0.

Restrict to the given f4n1 exterior and its physical on-axis aiming
branch. Use exact binary64 input values as rationals, real Legendre
nodes and real skew-free meridional Snell refraction. Lower bounds use
only on-axis rings and permit arbitrary common refocus. No inference
about changing the outer optics or an official floating-point score.
"""

from fractions import Fraction as Q
from math import sqrt, nextafter, inf
from r5ast_lines import loadsrc
from collections import Counter
import json, time, sys
from pathlib import Path


def up(x):
    return nextafter(x, inf)


def down(x):
    return nextafter(x, -inf)


class Nonpropagating(ArithmeticError):
    """The entire interval has no physical transmitted ray."""


class I:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = lo
        self.hi = lo if hi is None else hi

    @classmethod
    def exact(cls, x):
        v = float(x)
        return cls(down(v), up(v))

    def __add__(self, b):
        if not isinstance(b, I):
            b = I(b)
        return I(down(self.lo + b.lo), up(self.hi + b.hi))

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return (-self) + b

    def __mul__(self, b):
        if not isinstance(b, I):
            b = I(b)
        v = (self.lo * b.lo, self.lo * b.hi, self.hi * b.lo, self.hi * b.hi)
        return I(down(min(v)), up(max(v)))

    __rmul__ = __mul__

    def inv(self):
        if self.lo <= 0.0 <= self.hi:
            raise ZeroDivisionError
        return I(down(1.0 / self.hi), up(1.0 / self.lo))

    def __truediv__(self, b):
        return self * (b if isinstance(b, I) else I(b)).inv()

    def __rtruediv__(self, b):
        return self.inv() * b

    def sq(self):
        a, b = self.lo * self.lo, self.hi * self.hi
        return I(0.0 if self.lo <= 0.0 <= self.hi else down(min(a, b)), up(max(a, b)))

    def root(self):
        if self.lo < 0.0:
            raise ArithmeticError("radicand not resolved")
        return I(max(0.0, down(sqrt(self.lo))), up(sqrt(self.hi)))

    def vec(self):
        return [self.lo, self.hi]


def leg(x):
    a, b = Q(1), x
    for k in range(2, 17):
        a, b = b, ((2 * k - 1) * x * b - (k - 1) * a) / k
    return a, b


def quadrature():
    lo = Q(-1)
    out = []
    for j in range(1, 257):
        hi = Q(2 * j - 256, 256)
        val = leg(lo)[1]
        if val * leg(hi)[1] < 0:
            a, b = lo, hi
            for _ in range(69):
                m = (a + b) / 2
                if val * leg(m)[1] < 0:
                    b = m
                else:
                    a = m
            x = I(down(float(a)), up(float(b)))
            r = ((1.0 + x) * 0.5).root()
            # Strict lower bound for transformed weight (1-x²)/(16²P15²).
            g, h = I(1.0), x
            for k in range(2, 16):
                g, h = h, ((2.0 * k - 1.0) * x * h - (k - 1.0) * g) / k
            wt = (1.0 - x.sq()) / (256.0 * h.sq())
            out.append((r, wt))
        lo = hi
    assert len(out) == 16
    return out


def step(y, v, w, c, n, m, t):
    # Tangent plane to tangent plane. Use Snell's signed tangential
    # momentum for the intersection discriminant on the meridian.
    q = v + c * y * w
    rad = 1.0 - q.sq()
    if rad.hi < 0.0:
        raise Nonpropagating("missed sphere")
    ci = rad.root()
    b = w - c * y * v
    if b.lo <= 0.0:
        raise ArithmeticError("cap")
    r = c * y.sq() / (b + ci)
    z = r * w
    hit = y + r * v
    ratio = n / m
    rad = 1.0 - (ratio * q).sq()
    if rad.hi < 0.0:
        raise Nonpropagating("total internal reflection")
    out = rad.root()
    e = out - ratio * ci
    v = ratio * v - c * hit * e
    w = ratio * w + (1.0 - c * z) * e
    if w.lo <= 0.0:
        raise ArithmeticError("direction")
    # Identity valid for forward unit directions.
    w = (1.0 - v.sq()).root()
    return hit + (t - z) * v / w, v, w, hit


def trace(rows, y, v=None, w=None):
    if v is None:
        v = I(0.0)
    if w is None:
        w = I(1.0)
    for c, n, m, t in rows:
        y, v, w, p = step(y, v, w, c, n, m, t)
    return y, v, w, p


def aim(rows, target):
    lo, hi = 0.0, 6.8

    def eval(x):
        return trace(rows[:6], I(x))[-1] - target

    assert eval(lo).hi < 0.0 < eval(hi).lo
    for _ in range(64):
        md = (lo + hi) * 0.5
        e = eval(md)
        if e.hi < 0.0:
            lo = md
        elif e.lo > 0.0:
            hi = md
        else:
            break
    assert hi - lo < 1.0e-8 and eval(lo).hi < 0.0 < eval(hi).lo
    # A nonsingular interval evaluation proves continuity on the bracket.
    y, v, w, p = trace(rows[:7], I(lo, hi))
    return y, v, w, I(lo, hi)


def setup(key="f4n1"):
    rep, sha, M, pet, N, W = loadsrc(key)
    q = rep["prescription"]
    s = q["surfaces"]
    assert q["stop_surface"] == 5
    c = [1 / Q(r["radius_mm"]) for r in s]
    t = [Q(r["thickness_after_mm"]) for r in s]
    n, m = N[1], W[1]
    A, B, C, D = M
    x, y = c[6] - c[7], c[8] - c[9]
    a = A + B * (n - 1) * x
    d = D + B * (m - 1) * y
    g = B * (2 - a - d) / (1 - a * d)
    p = (a - 1) / (B - g)
    z = (d - 1) / (B - g)
    assert p + z - g * p * z == 0 and g > 0 and 1 - g * p > 0 and 1 - g * z > 0
    c[7] = p / (1 - n)
    c[8] = z / (m - 1)
    c[6] = x + c[7]
    c[9] = c[8] - y
    t[6] = Q(0)
    t[7] = g
    t[8] = Q(0)
    v = (B - g) / (1 - g * z)
    w = (1 - g * p) / (1 - g * z)
    # Parametrize by physical CT4, CT5=offset-slope*CT4
    off = m * v
    sl = m * w / n
    assert off > 0 and sl > 0
    domain = I(2.0, up(float((off - 2) / sl)))
    glasses = [el["refractive_indices_FdC"] for el in rep["geometry"]["elements"]]
    rows = []
    for k in range(3):
        val = [1.0] * 13
        val[1::2] = [gs[k] for gs in glasses]
        rows.append([(I.exact(c[j]), I(val[j]), I(val[j + 1]), I.exact(t[j])) for j in range(12)])
    info = dict(
        source=sha,
        gap=float(g),
        c=[float(v) for v in c[6:10]],
        t4=domain.vec(),
        t5=[float(off), -float(sl)],
    )
    return rows, I(q["stop_radius_mm"]), domain, I.exact(off), I.exact(sl), info


def pack(key, which):
    rows, radius, dom, off, slope, info = setup(key)
    g = quadrature()
    allrays = []
    summary = []
    for j, k in which:
        r, w = g[j]
        y, v, z, h = aim(rows[k], r * radius)
        allrays.append((y, v, z, rows[k][7:], w))
        summary.append(dict(index=j, wave=k, weight=w.vec(), radial=r.vec(), start=h.vec()))
    info.update(aim=summary)
    return allrays, dom, off, slope, info


def lower(rays, t4, t5, goal):
    prior = []
    best = 0.0
    for y, v, w, seq, weight in rays:
        try:
            start = y + t4 * v / w
            a = seq[1]
            tail = [seq[0], (*a[:3], t5), *seq[2:]]
            H, V, W, P = trace(tail, start, v, w)
            U = V / W
        except Nonpropagating:
            return goal, 0
        except ArithmeticError:
            continue
        for old, vs, wt in prior:
            # Lower bound after freely moving the detector. Rotational
            # symmetry makes every azimuth in each on-axis ring equivalent.
            v0 = (H * vs - old * U).sq()
            norm = weight * U.sq() + wt * vs.sq()
            if norm.lo > 0.0:
                m = (1600.0 * wt * weight * v0) / (15.0 * norm)
                best = max(best, m.lo)
                if best >= goal:
                    return best, len(prior) + 1
        prior.append((H, U, weight))
    return best, -len(prior)


def run(tag="r5ast_zero", key="f4n1", depth="15", goal="0.000042360111"):
    t = time.monotonic()
    limit = float(goal)
    rays, dom, off, slope, info = pack(
        key, [(14, 0), (6, 2), (14, 2), (11, 1), (5, 0), (9, 2), (15, 0), (3, 1)]
    )
    bins = Counter()
    boxes = []
    bad = []
    stack = [(dom.lo, dom.hi, 0)]
    while stack:
        lo, hi, d = stack.pop()
        h = I(lo, hi)
        b, n = lower(rays, h, off - slope * h, limit)
        if b >= limit:
            bins[n] += 1
            boxes.append([lo, hi, d, b, n])
        elif d >= int(depth):
            bad.append([lo, hi, d, b, n])
        else:
            mid = (lo + hi) * 0.5
            stack.append((mid, hi, d + 1))
            stack.append((lo, mid, d + 1))
    allrows = sorted(boxes + bad)
    assert (
        allrows[0][0] == dom.lo
        and allrows[-1][1] == dom.hi
        and all(a[1] == b[0] for a, b in zip(allrows, allrows[1:]))
    )
    info.update(
        goal=limit,
        certified=len(boxes),
        unresolved=len(bad),
        depth=max(v[2] for v in allrows),
        minimum=min((v[3] for v in allrows if v[4] != 0), default=limit),
        blocked=bins[0],
        counts=dict(bins),
        elapsed=time.monotonic() - t,
    )
    print(
        "interval",
        info["gap"],
        info["t4"],
        info["certified"],
        info["unresolved"],
        info["depth"],
        info["minimum"],
        info["elapsed"],
        flush=True,
    )
    assert tag.startswith("r5ast_")
    Path("runs/" + tag + "_boxes.json").write_text(json.dumps(allrows, allow_nan=False))
    Path("runs/" + tag + ".json").write_text(json.dumps(info, indent=1, allow_nan=False))


if __name__ == "__main__":
    run(*sys.argv[1:])
