"""Proof of imaginary-axis radii, using integer arithmetic and Schur reduction.

All polynomials in this file are coefficient lists in ascending powers.
Never estimate roots with floating point to decide a stability assertion.
"""
from fractions import Fraction as F
from math import comb, factorial, gcd, lcm

from coefficients import FORMULAS, conv


def require(test, msg):
    if not test:
        raise AssertionError(msg)


def old_half():
    """One wide4 half-step. Its roots are squared over one full step."""
    return ([F(x, 2048) for x in (2336, -138, -1861, 1711)],
            [F(x, 32768) for x in (37303, -45603, 35925, -1057)],
            [F(0)]*4)


def integerize(rows):
    den = lcm(*(F(x).denominator for row in rows for x in row))
    raw = [[int(x*den) for x in row] for row in rows]
    g = gcd(*(x for row in raw for x in row))
    require(g > 0, "zero polynomial")
    return [[x//g for x in row] for row in raw]


def conj(v):
    # z = i*nu. Complex conjugation maps z to -z.
    return [x if j % 2 == 0 else -x for j, x in enumerate(v)]


def schur(rows):
    """P -> (conj(a0)*P - ak*P*)/lambda, P* conjugate-reversed."""
    a = integerize(rows)
    determinants = []
    while len(a) > 1:
        nxt = []
        for v, w in zip(a[:-1], a[:0:-1]):
            nxt.append([x-y for x, y in zip(conv(conj(a[0]), v), conv(a[-1], conj(w)))])
        det = nxt[0]
        require(not any(det[1::2]), "Schur determinant is not even")
        # z^2 = -u, u = nu^2.
        d = conj(det[::2])
        while len(d) > 1 and not d[-1]:
            d.pop()
        g = gcd(*d)
        require(g > 0, "identically zero Schur determinant")
        determinants.append([x//g for x in d])
        if len(nxt) > 1:
            a = integerize(nxt)
        else:
            break
    return determinants


def deltas(scalar, radius=F(1)):
    A, L, M = scalar
    k = len(A)
    rows = [[radius**k, 0, 0]]
    for j in range(k):
        rows.append([-v*radius**(k-j-1) for v in (A[j], L[j], M[j])])
    return schur(rows)


def value(p, x):
    """Sign-preserving evaluation with positive common denominator removed."""
    mul, v = 1, 0
    for c in reversed(p):
        v = v*x.numerator+c*mul
        mul *= x.denominator
    return v


def split(values):
    # de Casteljau at t=1/2. Keep the common factor 2^degree.
    left, right = [], []
    while values:
        left.append(values[0] << (len(values)-1))
        right.append(values[-1] << (len(values)-1))
        values = [a+b for a, b in zip(values, values[1:])]
    return left, right[::-1]


def bernstein(p, bound):
    n, num, den = len(p)-1, bound.numerator, bound.denominator
    # n! den^n times the Bernstein coefficients of p(bound*t), 0 <= t <= 1.
    return [sum(p[j]*num**j*den**(n-j)*comb(n-j, i-j) for j in range(i+1))
             *factorial(i)*factorial(n-i) for i in range(n+1)]


def positive(p, bound):
    """Certify p > 0 on [0,bound] using exact Bernstein subdivision."""
    pending, count, depth = [(bernstein(p, bound), 0)], 0, 0
    while pending:
        vals, level = pending.pop()
        if min(vals) > 0:
            count += 1
            depth = max(level, depth)
            continue
        require(vals[0] > 0 and vals[-1] > 0 and level < 96,
                "nonpositive endpoint or unresolved Bernstein coefficient")
        pending.extend((part, level+1) for part in split(vals))
    return count, depth


def interval(ds, bound):
    stats = []
    for i, d in enumerate(ds):
        power = next(j for j, x in enumerate(d) if x)
        if power:
            require(i == len(ds)-1 and power == 3, "unexpected vanishing order")
        stats.append((power, *positive(d[power:], bound**2)))
    return stats


def outside(ds, nu):
    """Strictly outside detected by first negative Schur pivot."""
    for i, d in enumerate(ds):
        x = value(d, nu**2)
        require(x != 0, "choose another endpoint")
        if x < 0:
            return i+1
    return 0


def bracket(ds, lo=1, hi=2, digits=9):
    """Find a failing rational point, then prove every smaller point stable."""
    den = 10**digits
    a, b = lo*den, hi*den
    require(not outside(ds, F(a, den)) and outside(ds, F(b, den)), "bad initial bracket")
    while b-a > 1:
        m = (a+b)//2
        if outside(ds, F(m, den)):
            b = m
        else:
            a = m
    lower, upper = F(a, den), F(b, den)
    stats = interval(ds, lower)
    failed = outside(ds, upper)
    require(failed, "missing upper bound")
    return lower, upper, failed, stats


def zero(scalar, bound):
    A = scalar[0]
    require(sum(A) == 1, "inconsistent zero frequency")
    reduced = [1-sum(A[:j]) for j in range(len(A))]
    ds = schur([[x*bound**(len(A)-1-j)] for j, x in enumerate(reduced)])
    require(all(d[0] > 0 for d in ds), "parasitic root too large")


def gap(scalar, r, maximum):
    """Certify at most one root with modulus >= r throughout [0,maximum]."""
    ds = deltas(scalar, r)
    bound = maximum**2
    for p in ds[:-2]:
        positive(p, bound)
    # Degree two: either the product of moduli is <1, or the two
    # roots straddle the unit circle, since the last Schur pivot is <0.
    first = bernstein(ds[-2], bound)
    second = bernstein([-x for x in ds[-1]], bound)
    pending = [(first, second, 0)]
    while pending:
        left, right, depth = pending.pop()
        if min(left) > 0 or min(right) > 0:
            continue
        require(depth < 96, "could not certify nonprincipal gap")
        pending.extend((a, b, depth+1) for a, b in zip(split(left), split(right)))


def third():
    # Compact third-order alternative in README. Ignore two nilpotent roots.
    A = [F(3, 2), F(-1, 2)]
    L = [F(1, 4), F(1, 4)]
    M = [F(23, 24), F(1, 24)]
    require(deltas((A, L, M)) == [[432, -60, -1], [0, 0, 432, -96, -11]],
            "unexpected third-order Schur coefficients")
    print("third: R = 6/sqrt(11), zero-frequency nonunit <= 1/2")


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    third()
    cases = {k: f.scalar() for k, f in FORMULAS.items()}
    cases["wide4/2"] = old_half()
    for name, scalar in cases.items():
        if name in FORMULAS:
            FORMULAS[name].check()
        bound = F(96, 100) if name == "wide4/2" else F(861, 1000)
        zero(scalar, bound)
        ds = deltas(scalar)
        lower, upper, failed, stats = bracket(ds)
        print(f"{name}: {float(lower):.9f} < R < {float(upper):.9f}, "
              f"failed Schur #{failed} at upper, zero-frequency nonunit < {float(bound):.3f}")
        print("  (order at zero, Bernstein leaves, maximum depth)", stats)
        if name in FORMULAS:
            # A unit-circle zero passes through every Schur reduction, even
            # at a zero pivot. Strictly negative final pivot precludes one.
            r = F(966 if name == "half" else 960, 1000)
            positive([-v for v in deltas(scalar, r)[-1]], F(1))
            print(f"  nonprincipal roots < {float(r):.3f} on |nu| <= 1")
            for percent, maximum in ((97, F(8, 5)), (99, upper)):
                gap(scalar, F(percent, 100), maximum)
                print(f"  at most one root of modulus >= {percent/100:.2f} "
                      f"on |nu| <= {float(maximum):.9f}")


if __name__ == "__main__":
    main()
