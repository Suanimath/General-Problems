"""Finite-horizon startup bounds. Integer arithmetic after rational assembly."""
from math import lcm
from fractions import Fraction as F

from coefficients import FORMULAS, conv
from certificate import bracket, conj, deltas, positive, require
from starter import THETA, weights


def combine(*terms):
    """Sum real polynomials specified as (scalar, shift, coefficients)."""
    out = [0]*max(len(poly)+shift for _, shift, poly in terms)
    for c, shift, poly in terms:
        for i, x in enumerate(poly):
            out[shift+i] += c*x
    return out


def start(name):
    # Polynomial in z = i nu. Each use of g shifts the coefficients by one.
    t, y0 = THETA, [1]
    quarter = [1, t/2]
    y1 = combine((1, 0, y0), (t, 1, quarter))
    y2 = combine((1, 0, y0), (t, 1, y0), (-2*t, 1, quarter), (3*t, 1, y1))
    fields = [y0, y1, y2]
    for j in range(2, 6):
        fields.append(combine((1, 0, fields[-2]), (2*t, 1, fields[-1])))
    raw = []
    for i, row in enumerate(weights(name)):
        raw.append(combine((int(i == 0), 0, y0), *[(b, 1, f) for b, f in zip(row, fields)]))
    den = lcm(*(v.denominator for row in raw for v in row))
    return fields + [quarter], [[int(den*x) for x in row] for row in raw], den


def matrix(f):
    # Shape is (6,5). Each entry is a polynomial of degree <= 2.
    _, a, b, d, u, r = f
    mat = [[] for _ in range(6)]
    for j in range(5):
        y, v = int(j == 0), int(j == 1)
        s = [1, u] if not j else [r[j-1], 0]
        delta = combine((v, 0, [1]), (b[0]*y, 1, [1]), (d[0], 1, s))
        mat[0].append(combine((y, 0, [1]), (1, 0, delta)))
        for i in range(1, 5):
            mat[i].append(combine((a[i-1], 0, delta), (b[i]*y, 1, [1]),
                                  (d[i], 1, s), (int(j == i+1), 0, [1])))
        mat[5].append(s)
    den = lcm(*(v.denominator for row in mat for poly in row for v in poly))
    return [[[int(den*v) for v in poly] for poly in row] for row in mat], den


def advance(A, W):
    return [combine(*[(x, k, p) for block, p in zip(row, W)
                      for k, x in enumerate(block) if x]) for row in A]


def verify_bound(poly, den, bound, R):
    P = conv(poly, conj(poly))
    require(not any(P[1::2]), "odd power of nu in squared magnitude")
    P = [-bound.denominator**2*v for v in conj(P[::2])]
    P[0] += (den*bound.numerator)**2
    return positive(P, R**2)


def certify(name, field, stage, end=24):
    st = FORMULAS[name]
    R = bracket(deltas(st.scalar()))[1]
    initial, W, den = start(name)
    for y in initial:
        b = lcm(*(v.denominator for v in y))
        verify_bound([int(b*x) for x in y], b, F(28, 25), R)
    verify_bound(W[0], den, field, R)
    A, factor = matrix(st)
    for _ in range(4, end):
        *W, s = advance(A, W)
        den *= factor
        verify_bound(W[0], den, field, R)
        verify_bound(s, den, stage, R)
    print(f"{name}: |nu| <= {float(R):.9f}, startup stages < 1.12, "
          f"|y[4..{end}]| < {float(field):.3f}, |stage[4..{end-1}]| < {float(stage):.3f}")


def main():
    for name, x, y in (("wide", 135, 138), ("phase", 106, 107), ("half", 189, 246)):
        certify(name, F(x, 100), F(y, 100))


if __name__ == "__main__":
    main()
