"""Exact fourth-order synthesis for an explicit two-stage formula with four registers.

All vectors here are in transformed ODE coordinates.  See README.md for the
map back to a fixed affine integrating factor.  Standard library only.
"""
from fractions import Fraction as F
from math import factorial
from typing import NamedTuple


def dot(x, y):
    if len(x) != len(y):
        raise ValueError("unequal lengths")
    return sum(a*b for a, b in zip(x, y))


def conv(a, b):
    p = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            p[i+j] += x*y
    return p


def complete(matrix, rhs, partial):
    """Solve the square system on the columns supplied as None."""
    pivots = [j for j, v in enumerate(partial) if v is None]
    n = len(pivots)
    if len(matrix) != n or len(rhs) != n:
        raise ValueError("wrong number of free coefficients")
    x = [v if v is not None else 0 for v in partial]
    M = [[F(row[j]) for j in pivots]+[F(v-dot(row, x))]
         for row, v in zip(matrix, rhs)]
    for i in range(n):
        j = next(j for j in range(i, n) if M[j][i])
        M[i], M[j] = M[j], M[i]
        M[i] = [v/M[i][i] for v in M[i]]
        for j in range(n):
            if i != j:
                M[j] = [w-M[j][i]*v for v, w in zip(M[i], M[j])]
    for i, j in enumerate(pivots):
        x[j] = M[i][-1]
    assert all(dot(row, x) == v for row, v in zip(matrix, rhs))
    return x


def rho(a):
    # rho(xi) = 1 - sum_j A_j xi^(j+1) = (1-xi)(1-sum_j a_j xi^j)
    Q = [1]+[-v for v in a]+[0]
    return [l-r for l, r in zip(Q, Q[1:])]


def corrector(A, c, order):
    k = len(A)
    nodes = [-j for j in range(k)]
    points = nodes+[c-j for j in range(k)]
    C = [[1]*k+[-1]*k]
    t = [0]
    for p in range(1, order+1):
        C.append([p*x**(p-1) for x in points])
        t.append(1-dot(A, [x**p for x in nodes]))
    return C, t


def predictor(a, b, d, c, order):
    C, t = [], []
    for p in range(1, order+1):
        row = [int(p == 1)]
        for j in range(1, len(b)):
            v = 0
            for ell in range(j, len(b)):
                x = j-1-ell
                v += (a[ell-1]*((x+1)**p-x**p)
                      +p*(b[ell]*x**(p-1)+d[ell]*(x+c)**(p-1)))
            row.append(v)
        C.append(row)
        t.append(c**p)
    return C, t


class Formula(NamedTuple):
    c: F
    a: list
    b: list
    d: list
    u: F
    r: list

    def scalar(self):
        """Return A, sigma, tau in lambda^k = sum_j (...) lambda^(k-j-1)."""
        c, a, b, d, u, r = self
        k = len(b)
        Q = [1]+[-v for v in a]

        def tail(v):
            return [dot(r[:k-1-i], v[i+1:]) for i in range(k-1)]

        R = tail([0]+a)
        U, V = [u]+tail(b), [0]+tail(d)
        Z = [x+y for x, y in zip(conv(Q, V[1:]), conv(d, R))]
        tau = [x-y for x, y in zip(conv(d, U), conv(b, V))]
        assert not any(Z[k-1:]) and not any(tau[k:])
        sigma = [x+y+z for x, y, z in zip(b, d, conv([1, -1], Z))]
        return rho(a), sigma, tau[:k]

    def check(self):
        c, a, b, d, u, r = self
        A, L, M = self.scalar()
        assert b[0] == d[0] and sum(b) == sum(d) and sum(L) == 1-sum(a) > 0
        D = sum(L)
        C, t = corrector(A, c, 5)
        P, v = predictor(a, b, d, c, 4)
        bc = [dot(row, b+d)-w for row, w in zip(C, t)]
        pc = [dot(row, [u]+r)-w for row, w in zip(P, v)]
        assert not any(bc[:-1]) and not any(pc[:-1])
        ac5 = bc[-1]/(120*D)
        ap4 = pc[-1]/24

        def moment(p):
            return sum(vv*(factorial(p)//factorial(p-j))*(-ell)**(p-j)
                       for j, row in enumerate((A, L, M)) if j <= p
                       for ell, vv in enumerate(row))

        assert all(moment(p) == 1 for p in range(5))
        s5 = (moment(5)-1)/(120*D)
        h = 1-sum(j*j*x-j*y for j, (x, y) in enumerate(zip(A, L)))
        s6 = ((moment(6)-1)/720-s5*h)/D
        assert s5 == ac5+ap4/2
        return dict(D=D, s5=s5, s6=s6, corrector5=ac5, predictor4=ap4, shift=sum(M)/D)

    def floats(self):
        return {k: list(map(float, v)) if isinstance(v, list) else float(v)
                for k, v in self._asdict().items()}


def construct(c, denominator, a, bd, predictor_seed):
    """Use (a1..4,b0=d0,b1,b3,d4) and two free predictor coefficients."""
    a = [F(x, denominator) for x in a]
    b0, b1, b3, d4 = [F(x, denominator) for x in bd]
    v = complete(*corrector(rho(a), c, 4),
                 [b0, b1, None, b3, None, b0, None, None, None, d4])
    b, d = v[:5], v[5:]
    x = [F(y, denominator) if y is not None else None for y in predictor_seed]
    u, *r = complete(*predictor(a, b, d, c, 3), x)
    return Formula(c, a, b, d, u, r)


# The exact data are these ten dyadic choices per formula, plus c.  The other
# eight coefficients are determined by the moment and stage-balance equations.
FORMULAS = {
    "wide": construct(F(7, 12), 4096, [4869, -5548, 2671, -846],
                      [3048, -3767, 759, 686], [None, 99, None, 8645, None]),
    "phase": construct(F(7, 12), 4096, [3990, -4959, 2715, -1097],
                       [3052, -4416, 509, 1566], [None, 1277, None, 10846, None]),
    "half": construct(F(1, 2), 4096, [4586, -5799, 2930, -1243],
                      [2048, -1153, 2646, 268], [None, 5842, 11075, None, None]),
}


if __name__ == "__main__":
    import json
    for name, method in FORMULAS.items():
        print(name, json.dumps(method.floats()))
        print("  ", {k: float(v) for k, v in method.check().items()})
