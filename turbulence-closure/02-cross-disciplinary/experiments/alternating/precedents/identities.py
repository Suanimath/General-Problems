"""Exact geometry, boundary and time checks. Standard library only."""
from fractions import Fraction as F
from itertools import product
import json

from lattice import add, band, feasible


def shapes():
    out = {}
    T = band(31, radial=True)
    for M in (60, 64, 68, 72):
        m, r = divmod(M, 3)
        bound = (2*m*m, m*m+(m+1)**2, 2*(m+1)**2)[r]
        box = band(min(31, (M-1)//2))
        disk = {(x, y) for x, y in box if 9*(x*x+y*y) < 2*M*M}
        po = {(x, y) for x, y in box if x*x+y*y < bound}
        octagon = {(x, y) for x, y in box if 3*(abs(x)+abs(y)) < 2*M}
        assert disk <= po <= octagon
        H = add(add(octagon, octagon), octagon)
        assert all(i+j in (-1, 1) for i, j in product((-1, 0, 1), repeat=2)
                   if (i or j) and (M*i, M*j) in H)
        out[M] = dict(radius2_exclusive=bound, asymptotic=len(disk),
                      patterson=len(po), octagon=len(octagon), missing=len(T-octagon))
    # With D4 symmetry a mode and its transpose have sum (x+y, x+y).
    # Holding oct47 fixed, no mode above the l1=48 face can be added.
    body = band(31, 47)
    assert all((72-x-y, 72-x-y) in body for x, y in band(31)-body
               if x > 0 and y > 0 and x+y > 48)
    # D4-symmetric additions to the positive face. t=0 is impossible.
    count = 0
    for mask in range(1 << 7):
        t = {s*i for i in range(1, 8) if (mask >> (i-1)) & 1 for s in (-1, 1)}
        if all(-a-b not in t for a, b in product(t, repeat=2)):
            count = max(count, len(t))
    bonus = {(x, y) for x, y in band(31) if abs(x)+abs(y) == 48 and x % 2}
    assert len(bonus) == 4*count == 32
    S = body | bonus
    assert (72, 72) not in add(add(S, S), S)
    return out, len(S)


def aliases():
    p, q, k = (28, 22), (22, 27), (-22, -23)
    def dot(a, b):
        return a[0]*b[0]+a[1]*b[1]
    def cross(a, b):
        return a[0]*b[1]-a[1]*b[0]
    assert all(min(map(abs, z)) < 24 and dot(z, z) < 36**2 for z in (p, q, k))
    assert tuple(x+y-z for x, y, z in zip(p, q, k)) == (72, 72)
    conv = cross(p, q)*(dot(p, p)-dot(q, q))
    stress = dot(k, p)*cross(k, q)+dot(k, q)*cross(k, p)
    assert conv and stress
    H = add(add(band(32), band(32)), band(31))
    assert H == set(product(range(-95, 96), repeat=2))
    assert feasible(H, set(), 2*95**2, 48, 48, -48, 48) == [(1, 1)]
    for j, m in ((31, 84), (32, 86)):
        assert 2*j+22 == m and 2*j-1+23 == m
        assert (-22, -23) in band(31, radial=True)
    return dict(convective=conv, stress=stress, full_shifts=len(H))


def moments(A, B):
    assert sum(A) == 1
    for p in range(1, 5):
        assert sum(a*(-j)**p + p*b*(-j)**(p-1)
                   for j, (a, b) in enumerate(zip(A, B))) == 1
    assert sum((-1)**j*b for j, b in enumerate(B)) == 0
    rho = -1 - sum((-1)**j*a for j, a in enumerate(A))
    mu = sum((-1)**j*j*b for j, b in enumerate(B))
    assert rho != 0 and mu != 0
    # Exact particular solution for F_n=(-1)^n t_n, G=0.
    h = F(1, 40)
    c = -mu/rho
    def particular(n):
        return (-1)**n*h*h*c
    for n in range(4, 13):
        assert particular(n+1) == sum(
            a*particular(n-j) + h*h*b*(-1)**(n-j)*(n-j)
            for j, (a, b) in enumerate(zip(A, B)))
    return dict(rho_minus1=str(rho), alt_moment=str(mu), amplitude=str(c))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    A = [F(i, 256) for i in (44, 233, -212, -14, 205)]
    B = [F(i, 2048) for i in (4622, -921, -1087, 4293, -163)]
    print(json.dumps(dict(shapes=shapes(), aliases=aliases(), mosaic=moments(A, B),
                          symmetric=moments([0, 0, 0, 0, 1],
                                            [F(i, 24) for i in (55, 5, 5, 55, 0)])),
                     indent=2))
