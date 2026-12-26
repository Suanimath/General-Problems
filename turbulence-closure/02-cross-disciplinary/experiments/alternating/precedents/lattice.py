"""Exact two-translate quadrature for arbitrary quadratic products on a 2D torus.

Python standard library. No data files or simulator imports.
"""
from itertools import product
from math import isqrt, gcd
import json


def band(k, l1=None, radial=False):
    return {(x, y) for x, y in product(range(-k, k+1), repeat=2)
            if (x or y) and (l1 is None or abs(x)+abs(y) <= l1)
            and (not radial or 4*(x*x+y*y) < 65*65)}


def add(A, B):
    """Integer Minkowski sum. Pack each horizontal row of A into a bitset."""
    x0 = min(x for x, y in A)
    x1 = min(x for x, y in B)
    packed = {}
    for x, y in A:
        packed[y] = packed.get(y, 0) | (1 << (x-x0))
    out = {}
    for s, t in B:
        for y, row in packed.items():
            out[t+y] = out.get(t+y, 0) | (row << (s-x1))
    return {(x+x0+x1, y) for y, row in out.items()
            for x in range(row.bit_length()) if (row >> x) & 1}


def feasible(H, forbidden, r2, a, b, c, d):
    """Gauss-reduced basis (a,b),(c,d). Return valid relative half-shifts."""
    if (a, b) in forbidden or (c, d) in forbidden:
        return []
    if (a, b) in H and (c, d) in H and (
            (a-c, b-d) in H or (a+c, b+d) in H):
        return []
    s = a*a+b*b
    # |iu+jv|^2 >= 3 s max(i^2,j^2) / 4. One sign per pair suffices.
    limit = isqrt((4*r2)//(3*s))
    active = set()
    for i in range(limit+1):
        for j in range(-limit if i else 1, limit+1):
            w = i*a+j*c, i*b+j*d
            if w in forbidden:
                return []
            if w in H:
                active.add((i % 2, j % 2))
    return [(x, y) for x, y in ((1, 1), (0, 1), (1, 0))
            if all((x*i+y*j) % 2 for i, j in active)]


def result(a, b, c, d, phase):
    det = a*d-b*c
    g = gcd(a, b, c, d)
    return dict(points=det, u=[a, b], v=[c, d], phase=phase, smith=[g, det//g])


def minimum(H, forbidden, r2, seed):
    """Exhaust all cheaper Gauss-reduced bases. Use a known feasible seed."""
    best = seed
    radius = isqrt(isqrt(4*best["points"]**2//3))
    for a in range(1, radius+1):
        for b in range(a+1):
            s = a*a+b*b
            if 3*s*s > 4*(best["points"]-1)**2:
                break
            if (a, b) in forbidden or (2*a, 2*b) in H:
                continue
            # c = (a*(u.v)-b*det)/s. With 0 <= b <= a, det>0 implies d>0.
            lower = -((a*s+2*b*(best["points"]-1))//(2*s))
            for c in range(lower, a//2+1):
                upper = (best["points"]-1+b*c)//a
                low = max(1, (b*c)//a+1, isqrt(max(0, s-c*c-1))+1)
                if b:
                    low = max(low, -((s+2*a*c)//(2*b)))
                    upper = min(upper, (s-2*a*c)//(2*b))
                elif abs(2*a*c) > s:
                    continue
                for d in range(low, upper+1):
                    phases = feasible(H, forbidden, r2, a, b, c, d)
                    if phases:
                        best = result(a, b, c, d, phases[0])
                        break
    return best


def rect(H, forbidden, r2, seed):
    best = seed
    # Diagonal bases can be ordered by symmetry, so a <= d.
    for a in range(1, isqrt(best["points"]-1)+1):
        if (a, 0) in forbidden or (2*a, 0) in H:
            continue
        for d in range(a, (best["points"]-1)//a+1):
            phases = feasible(H, forbidden, r2, a, 0, 0, d)
            if phases:
                best = result(a, 0, 0, d, phases[0])
                break
    return best


def certify(I, O, folded):
    A = add(I, I)
    H = add(A, O)  # I, O are centrally symmetric
    forbidden = set() if folded else A | add(O, O)
    R = max(x*x+y*y for x, y in H | forbidden)
    # Rigorous shortcut for testing all possible relative translations.
    if not all((x//2, y//2) in H for x, y in H if not x % 2 and not y % 2):
        raise ValueError("even active vectors must also have active halves")
    for m in range(1, isqrt(R)+2):
        if (m, 0) in forbidden or (2*m, 0) in H:
            continue
        phases = feasible(H, forbidden, R, m, 0, 0, m)
        if phases:
            square = result(m, 0, 0, m, phases[0])
            break
    rectangle = rect(H, forbidden, R, square)
    optimal = minimum(H, forbidden, R, rectangle)
    return dict(square=square, rectangle=rectangle, lattice=optimal)


def cases():
    T = band(31, radial=True)
    return {
        "disk": (T, T),
        "disk_edge": (band(32, radial=True), T),
        "disk_plus_boundary": (T | (band(32)-band(31)), T),
        "oct45": (band(31, 45), band(31, 45)),
        "oct47": (band(31, 47), band(31, 47)),
        "full31_disk": (band(31), T),
        "full32_disk": (band(32), T),
        "full31": (band(31), band(31)),
        "full32_inner": (band(32), band(31)),
    }


def main():
    out = {}
    for key, (I, O) in cases().items():
        out[key] = dict(inputs=len(I), outputs=len(O),
                        injective=certify(I, O, False), folded=certify(I, O, True))
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
