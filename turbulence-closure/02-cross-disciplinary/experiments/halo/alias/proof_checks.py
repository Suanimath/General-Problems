"""Finite integer checks of the analytic claims in README and MINIMUM."""
from itertools import permutations, product
from math import prod


def twice_c(p, q, k):
    px, py = p
    qx, qy = q
    x, y = k
    return -2*x*y*(px*qx-py*qy)+(x*x-y*y)*(px*qy+py*qx)


def determinant(a):
    """Laplace expansion for exact integer 4x4 minors only."""
    if not a:
        return 1
    return sum((-1)**i * v * determinant([r[:i]+r[i+1:] for r in a[1:]])
               for i, v in enumerate(a[0]))


def fft_lower_bound(t):
    """Check the five polynomial cofactors evaluated at T=t."""
    keys = [(1,3,5), (1,4,4), (2,2,5), (2,3,4), (3,3,3)]
    a = []
    for i in range(4):
        row = [0]*5
        for p in permutations(range(3)):
            sign = (-1)**sum(p[x] > p[y] for x in range(3) for y in range(x+1, 3))
            indices = [(-i+s, 1+i+p[s]) for s in range(3)]
            key = tuple(sorted(j+ell for j, ell in indices))
            row[keys.index(key)] += sign * prod(
                t-j*j-4*j*ell-ell*ell for j, ell in indices)
        a.append(row)
    minors = [(-1)**i * determinant([r[:i]+r[i+1:] for r in a]) for i in range(5)]
    q = 90*t-495
    v = [q+d for d in (0, 32, 40, 108, 144)]
    assert minors == [-212336640*b for b in v], (t, minors)
    assert v[0]*v[3]**2-v[1]*v[2]*v[4] == 16*(q-11520)


def forced_sample_mode(k, u, v):
    """Witness p,q,r with p+q-r=(u,v) and nonzero stress. 3K>=u>=v>=0."""
    g = 3*k
    assert 0 <= v <= u <= g and u and (u, v) != (g, g)
    if u <= k:
        p = (0, 1 if v != 2 else 2)
    elif v <= k:
        if v == 0:
            p = (k, 1)
        else:
            p = (k-1 if u == 2*k else k, 0)
    elif u == v == g-1:
        return (k, k), (k, k-1), (1-k, -k)
    elif u == v or u+v == 4*k:
        p = (k, k-1)
    else:
        p = (k, k)
    return p, p, (2*p[0]-u, 2*p[1]-v)


def check_witness(k):
    g = 3*k
    count = 0
    for u in range(1, g+1):
        for v in range(u+1):
            if u == v == g:
                continue
            p, q, r = forced_sample_mode(k, u, v)
            assert max(map(abs, p+q+r)) <= k
            assert (p[0]+q[0]-r[0], p[1]+q[1]-r[1]) == (u, v)
            assert twice_c(p, q, r) != 0
            count += 1
    # Dual lattice generators (G,G),(1,-G-1). Inverse matrix times d integral.
    total = g*(g+2)
    short = [(x, y) for x, y in product(range(-g, g+1), repeat=2)
             if ((g+1)*x+y) % total == 0 and (x-y) % (g+2) == 0]
    assert short == [(-g, -g), (0, 0), (g, g)]
    return count


def check_coefficients(k):
    mm = range(-k, k+1)
    for j, ell in product(mm, repeat=2):
        m = -j-ell
        if abs(m) > k:
            continue
        for a in [-k, k]:
            for sign in [-1, 1]:
                ee = zz = 0
                for u, v, w in [(j, ell, m), (ell, m, j), (m, j, ell)]:
                    p, q, r = (a, u), (a, v), (-a, -w)
                    if sign == -1:
                        p, q, r = p[::-1], q[::-1], r[::-1]
                    c2 = twice_c(p, q, r)
                    assert c2 == -sign*a*w*(3*a*a-w*w-2*u*v)
                    assert not w or c2
                    ee += c2
                    zz += c2*(a*a+w*w)
                assert ee == sign*9*a*j*ell*m
                assert 2*zz == sign*9*a*j*ell*m*(j*j+ell*ell+m*m)
    for a, b in product([-k, k], repeat=2):
        assert twice_c((a,b), (a,b), (-a,-b)) == 0
    # A single spectrally weighted square violates the multiplicative cocycle.
    if k >= 4:
        t = 3*k*k
        lhs = (t-6)*(t-24)*(t-9)
        rhs = (t-13)*(t-22)*(t-4)
        assert lhs-rhs == -12*t-152 and lhs != rhs


def masks(n, s=frozenset()):
    """Every exact signed single-edge set, with only central inversion imposed."""
    if n == 0:
        yield s
        if not any(-i in s for i in s):
            yield s | {0}
        return
    for add in ((), (n,), (-n,), (-n, n)):
        t = s.union(add)
        if not any(-i-j in t for i in add for j in t):
            yield from masks(n-1, t)


def check_masks(k):
    largest = {}
    d4 = []
    for s in masks(k):
        ends = (k in s, -k in s)
        largest[ends] = max(largest.get(ends, 0), len(s))
        if all(-i in s for i in s) and 4*len(s)-2*sum(ends) == 4*k:
            d4.append(sorted(i for i in s if i > 0))
        assert len(s) <= k+1 and (any(ends) or len(s) <= k)
    optimum = 0
    for a, b in largest:
        # +K,+K shared at (+,+); +K,-K corresponds to -K,+K by inversion.
        optimum = max(optimum, 4*largest[a,b]-2*(a+b))
    assert optimum == 4*k+2
    m = k-1+(k % 2)
    expected = [list(range(1,m+1,2)), list(range((m+1)//2,m+1))]
    if k >= 3:
        assert sorted(d4) == expected
    else:
        assert sorted(d4) == [[1]]
    return optimum, sorted(d4)


if __name__ == "__main__":
    # A 4x4 determinant of cubics has degree <=12, so 13 inputs suffice.
    for t in range(13):
        fft_lower_bound(t)
    print("Four-transform lower bound: degree <=12 cofactor identities passed.")
    for k in range(2, 11):
        print("K", k, "max outside, D4 choices", check_masks(k))
    for k in range(3, 33):
        count = check_witness(k)
        check_coefficients(k)
    print("K=3..32 integer checks passed.")
    print("K=32 forced nonzero sample moments (D4 representatives):", count)
