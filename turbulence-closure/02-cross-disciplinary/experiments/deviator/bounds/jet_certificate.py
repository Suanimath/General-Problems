"""Exact checks of the leading tensor in JET.md. Only Python integers are used."""
from math import comb


def rank(rows):
    """Fraction-free row elimination."""
    pivots = {}
    for row in rows:
        for i in range(len(row)):
            x = row[i]
            if not x:
                continue
            if i not in pivots:
                pivots[i] = row
                break
            q = pivots[i]
            row = [q[i]*u - x*v for u, v in zip(row, q)]
    return len(pivots)


def basis(m, p):
    return [p[0]**(m-i) * p[1]**i for i in range(m+1)]


def apply(u, a, v):
    return sum(x*y*z for x, row in zip(u, a) for y, z in zip(row, v))


def leading(m):
    # Strip off the common nonzero scalar C_m. In powers of h_x,h_y
    # the three matrices encode t^(m-1) * [(h.p)(h x r) + (h.r)(h x p)].
    xx, xy, yy = ([[0]*(m+1) for _ in range(m+1)] for _ in range(3))
    for i in range(m):
        w = comb(m-1, i)
        xx[i][i+1] = xx[i+1][i] = w
        yy[i][i+1] = yy[i+1][i] = -w
        xy[i][i] -= 2*w
        xy[i+1][i+1] += 2*w
    return xx, xy, yy


def compare(m, mats, nodes):
    # For these finitely many directions the two independent variables
    # alpha and beta in h = alpha*p + beta*r can be interpolated exactly.
    for p, r in nodes:
        u, v = basis(m, p), basis(m, r)
        a, b, c = [apply(u, s, v) for s in mats]
        area, dot = p[0]*r[1]-p[1]*r[0], p[0]*r[0]+p[1]*r[1]
        x, y = sum(i*i for i in p), sum(i*i for i in r)
        for alpha, beta in ((1, 1), (1, -1), (2, 1)):
            h, k = alpha*p[0]+beta*r[0], alpha*p[1]+beta*r[1]
            assert a*h*h+b*h*k+c*k*k == area*(alpha**2*x-beta**2*y)*dot**(m-1)


def middle(m):
    # 2^m times [P^(m/2) Pbar^(m/2)] applied to x^(m-i)y^i
    # in the real monomial basis. Odd i has coefficient zero.
    out = []
    for i in range(m+1):
        t = sum((-1)**(i-a)*comb(i,a)*comb(m-i,m//2-a)
                for a in range(i+1) if 0 <= m//2-a <= m-i)
        if i % 2:
            assert not t
        out.append(t*(-1)**(i//2))
    return out


def verify():
    nodes = [((i,j), (u,v)) for i in range(-4,4) if i
             for j in range(-3,4) for u in range(-4,5) if u and i+u
             for v in range(-3,4)]
    assert len(set(nodes)) == 7**4
    assert all(max(abs(p[0]+r[0]), abs(p[1]+r[1])) <= 8 for p,r in nodes)
    checks = []
    for m in range(1,5):
        mats = leading(m)
        compare(m, mats, nodes)
        joint = rank([row for s in mats for row in s])
        diag = [[0]*(2*m+1) for _ in mats]
        contract = [[0]*(m+1) for _ in range(m+3)]
        for e, mat in enumerate(mats):
            for i, row in enumerate(mat):
                for j, value in enumerate(row):
                    diag[e][i+j] += (-1)**m * value
                    contract[e+i][j] += value
        assert joint == m+1 and rank(diag) == 2
        assert rank(contract) == m+1-int(m % 2 == 0)
        null = []
        if m % 2 == 0:
            null = middle(m)
            assert any(null)
            assert all(sum(x*y for x,y in zip(row, null)) == 0 for row in contract)
            assert all(apply(null, s, null) == 0 for s in mats)
        checks.append(dict(m=m, joint=joint, diagonal=rank(diag),
                           contraction=rank(contract), common_zero=null))
    return dict(interpolation_pairs=len(nodes), ranks=checks)


if __name__ == "__main__":
    print(verify())
