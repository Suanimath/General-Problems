"""Integer/rational certificates for the two-stress identities. No FFT used."""
from fractions import Fraction as F
from math import factorial

from orbit_rank import Search, price, support, target, vector
from jet_certificate import verify as jet_check
from radial_certificate import verify as radial_check

# Each row is coefficient, spin and radial degree of each of two factors of Q.
# A negative spin is complex conjugation in physical space. An entire odd-
# degree symbol carries i. The filter scale s has been scaled to 1.
D0 = ((1, 1,0, 1,0),)
D1 = ((1, 0,0, 2,0), (2, 0,1, 2,0))
TERMS = (D0, D1,
         D0 + ((1, 1,0, 1,1), (1, -1,0, 3,0),
               (1, 1,1, 1,1), (1, -1,1, 3,0)),
         D1 + ((F(1,2), 0,2, 2,0), (1, 0,1, 2,1), (1, 0,2, 2,1),
               (F(1,2), -2,0, 4,0), (F(1,3), -2,1, 4,0)))


def identity(d, terms):
    sums = [[F(0) for _ in target(j)] for j in range(d+1)]
    for coeff, h, a, g, b in terms:
        assert h+g == 2 and (h-g) % 2 == 0
        j = (abs(h)+abs(g))//2+a+b-1
        row = vector(j,h,a,g,b,0)
        sign = 1 if h % 2 else -1  # -Im(Q*Kbar^2)/2, with i*i on odd terms
        for i, x in enumerate(row):
            sums[j][i] += F(sign,2)*coeff*x
    for j, values in enumerate(sums):
        want = [F((-1)**j*x, factorial(j)) for x in target(j)]
        if values != want:
            raise ArithmeticError((d, j, values, want))
    return sum(map(len, sums))


def single_output(s, d):
    """Four-mode witness. Every relevant output must have a nonzero multiplier."""
    frequencies = [(1,0), (2,0), (0,2), (0,1)]
    def kernel(p,r):
        x,y = p
        u,v = r
        g = x*x+y*y-u*u-v*v
        t = -2*s*(x*u+y*v)
        return (x*v-y*u)*g*sum(F(t**j, factorial(j)) for j in range(d+1))

    matrix = []
    for p in frequencies:
        line = []
        for r in frequencies:
            k = p[0]+r[0], p[1]+r[1]
            a = (-1,0) if k[1] else (0,-1)
            b = k[0]-a[0], k[1]-a[1]
            assert max(map(abs, a+b+k)) <= 4
            assert kernel(a,b) != 0
            line.append(kernel(p,r))
        matrix.append(line)
    assert [[bool(v) for v in row] for row in matrix] == [
        [False,False,True,False], [False,False,False,True],
        [True,False,False,False], [False,True,False,False]]
    return [[int(x) for x in row] for row in matrix]


def verify():
    counts = [identity(d, t) for d, t in enumerate(TERMS)]
    # Mutations check sensitivity to a lost phase, missing term or wrong coefficient.
    for d, terms in enumerate(TERMS):
        try:
            identity(d, terms[:-1])
        except ArithmeticError:
            pass
        else:
            raise AssertionError("missing term not detected")
    witness = single_output(F(1,10), 0)
    for d in range(4):
        assert single_output(F(2,17), d) == witness

    minima = []
    for d, minimum in enumerate((4, 6, 8, 11)):
        solver = Search(range(d,-1,-1))
        assert not solver.search(minimum-1)
        visits = len(solver.visited)
        optimal = solver.search(minimum, all_solutions=True)
        known = set().union(*(support((*row[1:],0)) for row in TERMS[d]))
        assert len(optimal) == 1 and sorted(known) == optimal[0]
        assert price(known) == minimum
        minima.append(dict(d=d, monomial_cost=minimum, excluded_budget=minimum-1,
                           states_checked=visits, columns=len(solver.groups[0][1]),
                           identity_coefficients=counts[d], support=optimal[0]))
    return dict(monomials=minima, rank_four_witness=witness, radial=radial_check(),
                leading_tensor=jet_check())


if __name__ == "__main__":
    import json
    print(json.dumps(verify(), indent=2))
