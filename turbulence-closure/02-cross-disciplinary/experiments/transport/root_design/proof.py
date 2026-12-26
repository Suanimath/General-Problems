"""Exact scalar certificates. No input files. Run with SymPy and Python >=3.10."""

import json
from math import isqrt
import sympy as sy
from schemes import SCHEMES


z, x = sy.symbols("z x", real=True)
Q = sy.Rational
DIGITS = 13


def decimal(k):
    a, b = divmod(k, 10**DIGITS)
    return f"{a}.{b:0{DIGITS}d}"


def sqrt_floor(q):
    a, b = q.as_numer_denom()
    return isqrt(int(a) * 10**(2*DIGITS) // int(b))


def radial_product(a, b):
    # Re(a(z) * conjugate(b(z))) for |z|=1 and x=Re(z).
    return sy.factor(sum(v*w*sy.chebyshevt(abs(i-j), x)
                         for (i,), v in sy.Poly(a, z).terms()
                         for (j,), w in sy.Poly(b, z).terms()))


def interval(poly, low, high):
    """Enclose a polynomial over a rational interval by Horner's rule."""
    a = b = sy.S.Zero
    for c in sy.Poly(poly, x).all_coeffs():
        corners = (a*low, b*low, a*high, b*high)
        a, b = c+min(corners), c+max(corners)
    return a, b


def crossings(rho, sig, radius):
    """First positive |y| for a root on |z|=radius, from rho(z)-iy*sig(z)."""
    a, b = rho.subs(z, radius*z), sig.subs(z, radius*z)
    re = radial_product(a, b)
    poly = sy.Poly(sy.cancel(re/(1-x)**3) if radius == 1 else re, x)
    assert poly.eval(-1) != 0 and poly.eval(1) != 0
    if radius == 1:
        assert poly.eval(1) > 0
    isolating = poly.intervals(inf=-1, sup=1, eps=Q(1, 10**28))
    assert isolating and len(isolating) == poly.count_roots(-1, 1)
    numerator, denominator = radial_product(a, a), radial_product(b, b)
    events = []
    for (left, right), multiplicity in isolating:
        assert -1 < left <= right < 1 and multiplicity == 1
        u, v = interval(numerator, left, right)
        p, q = interval(denominator, left, right)
        assert u > 0 and p > 0
        events.append((u/q, v/p))
    events.sort()
    assert all(events[0][1] < row[0] for row in events[1:])
    low, high = events[0]
    lo, hi = sqrt_floor(low), sqrt_floor(high)+1
    assert hi - lo <= 2
    report = dict(circle=str(radius), crossings=len(events), first_in=[decimal(lo), decimal(hi)])
    if poly.degree() == 1:
        root = -poly.nth(0)/poly.nth(1)
        edge2 = (numerator/denominator).subs(x, root)
        assert low <= edge2 <= high
        report["exact_squared"] = str(edge2)
    return report, low


def schur(poly, radius):
    """Exact Schur recursion for a real polynomial in a disk of this radius."""
    c = sy.Poly(poly.subs(z, radius*z), z).clear_denoms(convert=True)[1].all_coeffs()
    while len(c) > 1:
        assert abs(c[-1]) < abs(c[0])
        c = [c[0]*a - c[-1]*b for a, b in zip(c[:-1], c[:0:-1], strict=True)]
        divisor = sy.gcd_list(c)
        c = [v//divisor for v in c]
    assert c[0]


def exp_coeff(poly, j):
    return sum(v*k**j/sy.factorial(j) for (k,), v in sy.Poly(poly, z).terms())


def root_disk(rho, sig, cap):
    """Certify one physical root at y=3/5 by an exact Rouche inequality."""
    h = rho - sy.I*Q(3, 5)*sig
    guesses = [r for r in sy.nroots(h, n=30) if abs(r) > cap]
    assert len(guesses) == 1
    a, b = (Q(sy.floor(q*10**14), 10**14) for q in guesses[0].as_real_imag())
    eps = Q(1, 10**12)
    assert a*a + b*b > (cap + eps)**2
    coeff = sy.Poly(sy.expand(h.subs(z, z+a+sy.I*b)), z)
    terms = [tuple(map(abs, coeff.nth(j).as_real_imag())) for j in range(coeff.degree()+1)]
    assert eps*max(terms[1]) > sum(eps**j*sum(t) for j, t in enumerate(terms) if j != 1)
    return dict(y="3/5", center=[str(a), str(b)], radius=str(eps))


def certify(scheme, cap, limit):
    n = scheme.steps
    A, B, C = ([Q(v, d) for v in numerators] for d, numerators in
               [(scheme.D, scheme.A), (8*scheme.D, scheme.B), (scheme.D, scheme.C)])
    assert sum(A) == 1
    for k in range(1, 5):
        assert sum(a*(-j)**k + k*b*(-j)**(k-1)
                   for j, (a, b) in enumerate(zip(A, B, strict=True))) == 1
    rho = z**n - sum(v*z**(n-j-1) for j, v in enumerate(A))
    sig = sum(v*z**(n-j-1) for j, v in enumerate(B))
    diff = z**(n-1) - sum(v*z**(n-j-2) for j, v in enumerate(C))
    assert sy.expand(rho - (z-1)*diff) == 0 and sy.gcd(rho, sig) == 1
    assert rho.diff(z).subs(z, 1) == sig.subs(z, 1) > 0
    schur(diff, cap)
    c5 = (exp_coeff(rho, 5)-exp_coeff(sig, 4))/exp_coeff(sig, 0)
    c6 = (exp_coeff(rho, 6)-exp_coeff(sig, 5)-c5*exp_coeff(sig, 1))/exp_coeff(sig, 0)
    assert c5 > 0 and c6 < 0
    re = radial_product(rho, sig)
    edge, _ = crossings(rho, sig, sy.S.One)
    guard, bound = crossings(rho, sig, cap)
    assert bound > limit**2 and limit >= Q(3, 5)
    # For the alternating test, the real polynomial is negative at z=1
    # whenever the nonzero parameter y is real. Its leading term is positive.
    assert n % 2 == 0 and sig.subs(z, -1) < 0
    floquet = rho*rho.subs(z, -z) + sig*sig.subs(z, -z)/100
    assert floquet.subs(z, Q(21, 20)) < 0  # y=0.1 has some two-step gain > 441/400
    return dict(name=scheme.label, c5=str(c5), c6=str(c6),
                real_boundary=str(re), stability=edge, parasite=guard,
                parasite_interval=str(limit), primary_at_06=root_disk(rho, sig, cap),
                alternating_y_01_gain_above="441/400")


def check_bound():
    """Symbolic expansion for the all-step-count obstruction in README.md."""
    r, c = sy.symbols("r c", positive=True)
    t = sy.Symbol("t")
    d = 1/r - 1
    v = 1/(3*r)-1/r**3
    w = 1/(5*r)+16*c/r-1/r**3+2/r**5
    u = t/r + v*t**3 + w*t**5
    q = 2*t + 2*t**3/3 + (Q(2, 5)+32*c)*t**5
    residual = sy.Poly(sy.expand(q*(1-u**2)-2*r*u), t)
    assert all(sy.cancel(residual.nth(j)) == 0 for j in range(6))
    a = (3-3*r+2*r**2)/(3*r*(1-r)**2)
    lower = Q(1, 120) + ((3-r**2)**2-18*(1-r))/(144*r**4*(1-r))
    b = 16*(lower-c)/(r*d**2)
    test = sy.Poly(sy.expand((u-t)/t*(1/d+a*t**2+b*t**4) - (1-u*t)), t)
    assert all(sy.cancel(test.nth(j)) == 0 for j in range(5))
    sign = sy.cancel(720*r**4*(1-r)*lower)
    assert sign == -6*r**5+11*r**4-30*r**2+90*r-45
    (lo, hi), = [interval for interval, _ in sy.Poly(sign, r).intervals(
        inf=0, sup=1, eps=Q(1, 10**20))]
    return dict(c5_lower_08=str(lower.subs(r, Q(4, 5))),
                order_five_upper_bracket=[str(lo), str(hi)])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    guards = ((Q(19, 20), Q(3, 5)), (Q(24, 25), Q(73, 100)), (Q(39, 40), Q(3, 4)))
    results = [certify(s, *g) for s, g in zip(SCHEMES, guards, strict=True)]
    print(json.dumps(dict(sympy=sy.__version__, bounds=check_bound(), methods=results), indent=2))
