"""Certify principal-root comparisons on a continuum by polynomial inequalities."""

import json
from math import comb, factorial

import mpmath as mp
import sympy as sy

from proof import Q, crossings, exp_coeff, schur, z
from schemes import SCHEMES


t = sy.Symbol("t")
X = sy.Poly(t, t, domain=sy.QQ)
EPS = Q(1, 10**8)
LIMIT = Q(189, 250)  # beyond all three stability edges, for branch tracking only
SCALE = 10**6
PARAMS = (
    # Initial separation radius, two putative effective radii * SCALE.
    (Q(19, 20), (511007, 594362)),
    (Q(24, 25), (524295, 648278)),
    (Q(39, 40), (542096, 668969)),
)


def parts(f):
    """Return Re f(i*t), Im f(i*t) as real rational polynomials."""
    a, b = [0]*(f.degree()+1), [0]*(f.degree()+1)
    for (k,), coef in f.terms():
        (a if k % 2 == 0 else b)[k] = (-1)**(k//2)*coef
    return [sy.Poly.from_list(q[::-1], t, domain=sy.QQ) for q in (a, b)]


def norm2(f):
    re, im = parts(f)
    return re*re+im*im


def positive(p, endpoint):
    """Prove p(t)>0 on (0,endpoint] by exact Bernstein coefficients."""
    num, den = map(int, endpoint.as_numer_denom())
    coeff = p.clear_denoms(convert=True)[1].all_coeffs()[::-1]
    n = len(coeff)-1
    # Bernstein coefficients times n! * den^n, apart from the cleared denominator.
    b = [0]*(n+1)
    for i, c in enumerate(coeff):
        if c:
            v = int(c)*num**i*den**(n-i)
            for j in range(i, n+1):
                b[j] += v*comb(n-i, j-i)
    b = [v*factorial(j)*factorial(n-j) for j, v in enumerate(b)]

    def check(q, depth):
        if q[-1] <= 0 or q[0] < 0 or depth > 10:
            raise ArithmeticError(f"Bernstein certificate failed on (0,{endpoint}]")
        if min(q) >= 0:
            return depth
        # Exact de Casteljau subdivision at the midpoint. Multiply both
        # children by 2^n so division never enters this recursion.
        left, right = [], []
        while q:
            left.append(q[0] << (len(q)-1))
            right.append(q[-1] << (len(q)-1))
            q = [a+b for a, b in zip(q, q[1:])]
        return max(check(left, depth+1), check(right[::-1], depth+1))

    return check(b, 0)


def interpolant(rho, sig, endpoint, nodes=15):
    """Generate a rational center polynomial. No floating-point sign is trusted."""
    R = rho.as_expr().subs(t, z)
    S = sig.as_expr().subs(t, z)
    c5 = (exp_coeff(R, 5)-exp_coeff(S, 4))/exp_coeff(S, 0)
    c6 = (exp_coeff(R, 6)-exp_coeff(S, 5)-c5*exp_coeff(S, 1))/exp_coeff(S, 0)
    coef = [Q(1, factorial(i)) for i in range(5)] + [Q(1, 120)-c5, Q(1, 720)-c5-c6]
    with mp.workdps(80):
        def convert(q):
            return mp.mpf(int(q.p))/int(q.q)

        r, s = [list(map(convert, f.all_coeffs())) for f in (rho, sig)]
        rows, odd, even = [], [], []
        for i in range(nodes):
            u = convert(endpoint)**2*(1+mp.cos(mp.pi*(2*i+1)/(2*nodes)))/2
            y = mp.sqrt(u)
            v = 1j*y
            g = mp.exp(v)
            for _ in range(16):
                a, da = mp.polyval(r, g, derivative=True)
                b, db = mp.polyval(s, g, derivative=True)
                g -= (a-v*b)/(da-v*db)
            residual = (g-mp.polyval(list(map(convert, coef[::-1])), v))/v**7
            rows.append([(-u)**j for j in range(nodes)])
            odd.append(residual.real)
            even.append(residual.imag/y)
        for a, b in zip(mp.lu_solve(rows, odd), mp.lu_solve(rows, even), strict=True):
            coef.extend(Q(int(mp.nint(c*2**45)), 2**45) for c in (a, b))
    return sy.Poly.from_list(coef[::-1], t, domain=sy.QQ)


def phase_margin(P, multiplier):
    """Enclose Im(root*exp(-i*multiplier*y)) for 0 <= multiplier <= 1."""
    assert 0 <= multiplier <= 1
    truncated = sum((-multiplier)**j*X**j/factorial(j) for j in range(15))
    return parts(P*truncated)[1], EPS*X**7+2*X**15/factorial(15)


def effective(P, p, d, midpoint):
    lo, hi = Q(midpoint-1, SCALE), Q(midpoint+1, SCALE)
    phase, margin = phase_margin(P, 1-p)
    # The degree-14 and degree-15 Taylor polynomials bound exp(-2*d*y).
    upper = sum((-2*d)**j*X**j/factorial(j) for j in range(15))
    lower = upper+(-2*d)**15*X**15/factorial(15)
    positive(phase-margin, lo)
    positive(norm2(P)-upper-5*EPS*X**7, lo)
    fails = []
    if (phase+margin).eval(hi) < 0:
        fails.append("phase")
    if (norm2(P)-lower+5*EPS*X**7).eval(hi) < 0:
        fails.append("damping")
    assert fails
    return dict(phase_tol=str(p), damping_tol=str(d), lower=str(lo), upper=str(hi),
                fails_at_upper=fails)


def certify(scheme, cap, cutoffs):
    endpoint = LIMIT
    a = [Q(1)] + [-Q(i, scheme.D) for i in scheme.A]
    b = [Q(i, 8*scheme.D) for i in scheme.B]
    rho, sig = [sy.Poly.from_list(c, t, domain=sy.QQ) for c in (a, b)]
    R, S = [p.as_expr().subs(t, z) for p in (rho, sig)]
    schur(sy.cancel(R/(z-1)), cap)
    assert crossings(R, S, cap)[1] > Q(3, 5)**2
    assert Q(crossings(R, S, sy.S.One)[0]["first_in"][1]) < endpoint
    P = interpolant(rho, sig, endpoint)
    residual = rho.compose(P)-X*sig.compose(P)
    derivative = rho.diff().compose(P)-X*sig.diff().compose(P)
    positive(1-norm2(P)-5*EPS*X**7, endpoint)
    positive(parts(P)[0]-Q(1, 2)-EPS, endpoint)
    positive(norm2(P)-(cap+EPS)**2, endpoint)
    positive((EPS/4)**2*X**14-norm2(residual), endpoint)
    positive(norm2(derivative)-Q(1, 4), endpoint)

    # Sum the Taylor coefficient bounds in z, |P|<2, |y|<=1.
    M = sum(abs(v)*comb(j, k)*2**(j-k)
            for polynomial in (rho, sig) for (j,), v in polynomial.terms()
            for k in range(2, j+1))
    assert M*EPS < Q(1, 4)
    phase, margin = phase_margin(P, Q(1))
    positive(-phase-margin, endpoint)
    tolerances = [(Q(1, 50), Q(1, 200)), (Q(1, 20), Q(1, 100))]
    assert all(Q(k+1, SCALE) <= endpoint for k in cutoffs)
    brackets = [effective(P, p, d, k) for (p, d), k in zip(tolerances, cutoffs, strict=True)]
    return P, dict(name=scheme.label, degree=P.degree(), endpoint=str(endpoint),
                   disk_radius=f"{EPS} * y^7", effective=brackets)


def compare(old, new):
    """Compare continuous simple branches, even if a parasitic root overtakes."""
    re_o, im_o = parts(old)
    re_n, im_n = parts(new)
    positive(im_n*re_o-re_n*im_o-5*EPS*X**7, LIMIT)
    positive(norm2(new)-norm2(old)-10*EPS*X**7, LIMIT)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    centers, proofs = zip(*(certify(s, *args) for s, args in zip(SCHEMES, PARAMS, strict=True)))
    for old, new in zip(centers, centers[1:]):
        compare(old, new)
    print(json.dumps(dict(strict_comparison=f"principal roots only, 0 < abs(y) <= {LIMIT}",
                          sympy=sy.__version__, mpmath=mp.__version__, schemes=proofs), indent=2))
