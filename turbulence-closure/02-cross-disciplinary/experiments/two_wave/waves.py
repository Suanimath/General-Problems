"""Two driven Fourier modes. No fitted response coefficients enter the fine solve.

Keys are lattice coordinates (m,n). The integer pair (x,y) stores (x+i*y)/B.
Only one member of each conjugate pair is saved in the files.
"""
from fractions import Fraction as F
from functools import cache
from itertools import combinations
from math import isqrt, lcm

DIGITS = 60
B = 10**DIGITS
CERT = 10**76
P, R, PLUS, MINUS = (1, 0), (0, 1), (1, 1), (1, -1)
LOW = (P, R)
FOUR = (P, R, PLUS, MINUS)
ZERO = (0, 0)


def gamma(q):
    return F(1 + 2*q, 20)


def sqrt_floor(v, places=36):
    scale = 10**places
    return F(isqrt(v.numerator * scale**2 // v.denominator), scale)


def frequencies():
    a, b = gamma(13), gamma(17)
    return {**{str(j): sqrt_floor(j*a*a) for j in range(4)},
            "negative": -a, "equal": sqrt_floor(a*b)}


def midpoint_gamma():
    """A deliberately informed static comparator tuned at the two endpoints."""
    x = frequencies()["3"]**2
    u, v = F(3, 13), F(7, 17)
    a, b = gamma(13), gamma(17)
    return 2*(u+v)/(u*(1/a+a/(a*a+x)) + v*(1/b+b/(b*b+x)))


def xy(k):
    m, n = k
    return (2*m+n, m-3*n)


@cache
def q(k):
    x, y = xy(k)
    return x*x+y*y


@cache
def disk(limit):
    # q >= 4 m^2 + 9 n^2. Representatives satisfy m>0 or m=0,n>0.
    a, b = isqrt(limit//4), isqrt(limit//9)
    return tuple(sorted(((m, n) for m in range(a+1) for n in range(-b, b+1)
                         if (m, n) > ZERO and q((m, n)) <= limit), key=q))


def add(a, b):
    return (a[0]+b[0], a[1]+b[1])


def neg(a):
    return (-a[0], -a[1])


def conj(a):
    return (a[0], -a[1])


def mul(a, b):
    return (a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0])


def det(a, b):
    return a[0]*b[1]-a[1]*b[0]


def l1(a):
    return abs(a[0])+abs(a[1])


def full(u):
    return {**u, **{neg(k): conj(v) for k, v in u.items()}}


def nearest(n, d):
    return (2*n+d)//(2*d)


def abssq(v):
    return F(v[0]**2+v[1]**2, B**2)


def shift(k, omega, model):
    if model in ("static", "midpoint") and k not in LOW and neg(k) not in LOW:
        # Algebraic elimination uses the damping only in the hidden equations.
        return (gamma(q(k)) if model == "static" else midpoint_gamma(), F(0))
    return (gamma(q(k)), k[1]*omega)


@cache
def triads(keys):
    """Unordered Fourier input pairs for the Galerkin iteration."""
    scale = lcm(*(q(k) for k in keys))
    terms = {k: [] for k in keys}
    for i, j in combinations(keys + tuple(map(neg, keys)), 2):
        k = add(i, j)
        if k in terms:
            coeff = det(xy(i), xy(j))*(scale//q(j)-scale//q(i))
            if coeff:
                terms[k].append((i, j, coeff))
    return scale, terms


def galerkin(u, terms):
    v = full(u)
    out = {}
    for k, rows in terms.items():
        x, y = 0, 0
        for i, j, w in rows:
            a, b = v[i]
            c, d = v[j]
            x += w*(a*c-b*d)
            y += w*(a*d+b*c)
        out[k] = (x, y)
    return out


def a1(u):
    """Explicit feedback in a second implementation, in units of 1/(2210*B^2)."""
    p, r, s, t = (u[k] for k in FOUR)

    def term(a, b, weight):
        x, y = mul(a, b)
        return (x*weight, y*weight)

    return {
        P: add(term(s, conj(r), 21*17), term(t, r, -49*13)),
        R: add(term(s, conj(p), -56*34), term(conj(t), p, 84*26)),
        PLUS: term(p, r, 7*221),
        MINUS: term(p, conj(r), -7*221)
    }


def initial(k, eps):
    assert B % eps.denominator == 0
    return (int(eps*B), 0) if k in LOW or neg(k) in LOW else ZERO


def solve(keys, eps, omega, model="galerkin", cap=200):
    """Fixed point with integer arithmetic and rounded divisions only."""
    explicit = model in ("a1", "static", "midpoint")
    if explicit:
        assert set(keys) == set(FOUR)
        scale = 2210
    else:
        scale, terms = triads(keys)
    base = {k: initial(k, eps) for k in keys}
    div = {}
    for k in keys:
        a, b = shift(k, omega, model)
        h = lcm(a.denominator, b.denominator)
        c, d = int(h*a), int(h*b)
        div[k] = (c*h, -d*h, scale*B*(c*c+d*d))
    u = base
    for step in range(1, cap+1):
        nu = a1(u) if explicit else galerkin(u, terms)
        v = {}
        for k in keys:
            c, d, denom = div[k]
            x, y = mul(nu[k], (c, d))
            v[k] = (base[k][0]+nearest(x, denom), nearest(y, denom))
        change = max(l1(add(v[k], neg(u[k]))) for k in keys)
        if change <= 2:
            return v, step
        if change > 100*B:
            break
        u = v
    raise RuntimeError(f"iteration failed at {eps=} {omega=} {model=} {step=}")


def ordered_n(u, extend):
    """Recompute -u dot grad(omega) from ordered terms in physical coordinates.

    Returns the full (signed) spectrum multiplied by scale * B**2. No spectral
    cutoff is applied to outputs in the whole-lattice residual.
    """
    v = full(u)
    entries = [(k, xy(k), q(k), z) for k, z in v.items() if z != ZERO]
    scale = lcm(*(sq for _, _, sq, _ in entries))
    out = {k: ZERO for k in v}
    for i, a, qi, zi in entries:
        fac = scale//qi
        for j, b, _, zj in entries:
            w = -det(a, b)*fac
            if w:
                k = add(i, j)
                if extend or k in v:
                    x, y = mul(zi, zj)
                    x0, y0 = out.get(k, ZERO)
                    out[k] = (x0+w*x, y0+w*y)
    return scale, out


def certificate(u, eps, omega, model, extend):
    """Rational a posteriori bounds in the Wiener norm, with outward rounding.

    delta is for the sum over both signs of all Fourier modes. radii are for
    the unfiltered squared amplitudes (no transcendental factors).
    """
    scale, n = ordered_n(u, extend)
    v = full(u)
    inside = outside = 0
    for k, (x, y) in n.items():
        a, b = shift(k, omega, model)
        # M <= 1/gamma(5) also covers static and midpoint hidden operators.
        assert F(q(k), 5)*gamma(5)**2 <= a*a
        h = lcm(a.denominator, b.denominator)
        c, d = int(h*a), int(h*b)
        value = add(v.get(k, ZERO), neg(initial(k, eps)))
        dx, dy = mul(value, (c, d))
        # Divide absolute real + imaginary residual by gamma, using ceilings.
        num = abs(dx*scale*B-h*x) + abs(dy*scale*B-h*y)
        den = c*scale*B**2
        bound = (num*CERT+den-1)//den
        if k in v:
            inside += bound
        else:
            outside += bound
    residual = F(inside+outside, CERT)
    m = 1/gamma(5)
    assert 16*m*eps < 1
    norm = F(sum(map(l1, v.values())), B)
    contraction = m*(norm+8*eps)
    assert contraction < 1
    delta = residual/(1-contraction)

    def square_error(k):
        return (2*F(l1(v[k]), B)+delta)*delta

    return dict(inside=F(inside, CERT), outside=F(outside, CERT),
                norm=norm, contraction=contraction, delta=delta,
                p_bound=square_error(P), r_bound=square_error(R))
