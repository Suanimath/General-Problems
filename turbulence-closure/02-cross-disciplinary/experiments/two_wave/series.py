"""Follow-up prompted by a sign change in the leading A1 energy error.

Compute untruncated perturbation coefficients via ordered rational products.
No solver or fitted coefficient is used here.
"""
from fractions import Fraction as F
from pathlib import Path

from mpmath import mp

from identify import real
from waves import (P, R, PLUS, MINUS, LOW, FOUR, ZERO, add, neg, mul, conj, det, xy,
                   gamma, q, frequencies, abssq, certificate, solve, disk)
from weak import theory, write


def coefficients(w, cutoff, depth=5):
    fields = [{}, {k: (F(1), F(0)) for k in LOW+tuple(map(neg, LOW))}]
    for n in range(2, depth+1):
        rhs = {}
        for i in range(1, n):
            for a, av in fields[i].items():
                for b, bv in fields[n-i].items():
                    k = add(a, b)
                    cross = det(xy(a), xy(b))
                    if not cross or (cutoff and q(k) > cutoff):
                        continue
                    x, y = mul(av, bv)
                    h = F(-cross, q(a))
                    rhs[k] = add(rhs.get(k, ZERO), (h*x, h*y))
        field = {}
        for k, v in rhs.items():
            if v == ZERO:
                continue
            assert (k[0]+k[1]-n) % 2 == 0
            a, b = gamma(q(k)), w*k[1]
            field[k] = mul(v, (a/(a*a+b*b), -b/(a*a+b*b)))
        fields.append(field)
    return fields


def energy(series, k, order):
    return sum(mul(series[i].get(k, ZERO), conj(series[order-i].get(k, ZERO)))[0]
               for i in range(1, order))


def differences(w):
    ref = coefficients(w, None)
    model = coefficients(w, 17)
    for k in LOW:
        assert all(ref[i].get(k) == model[i].get(k) for i in range(1, 5))
    assert energy(ref, P, 4) == theory(w)[0]/gamma(5)
    assert ref[2][PLUS][0] == F(7, 10)*gamma(13)/(gamma(13)**2+w*w)
    assert ref[2][MINUS][1] == -F(7, 10)*w/(gamma(17)**2+w*w)
    return tuple(energy(model, k, 6)-energy(ref, k, 6) for k in LOW)


def bracket():
    lo, hi = F(0), frequencies()["1"]
    assert differences(lo)[0] > 0 > differences(hi)[0]
    for _ in range(54):
        w = (lo+hi)/2
        if differences(w)[0] > 0:
            lo = w
        else:
            hi = w
    assert differences(lo)[0] > 0 > differences(hi)[0]
    return lo, hi


def rational(v):
    return f"{v.numerator}/{v.denominator}"


def derivative_bound(n):
    """Lipschitz constant in frequency for the UNFILTERED square difference."""
    return 2*(n-2)*F(10, 9)*(n-1)*16*(16/gamma(5))**(n-2)


def enclosure(lo, hi):
    """For any root of the p6 coefficient in this bracket."""
    w = (lo+hi)/2
    ref = coefficients(w, None, 7)
    model = coefficients(w, 17, 7)
    rows = []
    for n, k in ((6, R), (8, P)):
        center = energy(model, k, n)-energy(ref, k, n)
        radius = (hi-lo)/2*derivative_bound(n)
        assert center+radius < 0
        rows.append(dict(q=q(k), power=n, center_exact=rational(center),
                         radius_exact=rational(radius), center=center, radius=radius))
    return rows


def run(folder):
    mp.dps = 90
    f5 = mp.exp(-mp.mpf(2)/5)/5
    f10 = mp.exp(-mp.mpf(4)/5)/10
    lo, hi = bracket()
    mid = (lo+hi)/2
    specs = {**frequencies(), "left": lo, "right": hi, "near": mid}
    series, extra, states = [], [], []
    write(folder/"enclosure.csv", enclosure(lo, hi))
    for label, w in specs.items():
        p, r = differences(w)
        series.append(dict(j=label, w_exact=rational(w), w=w, p6_exact=rational(p),
                           r6_exact=rational(r), c5=f5*real(p), c10=f10*real(r)))
    write(folder/"series.csv", series)
    previous = None
    for b in range(8, 13):
        e = F(1, 2**b)
        ref, _ = solve(disk(320), e, mid)
        u, _ = solve(FOUR, e, mid, "a1")
        for name, v in (("Q320", ref), ("A1", u)):
            for (m, n), (xr, xi) in v.items():
                states.append(dict(b=b, model=name, m=m, n=n, re60=xr, im60=xi))
        rc = certificate(ref, e, mid, "galerkin", True)
        mc = certificate(u, e, mid, "a1", False)
        dp = abssq(u[P])-abssq(ref[P])
        dr = abssq(u[R])-abssq(ref[R])
        ratio = (rc["p_bound"]+mc["p_bound"])/abs(dp)
        e5, e10 = f5*real(dp), f10*real(dr)
        pair = mp.sqrt(e5*e5+e10*e10)
        order5, order_pair = "", ""
        if previous:
            order5 = mp.log(abs(previous[0]/e5), 2)
            order_pair = mp.log(previous[1]/pair, 2)
        previous = e5, pair
        extra.append(dict(b=b, signed5=e5, signed10=e10, err_pair=pair,
                          over8=e5/real(e**8), order5=order5, order_pair=order_pair,
                          radius_ratio=ratio))
    write(folder/"cancellation.csv", extra)
    write(folder/"near_states.csv", states)


if __name__ == "__main__":
    run(Path(__file__).resolve().parent/"data")
