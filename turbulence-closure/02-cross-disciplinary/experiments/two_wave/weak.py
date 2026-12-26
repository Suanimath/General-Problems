"""Generate all weak-amplitude data. Theory is evaluated only after each solve."""
import csv
from fractions import Fraction as F
from pathlib import Path

from mpmath import mp

from identify import four, real
from waves import (P, R, PLUS, MINUS, FOUR, LOW, B, CERT, abssq, certificate,
                   disk, frequencies, gamma, solve)

BETA = (8, 9, 10, 11, 12, 18)
CASES = {"Q80": disk(80), "Q160": disk(160), "Q320": disk(320), "low": LOW,
         "plus": (P, R, PLUS), "minus": (P, R, MINUS), "G17": disk(17),
         "A1": FOUR, "static": FOUR, "midpoint": FOUR}
PRIMARY = ("0", "1", "2", "3")


def fmt(x):
    if isinstance(x, F):
        x = real(x)
    if isinstance(x, mp.mpf):
        return mp.nstr(x, 24)
    return x


def write(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: fmt(v) for k, v in row.items()} for row in rows)


def theory(w):
    a, b = gamma(13), gamma(17)
    t, u = a/(a*a+w*w), b/(b*b+w*w)
    c = F(49, 50)
    xp = c*(F(3, 13)*t+F(7, 17)*u)
    return xp, -c*(t+u)-xp


def tail(e):
    m = 1/gamma(1)
    rho = 16*m*e
    v = 4*e*rho**2
    r = 4*e*rho**4/(1-rho)
    return 2*e*r+(v+r)**2


def ysq(u):
    return abssq(u[P]), abssq(u[R])


def observations(u, w, e, cert):
    """Compare independently computed complex modes at t=0 with asymptotics."""
    z1, z2 = [mp.mpc(*u[k])/B/real(e*e) for k in (PLUS, MINUS)]
    a, b = gamma(13), gamma(17)
    plus_lim = mp.mpf("0.7")/(real(a)+1j*real(w))
    minus_lim = -mp.mpf("0.7")/(real(b)-1j*real(w))
    xp, xr = theory(w)
    # Real part of the nonlinear amplitude inferred from the solved low modes.
    def power(k, damp, freq):
        x, y = u[k]
        return 2*(damp*(F(x, B)-e)-freq*F(y, B))/e**3
    p = power(P, gamma(5), F(0))
    r = power(R, gamma(10), w)
    yhat = gamma(5)*(abssq(u[P])-e*e)/e**4
    err = gamma(5)*cert["p_bound"]/e**4
    signal = xp/gamma(5)*e**4
    return dict(w=w, plus_re=z1.real, plus_im=z1.imag, minus_re=z2.real, minus_im=z2.imag,
                plus_gap=abs(z1-plus_lim), minus_gap=abs(z2-minus_lim), xp=p, xr=r,
                xp_limit=xp, xr_limit=xr, xp_gap=abs(p-xp), xr_gap=abs(r-xr),
                yhat=yhat, yhat_gap=abs(yhat-xp), yhat_radius=err,
                tau_gap=abs(a/(a*a+w*w)-b/(b*b+w*w)), zero_condition=32*e/gamma(1),
                tail_signal_ratio=3*tail(e)/signal)


def run(folder):
    mp.dps = 90
    g5, g10 = mp.exp(-mp.mpf(2)/5)/5, mp.exp(-mp.mpf(4)/5)/10
    states, table, certs, checks, dual, ident = [], [], [], [], [], []
    freq = frequencies()
    x = [freq[j]**2 for j in PRIMARY]
    limits = [theory(freq[j])[0] for j in PRIMARY]
    ident.append(dict(b="limit", bias=F(0), uncertainty=F(0), **four(x, limits)))
    prev = {}
    for b in BETA:
        e = F(1, 2**b)
        worst, y, uncertainties = {}, [], []
        for j, w in freq.items():
            solutions, certificates = {}, {}
            for name, keys in CASES.items():
                u, steps = solve(keys, e, w, name.lower())
                cert = certificate(u, e, w, name.lower(), name.startswith("Q"))
                solutions[name], certificates[name] = u, cert
                info = dict(b=b, j=j, model=name)
                for (m, n), (xr, xi) in u.items():
                    states.append(dict(**info, m=m, n=n, re60=xr, im60=xi))
                # ceil(10^76 * bound), recoverable exactly by dividing by 10^76.
                certs.append(dict(**info, iterations=steps,
                                  **{k+"76": -((-v*CERT)//1) for k, v in cert.items()}))
            assert solutions["A1"] == solutions["G17"]
            if j == "0":
                assert solutions["A1"] == solutions["static"]
            ref = solutions["Q320"]
            rp, rr = ysq(ref)
            rc = certificates["Q320"]
            obs = observations(ref, w, e, rc)
            checks.append(dict(b=b, j=j, **obs))
            if j in PRIMARY:
                y.append(obs["yhat"])
                uncertainties.append(obs["yhat_radius"])
            # On the low support no ordered input produces a nonzero retained
            # Fourier term. NGM4 and NGM6 therefore reuse the low state exactly.
            for name in (*CASES, "NGM4", "NGM6"):
                src = "low" if name.startswith("NGM") else name
                p, r = ysq(solutions[src])
                d5, d10 = g5*real(p-rp), g10*real(r-rr)
                error = abs(d5)
                pair = mp.sqrt(d5*d5+d10*d10)
                raw = abs(p-rp)
                radius = rc["p_bound"]+certificates[src]["p_bound"]
                order = pair_order = ""
                if b in (9, 10, 11, 12) and error and pair:
                    old, oldpair = prev[j, name]
                    order = mp.log(old/error, 2) if old else ""
                    pair_order = mp.log(oldpair/pair, 2) if oldpair else ""
                prev[j, name] = error, pair
                table.append(dict(b=b, j=j, model=name, y5=g5*real(p), y10=g10*real(r),
                                  signed5=d5, err5=error, err_pair=pair, order5=order,
                                  order_pair=pair_order, over4=error/real(e**4),
                                  over6=error/real(e**6),
                                  radius_ratio=radius/raw if raw and not src.startswith("Q") else ""))
                if j in ("0", "3"):
                    worst[name] = max(worst.get(name, 0), error/real(e**4))
        dual.append(dict(b=b, A5=g5*real((limits[0]-limits[3])/(2*gamma(5))),
                         **{k: worst[k] for k in worst if not k.startswith("Q")}))
        ident.append(dict(b=b, bias=max(abs(a-bb) for a, bb in zip(limits, y)),
                          uncertainty=max(uncertainties), **four(x, y, max(uncertainties))))
    for name, rows in [("weak_states", states), ("weak", table), ("bounds", certs),
                       ("coefficients", checks), ("two", dual), ("four", ident)]:
        write(folder/(name+".csv"), rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent/"data"
    root.mkdir(exist_ok=True)
    run(root)
