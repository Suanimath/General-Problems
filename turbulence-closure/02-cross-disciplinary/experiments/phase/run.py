"""Reproduce the preregistered comparisons and separately labelled follow-ups."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from mpmath import mp

from certificates import diagnostic, phase_move, project, radius, spectral_bound, weights
from residual import predictor
from solver import (A, B, C, condition, cross, diff1, disk, energy, flux, moment, neg,
                    norm2, ordered_at, q, series_eval, solve, sqdist, sub)

K = 4
N = 12
CASES = ("negative", "viscous", "positive", "phase")
WIDTHS = (8, 32, 128, 512)
EXPONENTS = range(3, 19)
OUT = Path(__file__).resolve().parent / "data"


def pack(v):
    if isinstance(v, (str, int)):
        return str(int(v)) if isinstance(v, bool) else str(v)
    return mp.nstr(v, 23, min_fixed=0, max_fixed=1)


def maxgap(a, b):
    return max(abs(x - b.get(k, 0)) for k, x in a.items())


def restrict(w):
    return {k: v for k, v in w.items() if q(k) <= K ** 2}


def hermitian_error(w):
    return max(abs(x - mp.conj(w.get(neg(k), 0))) for k, x in w.items())


def flux_prime(u, du):
    """Differentiate the ordered convection diagnostic, with both signs of every mode."""
    result = mp.zero
    for k in disk(1):
        for p in u.keys() | du.keys():
            r = sub(k, p)
            v = (du.get(neg(k), 0) * u.get(p, 0) * u.get(r, 0)
                 + u.get(neg(k), 0) * du.get(p, 0) * u.get(r, 0)
                 + u.get(neg(k), 0) * u.get(p, 0) * du.get(r, 0))
            result += mp.re(v) * cross(p, r) / q(p)
    return result


def triple_derivative(u, du, triple):
    i, j, k = triple
    return mp.re(du.get(i, 0) * u.get(j, 0) * u.get(k, 0)
                 + u.get(i, 0) * du.get(j, 0) * u.get(k, 0)
                 + u.get(i, 0) * u.get(j, 0) * du.get(k, 0))


def dprime(u, du):
    return mp.fsum(mp.re(mp.conj(v) * du.get(k, 0)) * (q(k) - 4) / q(k)
                   for k, v in u.items())


def derivative_check(st, ref, ng, case):
    u, force, nu, alpha = st
    w = ng.coeffs[0]
    ordered = {k: ordered_at(k, w, ng.m, ng.s) - (alpha + nu * q(k)) * w.get(k, 0)
               + mp.exp(-ng.s * q(k)) * force.get(k, 0) for k in disk(K)}
    dm, dt = ng.decode(ng.coeffs[1]), ref.coeffs[1]
    Dm, Dt = dprime(u, dm), dprime(u, dt)
    row = dict(ordered_ode_gap=maxgap(ordered, ng.coeffs[1]), Dfine=Dt, Dngm=Dm)
    # Theory is used only after differentiating the independently evolved states.
    def eps(i):
        x, p = i * ng.s, ng.m + 1
        return x ** p * mp.hyp1f1(p, p + 1, -x) / mp.factorial(p)

    sign = {"negative": 1, "viscous": 1, "positive": -1, "phase": 0}[case]
    beta_star = sign * mp.mpf(".6") * mp.sqrt(15) * u[B] * eps(8)
    row.update(S7_expected=beta_star - 24 * nu, S9_expected=beta_star,
               S7_abs_gap=abs(Dm - (beta_star - 24 * nu)),
               S9_abs_gap=abs(Dm - Dt - beta_star))
    if case == "phase":
        prime = flux_prime(u, dm) - flux_prime(u, dt)
        model = 30 * (u[B] ** 2 / 100 * eps(8) - mp.mpf(".16") * eps(2)
                      + mp.mpf(".24") * eps(-2))
        row.update(Jprime=flux_prime(u, dt), P3_ode=prime, P3_expected=model,
                   P3_abs_gap=abs(prime - model))
        for name, triple, target in [
                ("abc", (A, B, C), mp.mpf("1.5") * u[B] ** 2 * eps(8) - 24 * eps(2)),
                ("abd", (A, neg(B), sub(B, A)), 0),
                ("ace", (A, neg(C), sub(C, A)), 24 * eps(-2))]:
            delta = triple_derivative(u, dm, triple) - triple_derivative(u, dt, triple)
            row[name], row[name + "_abs_gap"] = delta, abs(delta - target)
    return row


def reference_rows(st, r8, r12, data):
    """Common endpoint diagnostics. No predictor uses the truth."""
    result = {}
    use_phase = mp.im(st[0][C]) != 0
    predictors = {d: predictor(*st, d) for d in (1, 2)} if use_phase else {}
    for d, obj in predictors.items():
        assert max(q(k) for a in obj.terms for k in a) <= r8.K ** 2
    for n in EXPONENTS:
        h = mp.mpf(10) ** -n
        ref, coarse_ref = r12.value(h), r8.value(h)
        low, low8 = restrict(ref), restrict(coarse_ref)
        J = flux(ref)
        Jr = flux(low)
        row = dict(low=low, low8=low8, h=h, tail12=r12.tail(h), tail8=r8.tail(h),
                   time12=diff1(ref, r12.value(h, drop=4)),
                   time8=diff1(coarse_ref, r8.value(h, drop=4)),
                   grid_low=diff1(low, low8), grid_J=abs(J-flux(coarse_ref)),
                   herm12=hermitian_error(ref))
        if not use_phase:
            row["bounds"] = {avg: spectral_bound(*st, h, avg) for avg in (False, True)}
        else:
            p, delta, rl, rh, H = radius(*st, h, K)
            mu = diagnostic(p, K)
            hidden = norm2({k: v for k, v in ref.items() if q(k) > K*K})
            ratio = max(abs(ref.get(k, 0) - p[k]) / delta[k] for k in p)
            data["radius"].append(dict(
                n=n, h=h, J12=J, low12=Jr, center=mu, rho_L=rl, rho_H=rh,
                disk_ratio=ratio, low_ratio=abs(Jr - mu) / rl,
                unseen_ratio=abs(J - Jr) / rh, total_ratio=abs(J - mu) / (rl + rh),
                hidden_norm=hidden, hidden_bound=H, hidden_ratio=hidden/H,
                triad_eval_gap=abs(Jr-diagnostic(low, K)),
                hidden_power=J-Jr, center_error=abs(J-mu)))
            row["intervals"] = {"R4_low": (Jr, mu, rl), "R45": (J, mu, rl + rh)}
            for d, pred in predictors.items():
                v, m, E, cs, linear = pred.at(h)
                e = norm2({k: ref.get(k, 0) - v.get(k, 0) for k in v.keys() | ref.keys()})
                data["predictor"].append(dict(
                    n=n, h=h, degree=d, modes=len(v), max_q=max(map(q, v)), mu=m, E=E,
                    state_error=e, state_ratio=e/E, center_error=abs(J-m), CS=cs,
                    gradient=linear, CS_ratio=abs(J-m)/cs, gradient_ratio=abs(J-m)/linear))
                for method, rho in [("cs", cs), ("grad", linear)]:
                    row["intervals"][f"v{d}_{method}"] = (J, m, rho)
        result[n] = row
    return result


def compare_spectrum(data, info, x, y, a, b, mean, method):
    raw = sqdist(x, y)
    gap, slack = moment(x, a) - b, b - moment(y, a)
    z, cert = project(x, a, b)
    exact, cert2 = project(x, a, b, strict=True)
    post, post2 = sqdist(z, y), sqdist(exact, y)
    data["spectrum"].append(dict(
        **info, mean=mean, method=method, b=b, signed_gap=gap, true_slack=slack,
        trigger=gap > 0, raw=raw, post=post, gain=raw-post, certificate=cert,
        after_gap=moment(z, a) - b, strict_post=post2, strict_gain=raw-post2,
        strict_cert=cert2, strict_gap=moment(exact, a) - b,
        worsened_shells=sum(abs(z[j]-y[j]) > abs(x[j]-y[j]) for j in x)))


def compare_phase(data, info, w, spectrum_error, intervals):
    for method, (y, mu, rho) in intervals.items():
        trial, angle, cert, x, z, p = phase_move(w, K, mu, rho)
        raw, after = abs(x - y), abs(z - y)
        # Additional policy aims for the center, accepting only a positive worst-case gain.
        _, rad, _, _, zc, _ = phase_move(w, K, mu, 0)
        center_cert = (x-mu) ** 2 - (zc-mu) ** 2 - 2 * rho * abs(zc-x)
        if center_cert <= 0:
            zc, center_cert, rad = x, mp.zero, mp.zero
        delta = max(abs(abs(trial[k]) ** 2 - abs(w[k]) ** 2) for k in w)
        data["phase"].append(dict(
            **info, method=method, x=x, y=y, mu=mu, rho=rho, margin=rho-abs(mu-y),
            signed_raw=x-y, raw=raw, after=after, angle=angle, trigger=angle != 0,
            gain=raw**2-after**2, certificate=cert, miss=abs(z-p), reachable=abs(z-p)<mp.mpf("1e-65"),
            energy_drift=delta, spectrum_error=spectrum_error,
            center_error=abs(mu-y), center_trigger=rad != 0, center_after=abs(zc-y),
            center_gain=raw**2-(zc-y)**2, center_cert=center_cert))


def run_case(case, data):
    st = condition(case)
    ref8, ref12 = (solve(*st, Kf, degree=N) for Kf in (8, 12))
    ref = reference_rows(st, ref8, ref12, data)
    for inv in WIDTHS:
        s = mp.one / inv
        a = weights(K, s)
        avg12, avg8 = (v.mean_coeffs(K, s) for v in (ref12, ref8))
        for m in (2, 3):
            base = dict(case=case, inv_s=inv, ngm=2*m)
            ng = solve(*st, K, m, s, N)
            data["derivatives"].append(dict(**base, **derivative_check(st, ref12, ng, case)))
            avg_m = ng.mean_coeffs(K, 0)
            for n, fine in ref.items():
                h = fine["h"]
                info = dict(**base, n=n, h=h)
                v = ng.value(h)
                w = ng.decode(v)
                x, y = energy(v, K), energy(fine["low"], K, s)
                xa, ya = series_eval(avg_m, h), series_eval(avg12, h)
                common = {k: fine[k] for k in ("tail12", "tail8", "time12", "time8",
                                                 "grid_low", "grid_J", "herm12")}
                data["resolution"].append(dict(
                    **info, **common, ng_tail=ng.tail(h),
                    ng_time=diff1(v, ng.value(h, drop=4)), ng_herm=hermitian_error(v),
                    flux_eval_gap=abs(flux(w)-diagnostic(w, K)),
                    grid_spec=mp.sqrt(sqdist(y, energy(fine["low8"], K, s))),
                    grid_mean_spec=mp.sqrt(sqdist(ya, series_eval(avg8, h)))))
                if case == "phase":
                    compare_phase(data, info, w, mp.sqrt(sqdist(x, y)), fine["intervals"])
                else:
                    for mean, trial, target in ((False, x, y), (True, xa, ya)):
                        for kind, b in [("S2", mp.zero), ("S9", fine["bounds"][mean])]:
                            compare_spectrum(data, info, trial, target, a, b, mean, kind)
    print(f"{case} complete", flush=True)


def write_data(data, out):
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in data.items():
        cols = dict.fromkeys(k for row in rows for k in row)
        with (out / f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(cols), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: pack(v) for k, v in row.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dps", type=int, default=85)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.dps < 75:
        p.error("Use at least 75 decimal digits")
    mp.dps = args.dps
    data = defaultdict(list)
    for case in CASES:
        run_case(case, data)
    write_data(data, args.out)


if __name__ == "__main__":
    main()
