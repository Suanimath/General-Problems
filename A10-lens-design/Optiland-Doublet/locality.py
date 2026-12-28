"""Stationarity diagnostics without changing the submitted prescription or EPD.

The last free detector coordinate is projected out by least squares.
The Hessian uses a centered stencil with Richardson correction. All scores
and perturbations are local conditional diagnostics, never official scores.
"""
from base import evalcpu, load, NC
from pathlib import Path
import json
import numpy as np


def profile(z, i, slot, k):
    def residual(offset):
        x = z.copy()
        x[6] += offset
        return evalcpu(x, i, slot, k, 0.)[0][:-NC] * 50.
    r = residual(0.)
    # Unit defocus coordinate advances the physical sensor by 0.1 mm.
    slope = (residual(1.) - residual(-1.)) * .5
    optimum = -(slope @ r) / (slope @ slope)
    result = r + optimum * slope
    return result @ result, optimum * .1, r @ r


def diagnose(name):
    z, i, slot = load(name)
    assert slot == 10
    scales = np.array([.05, .5, .5, 1., .01, .5])
    center, defocus, raw = profile(z, i, slot, 5)

    def merit(x, delta_efl=0.):
        u = z.copy()
        u[:6] += scales * x
        u[8] += delta_efl
        return profile(u, i, slot, 4)[0]

    def stencil(step):
        e = step * np.eye(6)
        zero = merit(e[0] * 0.)
        p = np.array([merit(h) for h in e])
        n = np.array([merit(-h) for h in e])
        H = np.diag((p + n - 2. * zero) / step**2)
        G = (p - n) / (2. * step)
        for a in range(6):
            for b in range(a):
                r, s = e[a], e[b]
                dx = merit(r+s) + merit(-r-s) - merit(r-s) - merit(-r+s)
                H[b, a] = H[a, b] = dx / (4. * step**2)
        return H, G

    reports = []
    old = None
    for step in [.004, .002, .001, .0005]:
        new = stencil(step)
        if old is not None:
            H, g = [(4. * v - w) / 3. for v, w in zip(new, old)]
            lam = np.linalg.eigvalsh(H)
            step_fit = -np.linalg.solve(H, g)
            reports.append(dict(h=step, scaled_eigenvalues=lam.tolist(),
                                scaled_gradient=g.tolist(), condition=lam[-1]/lam[0],
                                local_quadratic_gain=-.5 * (g @ step_fit),
                                adjusted_delta=merit(step_fit) - merit(step_fit * 0.)))
        old = new
    # Compute an inward difference at the EFL limit (left derivative).
    derivatives = []
    for h in [.01, .005, .0025, .00125]:
        zero = np.zeros(6)
        left = (3.*merit(zero) - 4.*merit(zero, -h) + merit(zero, -2*h))/(2.*h)
        derivatives.append(dict(step_mm=h, partial_dM_df=left))
    results = dict(raw_score=raw, projected_score=center, sensor_shift_mm=defocus,
                   scales=scales.tolist(), variables=["100c0","100c1","100c2","t0/10","gap/10","t1/10"],
                   stencil=reports, efl_derivative_per_mm=derivatives)
    Path("runs/locality.json").write_text(json.dumps(results, indent=2)+"\n")
    print("sensor projection mm", defocus, "score change", center-raw)
    for s in reports:
        print("step", s["h"],"spectrum", s["scaled_eigenvalues"],
              "predicted gain", s["local_quadratic_gain"], "actual delta", s["adjusted_delta"])
    print("df", [s["partial_dM_df"] for s in derivatives])


if __name__ == "__main__":
    diagnose("plane")
