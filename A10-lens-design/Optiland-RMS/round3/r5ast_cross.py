"""Regular continuation across K=0 with a fixed matrix and Petzval.
Variables are signed tau=K*sqrt(k*k') and h=sqrt(k'/k).
At tau=0, the two internal air-spaced powers cancel exactly.
"""

from fractions import Fraction as F
import random, sys
import numpy as np
from r5ast_fold import Split
from r5ast_module import module_matrix, save
from r5ast_screen import Screen, Project
from r5ast_trials import atomic
from r5ast_rational import power, space, stack


def form(a, d, b, tau, h):
    g = b * (2 - a - d - tau * tau) / (1 - a * d)
    p = (a - 1 + h * tau) / (b - g)
    q = (d - 1 + tau / h) / (b - g)
    R = (h * (b - g * d) + (b - g * a) / h - (b + g) * tau) / (b - g) ** 2
    k = 1 / (h * R)
    t = h / R
    return p, q, k, t, g, R


def passage(r, tau, u):
    a, d, t, eta, b = r.hyperbola(0.0)
    h = np.sqrt(eta) * np.exp(u)
    p, q, k, w, g, R = form(a, d, b, tau, h)
    c8 = p / (1.0 - r.n)
    c9 = q / (r.m - 1.0)
    return np.stack([k, c8, c9 - c8, g + 0.0 * k], -1), R


def proof(tag="r5ast_fractions"):
    rng = random.Random(240523)

    def q():
        return F(rng.randint(-65, 65), rng.randint(3, 33))

    counts = [0, 0, 0]
    both = [0, 0, 0]
    for i in range(850):
        a, d, b, tau, h = q(), q(), abs(q()), q() if i % 3 else F(0), abs(q())
        n, m = 1 + abs(q()), 1 + abs(q())
        x, y = q(), q()
        if not b or not h or n == 1 or m == 1 or 1 - a * d == 0:
            continue
        A = a - b * (n - 1) * x
        D = d - b * (m - 1) * y
        C = (A * D - 1) / b
        records = []
        eta = (n - 1) / (m - 1)
        for ratio in [h, eta / h]:
            try:
                p, r, k, t, g, R = form(a, d, b, tau, ratio)
            except ZeroDivisionError:
                break
            l = (n - 1) * x - p
            j = (m - 1) * y - r
            K = p + r - g * p * r
            assert K == tau * R and K * t == ratio * tau and K * k == tau / ratio
            M = stack(power(l), space(k), power(p), space(g), power(r), space(t), power(j))
            assert M == (A, b, C, D)
            c = (l / (n - 1), p / (1 - n), r / (m - 1), j / (1 - m))
            assert c[0] - c[1] == x and c[2] - c[3] == y
            records.append(c)
            counts[0 if tau < 0 else 2 if tau > 0 else 1] += 1
        if len(records) == 2:
            assert len(set(u - v for u, v in zip(*records))) == 1
            both[0 if tau < 0 else 2 if tau > 0 else 1] += 1
    print("fractions", counts, both, flush=True)
    save(
        tag, dict(seed=240523, sign=["negative", "zero", "positive"], evaluations=counts, partners=both)
    )


def sweep(tag="r5ast_cross", n="50", h="66"):
    B = Screen(level=5)
    x = Split(B.x, False)
    r = x.r
    a, d, t, eta, b = r.hyperbola(0.0)
    T = float(np.sqrt(t))
    tau0 = r.sign * np.sqrt(r.hyperbola(r.gap)[2])
    # Include the anchored chart point and the zero-power set exactly.
    axis = np.unique(np.r_[np.linspace(-T * 0.99999, T * 0.99999, int(n) * 2 + 1), tau0, 0.0])
    levels = np.unique(np.r_[np.linspace(-1.68, 1.68, 2 * int(h) + 1), r.u, -r.u, 0.0])
    t, u = np.meshgrid(axis, levels, indexing="ij")
    tau = t.ravel()
    U = u.ravel()
    L = np.broadcast_to(B.L, (len(U), 2, 3))
    y, R = passage(r, tau, U)
    c, g = B.form(L, y)
    matrix = module_matrix(c, g, L)
    error = np.max(abs(matrix - r.M), 1)
    c0, _ = B.form(B.L, passage(r, tau0, r.u)[0])
    assert np.max(abs(c0 - B.c[6:10])) < 1.0e-12
    good = (
        (R > 0.0)
        & (g[:, [0, 2]].min(1) > 1.0)
        & (g[:, [0, 2]].max(1) < 55.0)
        & (abs(c).max(1) < 0.3)
        & (error < 1.0e-8)
    )
    J = Project(B, False)
    idx = np.flatnonzero(good)
    cost = np.full((len(U), 7), np.nan)
    for i in range(0, len(idx), 256):
        j = idx[i : i + 256]
        with np.errstate(all="ignore"):
            v, s, r0, S, domain = B.real(L[j], y[j], False)
            m, q = J.solve(v, s)
            h = np.linalg.norm(np.minimum(s, 0.0), axis=1)
            score = np.linalg.norm(v.reshape(len(j), 5, -1)[:, :, :-1], axis=(1, 2))
            distortion = np.max(v.reshape(len(j), 5, -1)[:, :, -1], axis=1)
            cost[j] = np.column_stack(
                [
                    score,
                    h,
                    domain,
                    S[:, -1, 0] - S[:, -1, 2],
                    np.linalg.norm(r0, axis=1),
                    np.sqrt(m),
                    distortion,
                ]
            )
    rows = []
    for name, zone in zip(("left", "cross", "right"), (tau < 0.0, tau == 0.0, tau > 0.0)):
        real = zone & (cost[:, 2] > 1.0e-6) & np.isfinite(cost).all(1)
        mechanical = real & (cost[:, 1] < 1.0e-7)
        gate = mechanical & (cost[:, 6] < 1.0e-7)
        v = dict(
            region=name,
            total=int(sum(zone)),
            good=int(sum(good & zone)),
            propagating=int(sum(real)),
            provisional_geometry=int(sum(mechanical)),
            window=int(sum(gate)),
        )
        for label, fit in (("propagate", real), ("mechanical", mechanical), ("full", gate)):
            js = np.flatnonzero(fit)
            if len(js):
                k = js[np.argmin(cost[js, 0])]
                v[label] = dict(
                    raw=cost[k].tolist(),
                    tau=float(tau[k]),
                    u=float(U[k]),
                    g=float(y[k, -1]),
                    proposal=y[k].tolist(),
                )
        print(v, flush=True)
        rows.append(v)
    atomic("models/" + tag + ".npz", tau=axis, u=levels, y=y, R=R, cost=cost, mat_error=error)
    save(
        tag,
        dict(
            base_tau=tau0,
            base_u=r.u,
            T0=T * T,
            singularity=b * (2.0 - a - d) / (1.0 - a * d),
            axis=len(axis),
            levels=len(levels),
            rows=rows,
            metrics=["rms", "geometry", "domain", "FC", "FC_energy_root", "proposal", "distortion"],
        ),
    )


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
