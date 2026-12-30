"""Finite-aperture, exact surface decomposition.

Project each tangent-plane intercept and n times slope on the final
centred slope, then form the oriented 2x2 area. Its jump is zero across
homogeneous propagation or any common unimodular paraxial map. The sum
of jumps is the signed sagittal minus tangential refocus at the sensor.
The full non-paraxial remainder has an independent Duhamel expansion.

All optical signs use forward directions even in the inverse trace.
This is a bookkeeping identity. Large terms cancel and are not
individual design sensitivities.
"""

from pathlib import Path
import numpy as np, json, sys
from r5ast_exact import au, partition, fields, save


def cross(a, b):
    return a[..., 1] * b[..., 0] - a[..., 0] * b[..., 1]


def slope(model, theta, k, pupil):
    x = model.trace(theta, k, pupil)[0]
    z = float(model.z[-1])
    try:
        model.z[-1] = z + 64.0
        u = (model.trace(theta, k, pupil)[0] - x) / 64.0
    finally:
        model.z[-1] = z
    return x, u


def back(x, u, c, eta):
    # Intersect near spherical cap from the outgoing tangent plane;
    # refract back toward the original forward direction. eta=n'/n.
    w = 1.0 / np.sqrt(1.0 + (u * u).sum(0))
    v = u * w
    t = (x * x).sum(0)
    a = w - c * (x * v).sum(0)
    b = a * a - c * c * t
    h = 1.0 - eta * eta * (1.0 - b)
    if min(b.min(), h.min(), a.min()) <= 0.0:
        raise ValueError("Inaccessible inverse intersection")
    ci = np.sqrt(b)
    ct = np.sqrt(h)
    z = c * t / (a + ci) * w
    point = x + u * z
    du = ct - eta * ci
    vn = v * eta - c * point * du
    wn = w * eta + (1.0 - c * z) * du
    if wn.min() <= 0.0:
        raise ValueError("Nonforward branch")
    ui = vn / wn
    xi = point - ui * z
    return xi, ui


def decompose(model, theta, k, pupil, wt):
    o, s = slope(model, theta, k, pupil)
    x, u = o.copy(), s.copy()
    U = s - (s @ wt)[:, None]
    a = U**2 @ wt
    P = U * wt / a[:, None]

    def project(y):
        return ((y - (y @ wt)[:, None]) * P).sum(1)

    target = cross(project(o), np.ones(2))
    # image row of the ray-transfer matrix from current tangent plane.
    alpha, beta = 1.0, 0.0
    rows = []
    terms = []
    stop_error = 0.0
    s0 = 0.0
    for j in range(len(model.R) - 1, -1, -1):
        n, m = model.n[j : j + 2, k]
        c = 1.0 / model.R[j] if model.R[j] else 0.0
        q = (model.z[j + 1] - model.z[j]) / m
        Phi = (m - n) * c
        x = x - m * q * u
        beta = beta + alpha * q
        xi, ui = back(x, u, c, m / n)
        if j == model.idx:
            t = (xi * xi).sum(0)
            a0 = 1.0 - c * (xi * ui).sum(0)
            z = c * t / (a0 + np.sqrt(a0 * a0 - c * c * t * (1.0 + (ui * ui).sum(0))))
            stop_error = np.max(abs(xi + ui * z - model.radius * pupil))
        # local discrepancy from the ordinary paraxial diopter.
        dx = x - xi
        dp = m * u - n * ui + Phi * xi
        error = alpha * dx + beta * dp
        terms.append(error)
        h = project(xi)
        pv = n * project(ui)
        dh = project(dx)
        dP = project(dp)
        po = m * project(u)
        v1 = cross(h, dP)
        v2 = cross(dh, po)
        post = cross(project(x), po)
        pre = cross(h, pv)
        assert abs((post - pre) - v1 - v2) < 1.0e-10
        rows.append([v1, v2, v1 + v2, pre, post])
        s0 = max(s0, abs((post - pre) - v1 - v2))
        alpha -= beta * Phi
        x, u = xi, ui
    terms.append(alpha * x + beta * u)
    terms = np.stack(terms[::-1])
    matrix = np.stack(rows[::-1]) * 1.0e3
    exact = matrix[:, 2].sum() - target * 1.0e3
    residual = np.max(abs(terms.sum(0) - o))
    reverse = np.max(abs(u - np.array([0.0, np.tan(np.deg2rad(theta))])[:, None]))
    assert max(abs(exact), residual, reverse, stop_error) < 1.0e-6, (
        exact,
        residual,
        reverse,
        stop_error,
    )
    return o, s, terms, matrix, np.array([abs(exact), residual, reverse, stop_error, s0])


def energy(X, V, terms, w):
    # Shape [k,component,xy,pupil]. Orthogonal split of each
    # image-plane component onto the final score's five terms.
    x = (X @ w)[:, :, None]
    mu = x.mean(0)
    U = V - (V @ w)[:, :, None]
    D = X - x
    a = U**2 @ w
    b = (D * U) @ w
    free = (b / a)[:, :, None] * U
    mono = (b.sum(1) / a.sum(1))[:, None, None] * U
    field = b.sum() / a.sum() * U
    shifts = np.broadcast_to(x - mu, X.shape)
    Q = np.stack([D - free, free - mono, mono - field, field, shifts])
    assert np.max(abs(Q.sum(0) - (X - mu))) < 1.0e-9
    # Inner products are signed. Only the final sums are energies.
    M = terms - (terms @ w).mean(0)[None, :, :, None]
    E = 1.0e6 / 3.0 * np.einsum("lkab,kjab,b->jl", Q, M, w, optimize=True)
    mag = np.sqrt((M**2 @ w).sum((0, 2)) / 3.0) * 1000.0
    return E, mag


def audit(report, nr=16, nt=64, angles=fields):
    p, w = au.pupil(nr, nt)
    model = au.System(report)
    Y, V, W, E, N, err = [], [], [], [], [], []
    for theta in angles:
        data = [decompose(model, theta, k, p, w) for k in range(3)]
        a, b, c, d, e = map(np.stack, zip(*data))
        r, n = energy(a, b, c, w)
        Y.append(a)
        V.append(b)
        W.append(d)
        E.append(r)
        N.append(n)
        err.append(e)
    budget = partition(np.stack(Y), np.stack(V), w)
    W = np.stack(W)
    E = np.stack(E)
    N = np.stack(N)
    defect = np.max(abs(E.sum(1) - budget["energy_um2"]))
    assert defect < 1.0e-6, defect
    Wfc = W[:, 0, :, 2] - W[:, 2, :, 2]
    assert np.max(abs(Wfc.sum(1) - budget["blue_red_um"])) < 1.0e-6
    s = np.sum(E, (0, 1, 2))
    return dict(
        nr=nr,
        nt=nt,
        angles=angles,
        score=budget["score"],
        partition=budget["shares_pct"],
        sum_FC=budget["blue_red_um"],
        F_C_um=Wfc.tolist(),
        jump_um=W.tolist(),
        projected_um2=E.tolist(),
        summed_pct=(100.0 * E.sum(0) / s).tolist(),
        single_rms_um=N.tolist(),
        max_abs_error=np.stack(err).max((0, 1)).tolist(),
        energy_check_um2=float(defect),
    )


def run(key="f4n1", tag="r5ast_balance"):
    report = json.loads(Path("models/" + key + ".report.json").read_bytes())
    traces = []
    for nr in (16, 32):
        out = audit(report, nr, nr * 4)
        print("sum", nr, out["sum_FC"], out["max_abs_error"], out["energy_check_um2"], flush=True)
        print("edge", np.array(out["F_C_um"][-1]), flush=True)
        print("sum terms", np.array(out["summed_pct"]).sum(1), flush=True)
        traces.append(out)
    save(
        tag,
        dict(
            src=key,
            components=["paraxial"]
            + ["S" + str(i + 1) for i in range(len(report["prescription"]["surfaces"]))],
            jump=["slope", "height", "sum", "before", "after"],
            errors=["angle_split_um", "image_mm", "object_slope", "stop_miss_mm", "jump_balance_mm"],
            traces=traces,
        ),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
