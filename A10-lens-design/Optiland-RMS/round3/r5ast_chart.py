"""Two-parameter exact cement chart for an entire E4+E5 matrix.
At fixed reduced A=rho, the ratio s=k4/k5 makes all three physical
curvatures, Petzval, and the vector Snell momentum at the shared
interface affine. A necessary air-admissible interval follows by
intersecting quadratic intervals for an arbitrary incoming fan.
"""

from r5ast_trials import samples
from r5ast_module import G, lens, fields, module_matrix, save
from r5ast_screen import Screen
import numpy as np, sys


def control(B, L, rho, s):
    A, b, C, D = B.T
    n, m = L[..., 0, 1], L[..., 1, 1]
    h = 1.0 + rho * s
    k = b * s / h
    c = (1.0 - rho) * h / ((m - n) * b)
    return np.stack([k, c, 0.0 * s, 0.0 * s], axis=-1)


def powers(B, L, rho, s):
    A, b, C, D = B.T
    l = (rho - A) / b
    K = (1.0 - rho) * (1.0 + rho * s) / b
    r = (1.0 - D - (1.0 - rho) * s) / b
    return l, K, r


def pet(B, L, rho):
    """P=P0+P1*s, for P=sum(power/(n_in*n_out))."""
    A, b, C, D = B.T
    n, m = L[..., 0, 1], L[..., 1, 1]
    P0 = ((rho - A) / n + (1.0 - rho) / (n * m) + (1.0 - D) / m) / b
    P1 = (1.0 - rho) * (rho - n) / (n * m * b)
    return P0, P1


def refpet(B):
    n, m = B.L[:, 1]
    a, b, c, d = B.c[6:10]
    return (a - b) * (n - 1.0) / n + (c - d) * (m - 1.0) / m


def values(B, L, rho):
    A, b, C, D = B.T
    n, m = L[:, 0, 1], L[:, 1, 1]
    h = ((1.0 - rho) / (b * (m - n)))[:, None, None]
    a = ((rho - A) / (b * (n - 1.0)))[:, None, None]
    N = L[:, 0, :, None]
    x, y, u, v = B.infan.transpose(1, 0, 2)[:, None]
    w = 1.0 / np.sqrt(1.0 + u * u + v * v)
    u = u * w
    v = v * w
    dot = w - a * (u * x + v * y)
    radius = x * x + y * y
    d = dot * dot - radius * a * a
    F = np.sqrt(np.maximum(d, 1.0e-14))
    t = a * radius / (dot + F)
    x, y, z = x + t * u, y + t * v, t * w
    G = np.sqrt(np.maximum(1.0e-14, N * N - 1.0 + d))
    amp = G - F
    px = u - amp * a * x
    py = v - amp * a * y
    pz = w + amp * (1.0 - a * z)
    qx = x - px * z / pz
    qy = y - py * z / pz
    P = np.stack((py, -px, np.zeros_like(px)), axis=1)
    M = np.stack((pz * qy, -pz * qx, py * qx - px * qy), axis=1)
    J = P + h[:, None] * M
    T = h[:, None] * (rho[:, None, None, None] * M + (b * n)[:, None, None, None] * P)
    peak = np.sqrt((x * x + y * y).max((1, 2)))
    valid = ((d > 0.0) & (dot > 0.0) & (pz > 0.0)).all((1, 2)) & (abs(a[:, 0, 0]) * peak < 1.0)
    # J(s) = J + T*s, field and wavelength implicit.
    return J, T, peak, valid


def intervals(B, L, rho, rmin=None):
    A, b, C, D = B.T
    n, m = L[:, 0, 1], L[:, 1, 1]
    J, T, R, ok = values(B, L, rho)
    if rmin is not None:
        R = np.maximum(R, rmin)
    TL = 80.0 - (sum(B.d) - sum(B.d[6:9]))
    lo = np.zeros(len(n))
    hi = np.full(len(n), np.inf)

    def cut(z, d):
        nonlocal lo, hi, ok
        val = -z / np.where(d != 0, d, 1.0)
        lo = np.where(d > 0.0, np.maximum(lo, val), lo)
        hi = np.where(d < 0.0, np.minimum(hi, val), hi)
        ok &= (d != 0.0) | (z >= 0.0)

    cut(1.0, rho)
    cut(-2.0, b * n - 2.0 * rho)
    cut(m * b - 2.0, -2.0 * rho)
    cut(TL - m * b, TL * rho - b * n)
    q = (1.0 - rho) / (b * (m - n))
    a = (1.0 - D) / (b * (1.0 - m))
    v = (rho - 1.0) / (b * (1.0 - m))
    cut(1.0 - abs(q) * R, -abs(q) * R * rho)
    cut(1.0 - a * R, -v * R)
    cut(1.0 + a * R, v * R)
    ok &= abs((rho - A) / (b * (n - 1.0))) * R < 1.0
    aa = (T * T).sum(1)
    bb = (J * T).sum(1)
    cc = (J * J).sum(1)

    def solve(r2):
        g = cc - r2
        frac = bb * bb - aa * g
        valid = ok & ((frac >= 0.0) & ((aa > 0.0) | (g <= 0.0))).all((1, 2))
        rt = np.sqrt(np.maximum(0.0, frac))
        dn = np.where(aa > 0.0, aa, 1.0)
        l = np.maximum(lo, np.where(aa > 0.0, (-bb - rt) / dn, -np.inf).max((1, 2)))
        h = np.minimum(hi, np.where(aa > 0.0, (-bb + rt) / dn, np.inf).min((1, 2)))
        return np.column_stack((np.where(valid, l, np.inf), np.where(valid, h, -np.inf)))

    direct = solve(np.minimum(L[:, 0], L[:, 1])[:, :, None] ** 2)
    air = solve(1.0)
    return direct, air, (aa, bb, cc), R


def peak(abc, s):
    a, b, c = abc
    u = s[:, None, None]
    return np.sqrt(np.maximum(0.0, (a * u * u + 2.0 * b * u + c).max((1, 2))))


def analytic(B):
    a, b, K = B.P
    k = B.kL
    t = B.kR
    rho = 1.0 - K * t
    s = k / t
    return rho, s


def verify(tag="r5ast_chart"):
    from r5ast_inc import signed_report

    B = Screen(level=7)
    rho0, s0 = analytic(B)
    T = control(B, B.L, rho0, s0)
    assert np.max(abs(T - B.initial(B.L, True))) < 1.0e-12
    p0, p1 = pet(B, B.L, rho0)
    n, m = B.L[:, 1]
    l, K, r = B.full_power
    assert abs(p0 + s0 * p1 - l / n - K / (n * m) - r / m) < 1.0e-13
    rng = np.random.default_rng(119834)
    N = 150
    L = G[samples(B, 800, 4356)[:N]]
    rho = rng.uniform(1.1, 1.53, N)
    rho[0] = rho0
    s = rng.uniform(0.4, 1.45, N)
    s[0] = s0
    l, K, r = powers(B, L, rho, s)
    n, m = L[:, :, 1].T
    d, e = pet(B, L, rho)
    err = abs(l / n + K / (n * m) + r / m - d - e * s)
    J, Q, R, ok = values(B, L, rho)
    direct, air, abc, radii = intervals(B, L, rho)
    J2 = peak(abc, s)
    assert max(err) < 1.0e-12
    assert np.all((J2 < 1.0 + 1.0e-8) | ((air[:, 0] > s) | (air[:, 1] < s)))
    jerrs = []
    cerr = []
    pu = lens(7).nodes.T[:2]
    for j in np.flatnonzero(ok)[:25]:
        k = control(B, L[j], rho[j], s[j])
        c, t = B.form(L[j], k)
        assert (
            np.max(abs(c - np.array([l[j] / (n[j] - 1.0), k[1], k[1], r[j] / (1.0 - m[j])]))) < 1.0e-10
        )
        i = samples(B, 800, 4356)[j]
        z = B.direct(i, k, True)
        a = signed_report(z, pu, fields)[:, :, 1].transpose(1, 0, 2).reshape(3, -1)
        jerrs.append(float(np.max(abs(a - ((J[j] + s[j] * Q[j]) ** 2).sum(0)))))
        cerr.append(float(np.max(abs(B.T - module_matrix(c, t, L[j])))))
    assert len(jerrs) >= 18 and max(jerrs) < 1.0e-9
    stats = dict(
        test=119834,
        curves=N,
        petzval_error=max(err),
        max_momentum2_error=max(jerrs),
        max_abcd_error=max(cerr),
        checks=len(jerrs),
        anchor=dict(
            rho=rho0,
            s=s0,
            initial=J2[0],
            petzval=refpet(B),
            offset=p0,
            slope=p1,
            match_s=(refpet(B) - p0) / p1,
            air=air[0].tolist(),
            direct=direct[0].tolist(),
            S7_radius=radii[0],
        ),
    )
    save(tag, stats)
    print(stats, flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
