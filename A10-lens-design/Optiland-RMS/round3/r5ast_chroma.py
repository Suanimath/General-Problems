"""Petzval-constrained cement pairing on the exact d-line module.
Two arbitrary spectral Petzval responses reduce to a quadratic in rho.
No paraxial criterion is promoted to an actual RMS improvement.
"""

from r5ast_chart import control, analytic, pet, refpet
from r5ast_screen import Screen, Project
from r5ast_module import G, catalogue, save, module_matrix
from r5ast_trials import atomic, digest
import numpy as np, sys, time, hashlib, json
from pathlib import Path


def coeff(L):
    N = L[..., 0, :]
    M = L[..., 1, :]
    n = N[..., 1:2]
    m = M[..., 1:2]
    U = (N - 1.0) / ((n - 1.0) * N)
    V = (M - N) / ((m - n) * N * M)
    W = (M - 1.0) / ((m - 1.0) * M)
    return np.stack([U, V, W], axis=-1)


def responses(B, L, rho, s):
    A, b, C, D = B.T
    U, V, W = np.moveaxis(coeff(L), -1, 0)
    F = (
        (rho - A)[..., None] * U
        + ((1.0 - rho) * (1.0 + rho * s))[..., None] * V
        + ((1.0 - D) - (1.0 - rho) * s)[..., None] * W
    )
    return F / b


def petzval(B):
    n, m = B.L
    a, b, c, d = B.c[6:10]
    return (a - b) * (n - 1.0) / n + (c - d) * (m - 1.0) / m


def colour(B, L, rho, s):
    # Exact F,d,C ABCD for the three-sphere cement group.
    A, b, C, D = B.T
    N = L[..., 0, :]
    M = L[..., 1, :]
    n = N[..., 1:2]
    m = M[..., 1:2]
    h = n / N
    j = m / M
    u = (N - 1.0) / (n - 1.0)
    v = (M - N) / (m - n)
    w = (M - 1.0) / (m - 1.0)
    r = rho[..., None]
    t = s[..., None]
    ell = (r - A) * u / b
    K = (1.0 - r) * (1.0 + r * t) * v / b
    p = (1.0 - D - (1.0 - r) * t) * w / b
    A0 = 1.0 - v * j * (1.0 - r)
    D0 = 1.0 - v * h * (1.0 - r) * t
    Bc = b * (j + h * A0 * t) / (1.0 + r * t)
    Ac = A0 - ell * Bc
    Dc = D0 - p * Bc
    Cc = -K - p * Ac - ell * D0
    fact = h * A0 - r * j
    other = (r * m - n) * (h - j) / (m - n)
    return np.stack([Ac, Bc, Cc, Dc], axis=-1), fact, other


def solve(B, L, target, weight=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, -1.0]]), tolerance=1.0e-8):
    # Solve a_i+b_i*rho=(1-rho)*(v_i*rho-w_i)*s for i=0,1.
    A, b, C, D = B.T
    u, v, w = np.moveaxis(weight @ coeff(L), -1, 0)
    a = b * target + A * u - v - (1.0 - D) * w
    e = v - u

    def det(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    c2 = det(e, v)
    c1 = det(a, v) - det(e, w)
    c0 = -det(a, w)
    disc = c1 * c1 - 4.0 * c2 * c0
    half = -0.5 * (c1 + np.copysign(np.sqrt(np.maximum(0.0, disc)), c1))
    with np.errstate(all="ignore"):
        r0 = half / c2
        r1 = c0 / half
        roots = np.stack([r0, r1], axis=1)
        good = (disc >= -1.0e-14 * (c1 * c1 + abs(c2 * c0)))[:, None] & np.isfinite(roots)
        q, side = np.where(good)
        rho = roots[q, side]
        vec = rho[:, None] * v[q] - w[q]
        z = rho[:, None] * e[q] + a[q]
        k = np.argmax(abs(vec), axis=1)
        s = z[np.arange(len(q)), k] / (vec[np.arange(len(q)), k] * (1.0 - rho))
        err = np.max(abs(z - vec * ((1.0 - rho) * s)[:, None]), axis=1) / (1.0 + np.max(abs(z), axis=1))
        usable = np.isfinite(s) & (err < tolerance)
    return q[usable], rho[usable], s[usable], side[usable], err[usable]


def verify(tag="r5ast_chroma"):
    B = Screen()
    a = petzval(B)
    assert abs(a[1] - refpet(B)) < 1.0e-13
    rng = np.random.default_rng(90425)
    I = rng.choice(catalogue, (16000, 2))
    I = I[abs(G[I[:, 0], 1] - G[I[:, 1], 1]) > 0.025]
    L = G[I]
    n, m = L[:, :, 1].T
    rho = rng.uniform(0.7, 1.8, len(I))
    s = rng.uniform(0.18, 1.87, len(I))
    t = responses(B, L, rho, s)
    raw = colour(B, L, rho, s)
    c, d = B.form(L, control(B, L, rho, s))
    other = np.stack([module_matrix(c, d, L, w) for w in range(3)], axis=1)
    d0, d1 = pet(B, L, rho)
    target = np.column_stack([t[:, 1], t[:, 0] - t[:, 2]])
    idx, r, w, side, e = solve(B, L, target)
    if len(idx):
        obs = np.full(len(I), np.inf)
        np.minimum.at(obs, idx, abs(rho[idx] - r) + abs(s[idx] - w))
        t2 = responses(B, L[idx], r, w)
        err = np.max(abs(np.column_stack((t2[:, 1], t2[:, 0] - t2[:, 2])) - target[idx]), axis=1)
    values = dict(
        seed=90425,
        count=len(I),
        factor_err=float(np.max(abs(raw[1] - raw[2]))),
        matrices=float(np.max(abs(raw[0] - other))),
        pet=float(np.max(abs(t[:, 1] - d0 - s * d1))),
        recovered=int(sum(obs < 1.0e-6)),
        recovery_p99=float(np.quantile(obs, 0.99)),
        roots=len(idx),
        target_error=float(np.max(err)),
        anchor_P=a.tolist(),
        anchor_FC=float(a[0] - a[2]),
    )
    assert values["factor_err"] < 1.0e-12 and values["matrices"] < 1.0e-9 and values["pet"] < 1.0e-12
    assert values["recovery_p99"] < 1.0e-6 and values["target_error"] < 1.0e-8
    save(tag, values)
    print(values, flush=True)


def conjugate(B, L, rho, s):
    # True-glue branch exchange. Keep the three powers' d matrix and
    # both element curvature differences. This fixes Petzval at every
    # wavelength under the same glass identities.
    n, m = L[..., 0, 1], L[..., 1, 1]
    eta = (n - 1.0) / (m - 1.0)
    z = 1.0 - rho
    return 1.0 - eta * z * s, 1.0 / (eta * eta * s)


def inverse(B, L, target, weight=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, -1.0]])):
    A, b, C, D = B.T
    n, m = L[:, :, 1].T
    # Spectral Petzval is linear in two curvature differences.
    H = weight @ (1.0 - 1.0 / L.transpose(0, 2, 1))
    det = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] * H[:, 1, 0]
    with np.errstate(all="ignore"):
        t0, t1 = np.broadcast_to(target, (len(L), 2)).T
        d4 = (t0 * H[:, 1, 1] - t1 * H[:, 0, 1]) / det
        d5 = (t1 * H[:, 0, 0] - t0 * H[:, 1, 0]) / det
        T = 2.0 - A - D - b * ((n - 1.0) * d4 + (m - 1.0) * d5)
        K = (m - n) * (1.0 - A) + (n - 1.0) * T - (m - n) * (n - 1.0) * b * d4
        delta = K * K - 4.0 * (m - 1.0) * (n - 1.0) * T
        xi = 0.5 * (K + np.copysign(np.sqrt(np.maximum(0.0, delta)), K))
        roots = np.stack((xi / (m - 1.0), (n - 1.0) * T / xi), axis=1)
        choose = (T > 0.0) & (delta >= -1.0e-13 * K * K) & (abs(det) > 1.0e-13) & (m != n)
        j, k = np.where(choose[:, None] & np.isfinite(roots))
        z = roots[j, k]
        rho = 1.0 - z
        s = T[j] / (z * z)
        ok = (s > 0.0) & np.isfinite(s) & (1.0 + rho * s > 0.0)
    return j[ok], rho[ok], s[ok], k[ok]


def dualverify(tag="r5ast_dual"):
    B = Screen()
    r0, s0 = analytic(B)
    rng = np.random.default_rng(46219)
    I = rng.choice(catalogue, (24000, 2))
    I = I[abs(G[I[:, 0], 1] - G[I[:, 1], 1]) > 0.025]
    L = G[I]
    n, m = L[:, :, 1].T
    rho = rng.uniform(0.7, 1.7, len(L))
    s = rng.uniform(0.18, 1.87, len(L))
    r2, t = conjugate(B, L, rho, s)
    r3, u = conjugate(B, L, r2, t)
    c, d = B.form(L, control(B, L, rho, s))
    c2, d2 = B.form(L, control(B, L, r2, t))
    val = responses(B, L, rho, s)
    inv = np.column_stack([val[:, 1], val[:, 0] - val[:, 2]])
    j, r, w, k = inverse(B, L, inv)
    obs = np.full(len(I), np.inf)
    np.minimum.at(obs, j, abs(rho[j] - r) + abs(s[j] - w))
    m0 = responses(B, L, r2, t)
    E = np.max(abs(val - m0), axis=1)
    e = np.max(abs(np.diff(c2 - c, axis=1)), axis=1)
    rec = dict(
        seed=46219,
        count=len(I),
        P=float(max(E)),
        curvature=float(max(e)),
        involution=float(np.max(abs(r3 - rho) + abs(u - s))),
        roots=len(j),
        recovered=int(sum(obs < 1.0e-6)),
        recovery_p99=float(np.quantile(obs, 0.99)),
    )
    assert (
        rec["P"] < 1.0e-10
        and rec["curvature"] < 1.0e-10
        and rec["involution"] < 1.0e-11
        and rec["recovery_p99"] < 1.0e-6
    )
    I = B.ids[3:5][None]
    L = G[I]
    rho1, s1 = conjugate(B, L, r0, s0)
    from r5ast_inc import critical
    from r5ast_module import assess

    for key, R, S in (("near", np.atleast_1d(r0), np.atleast_1d(s0)), ("partner", rho1, s1)):
        y = control(B, L, R, S)
        c, d = B.form(L, y)
        v, g, af, sep, k = B.real(L, y, True)
        rep = B.direct(I[0], y[0], True)
        D = dict(
            rho=float(R[0]),
            s=float(S[0]),
            curves=c[0].tolist(),
            thickness=d[0].tolist(),
            slack=float(g.min()),
            ray_margin=float(k[0]),
            rms=float(np.linalg.norm(v[0])),
            split14=float(sep[0, -1, 0] - sep[0, -1, 2]),
        )
        try:
            D.update(critical=critical(rep), observed=assess(rep))
        except ValueError as e:
            D.update(physical_failure=str(e))
        rec[key] = D
        print(key, R, S, D["slack"], D["rms"], D.get("critical"), flush=True)
    save(tag, rec)
    print({k: v for k, v in rec.items() if not isinstance(v, dict)}, flush=True)


def seedset(B, I, target):
    L = G[I]
    ix, r, s, side = inverse(B, L, target)
    n = len(ix)
    if not n:
        return np.empty((0, 14)), [0, 0, 0]
    pair = I[ix]
    GG = L[ix]
    y = control(B, GG, r, s)
    c, d = B.form(GG, y)
    mask = (
        np.isfinite(c).all(1)
        & np.isfinite(d).all(1)
        & (np.max(abs(c), axis=1) < 0.3)
        & (d[:, [0, 2]].min(1) >= 1.0)
        & (d[:, [0, 2]].sum(1) < 54.0)
    )
    j = np.flatnonzero(mask)
    if not len(j):
        return np.empty((0, 14)), [n, 0, 0]
    L = GG[j]
    Y = y[j]
    s0 = B.limits(L, Y, True)
    # Nominal aperture start filter only. Rays determine true radii.
    use = (s0[:, 0] > -0.15) & (s0[:, 2] > -0.15) & (s0.min(1) > -1.5)
    k = np.flatnonzero(use)
    q = j[k]
    if not len(q):
        return np.empty((0, 14)), [n, len(j), 0]
    U = GG[q]
    M = colour(B, U, r[q], s[q])[0] - B.F
    power = np.linalg.norm(M * np.array([5.0, 0.18, 60.0, 2.16]), axis=(1, 2))
    primary = B.out[0] * M[:, :, :2] + B.out[1] * M[:, :, 2:]
    image = np.linalg.norm(primary * np.array([5.0, 0.18]), axis=(1, 2))
    bad = np.linalg.norm(np.minimum(0.0, s0[k]), axis=1)
    v = np.column_stack(
        [
            pair[q],
            side[q],
            r[q],
            s[q],
            image,
            power,
            bad,
            s0[k].min(1),
            image + 0.1 * power + 0.03 * bad,
            y[q],
        ]
    )
    return v, [n, len(j), len(q)]


def bands(tag="r5ast_all", shifts="0,-.000025,.000025,-.000075,.000075", cap="1200", half="0"):
    B = Screen(level=5)
    t = time.monotonic()
    a = petzval(B)
    K = int(cap)
    targets = [np.array([a[1], a[0] - a[2] + float(u)]) for u in shifts.split(",")]
    path = Path("runs/" + tag + "_parts")
    path.mkdir(exist_ok=True)
    N = len(catalogue)
    cfg = digest(["r5ast_chroma.py", "r5ast_module.py", "r5ast_chart.py", "r5ast_screen.py"])
    sig = hashlib.sha256((cfg + json.dumps([tag, shifts, cap, half, B.hash])).encode()).hexdigest()
    groups = []
    stats = []
    prices = []
    for i, goal in enumerate(targets):
        costs = []
        U = []
        for j in range(0, N, 18):
            f = path / ("%02d_%05d.npz" % (i, j))
            if not f.exists():
                a = catalogue[j : j + 18]
                rows = np.column_stack([np.repeat(a, N), np.tile(catalogue, len(a))])
                L = G[rows]
                active = abs(L[:, 0, 1] - L[:, 1, 1]) > 1.0e-6
                if int(half):
                    active &= L[:, 0, 1] < L[:, 1, 1]
                with np.errstate(all="ignore"):
                    q, z = seedset(B, rows[active], goal)
                take = []
                if len(q) > 0:
                    for side in [0, 1]:
                        m = np.flatnonzero(q[:, 2] == side)
                        for c in (5, 9):
                            take.extend(m[np.argsort(q[m, c], kind="stable")[:K]].tolist())
                q = q[np.unique(np.asarray(take, int))]
                atomic(f, sig=sig, rows=q, counts=[len(rows), int(sum(active)), *z])
            with np.load(f) as d:
                assert str(d["sig"]) == sig
                costs.append(d["counts"])
                U.append(d["rows"])
        out = np.vstack(U)
        cost = np.sum(costs, axis=0)
        v = []
        for side in (0, 1):
            k = np.flatnonzero(out[:, 2] == side)
            for c in (5, 9):
                z = k[np.argsort(out[k, c], kind="stable")[:K]]
                v.extend(z.tolist())
        q = out[np.unique(np.asarray(v, int))]
        record = np.column_stack([np.full(len(q), i), q])
        groups.append(record)
        stats.append(cost.tolist())
        prices.append(goal.tolist())
        print("band", i, cost, len(q), time.monotonic() - t, flush=True)
    C = np.vstack(groups)
    atomic("models/" + tag + ".npz", proposals=C, target=prices, counts=stats, digest=sig)
    save(
        tag,
        dict(
            sig=sig,
            pairs=N * N,
            target=prices,
            counts=stats,
            names=["cartesian_product", "admissible_index", "roots", "seed", "window"],
            retained=len(C),
            columns=[
                "group",
                "left",
                "right",
                "root",
                "rho",
                "s",
                "image",
                "phase",
                "deficit",
                "slack",
                "rank",
                "k4",
                "curv",
                "delta",
                "gap",
            ],
            elapsed=time.monotonic() - t,
        ),
    )


def retrace(src="r5ast_all", tag="r5ast_retrace", count="90"):
    from r5ast_chart import values

    a = np.load("models/" + src + ".npz")
    b = Screen(level=5)
    it = a["proposals"]
    T = a["target"]
    q = Project(b, True)
    t = time.monotonic()
    stats = []
    for start in range(0, len(it), 192):
        r = it[start : start + 192]
        L = G[r[:, 1:3].astype(int)]
        with np.errstate(all="ignore"):
            v, s, ast, S, disc = b.real(L, r[:, 11:], True)
            u, w = q.solve(v, s)
            reg = np.linalg.norm(
                w * np.r_[np.ones(12), np.ones(11) * 0.2, 0.0, 1.0, np.ones(18)], axis=1
            )
            J, V, R, ok = values(b, L, r[:, 4])
            sca = r[:, 5, None, None, None]
            inc = np.sqrt(np.max(np.sum((J + sca * V) ** 2, axis=1), axis=(1, 2)))
            p = np.linalg.norm(v, axis=1)
            bad = np.linalg.norm(np.minimum(s, 0.0), axis=1)
            xe = np.sqrt(np.maximum(0.0, u) + (0.004 * p) ** 2 + (0.1 * bad) ** 2 + (0.0002 * reg) ** 2)
        valid = ok & np.isfinite(xe) & (disc > 0.00005)
        stats.append(
            np.column_stack(
                [
                    np.where(valid, xe, np.inf),
                    p,
                    reg,
                    bad,
                    inc,
                    np.linalg.norm(ast, axis=1),
                    S[:, -1, 0] - S[:, -1, 2],
                    disc,
                ]
            )
        )
    cost = np.vstack(stats)
    chosen = []
    seen = set()
    for i in range(len(T)):
        for j in (0, 1):
            eligible = np.flatnonzero((it[:, 0] == i) & (it[:, 3] == j) & np.isfinite(cost[:, 0]))
            for k in eligible[np.argsort(cost[eligible, 0])[:2]]:
                if tuple(it[k, 1:3]) not in seen:
                    chosen.append(int(k))
                    seen.add(tuple(it[k, 1:3]))
    valid = np.flatnonzero(np.isfinite(cost[:, 0]))
    rankings = np.column_stack(
        [
            cost[valid, 0],
            np.hypot(cost[valid, 0], 0.015 * cost[valid, 1]),
            np.hypot(cost[valid, 0], 0.15 * cost[valid, 5]),
        ]
    )
    for k in valid[np.argsort(rankings, axis=0, kind="stable").ravel()]:
        if len(chosen) >= int(count):
            break
        if tuple(it[k, 1:3]) not in seen:
            chosen.append(int(k))
            seen.add(tuple(it[k, 1:3]))
    ix = np.array(chosen, int)
    assert len(ix) > 0
    rows = it[ix]
    I = rows[:, 1:3].astype(int)
    L = G[I]
    z = rows[:, 11:]
    rho, s = conjugate(b, L, rows[:, 4], rows[:, 5])
    alt = control(b, L, rho, s)
    primary = b.initial(L, True)
    X, Gid = b.seed(I, z)
    A = b.seed(I, alt)[0]
    P = b.seed(I, primary)[0]
    raw = np.broadcast_to(b.x, (len(I), len(b.x))).copy()
    from q4_core import h

    raw[:, 34:40] = h[I].reshape(len(I), 6)
    modes = ["power", "cement-contact", "cement-inverse", "cement-conjugate"]
    atomic(
        "models/" + tag + ".npz",
        x=np.stack([raw, P, X, A]),
        I=Gid,
        idx=ix,
        arms=modes,
        cement=[False, True, True, True],
        est=cost,
        src=src,
    )
    save(
        tag,
        dict(
            src=src,
            n=len(it),
            real=int(len(valid)),
            count=len(ix),
            modes=modes,
            supercritical=int(np.sum(cost[valid, 4] >= 1.0)),
            median=float(np.median(cost[valid, 0])),
            minimum=float(np.min(cost[valid, 0])),
            elapsed=time.monotonic() - t,
        ),
    )
    print(
        "retrace",
        len(valid),
        len(ix),
        np.min(cost[valid, 0]),
        np.max(cost[valid, 4]),
        time.monotonic() - t,
        flush=True,
    )


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
