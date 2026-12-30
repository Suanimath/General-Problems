"""RMS E4-E5 finite-aperture module inverse at prescribed ABCD.
Trace the actual aimed incident fan. Preserve the full d-line matrix
exactly. Match outgoing phase-space coordinates, then release the matrix
and optimize on all scoring fields. Physical contacts are checked afresh.
"""

from r5ast_exact import au, assess, save, fields as fields
import numpy as np, sys, json, hashlib, copy
from pathlib import Path
import q4_core as qc
from q4_core import G, h as h, catalogue, desc as desc


def system_matrix(curves, lengths, n):
    # curves (..., k), lengths (..., k), n (..., k+1). Include last propagation.
    A, B, C, D = 1.0, 0.0, 0.0, 1.0
    for a in range(curves.shape[-1]):
        p = curves[..., a] * (n[..., a + 1] - n[..., a])
        C = C - p * A
        D = D - p * B
        u = lengths[..., a] / n[..., a + 1]
        A = A + C * u
        B = B + D * u
    return np.stack((A, B, C, D), axis=-1)


def module_matrix(c, d, L, which=1):
    n = L[..., 0, which]
    m = L[..., 1, which]
    o = np.ones_like(m)
    return system_matrix(
        c, np.concatenate((d, 0.0 * d[..., :1]), axis=-1), np.stack((o, n, o, m, o), axis=-1)
    )


class Module:
    def __init__(self, key="f4n1"):
        file = Path("models/" + key + ".report.json")
        self.report = report = json.loads(file.read_text())
        self.key = key
        self.hash = hashlib.sha256(file.read_bytes()).hexdigest()
        self.x, self.ids, self.cfg = qc.baseline(key)
        assert self.cfg["slot"] == 11 and not self.cfg["cement"]
        self.L = G[self.ids[3:5]]
        self.base = au.System(report)
        self.c = 1.0 / np.array(self.base.R)
        self.d = np.diff(self.base.z)
        self.s = 0.01 * float(self.cfg["z"][0]) / self.c[0]
        c, d = self.c[6:10], self.d[6:9]
        n, m = self.L[:, 1]
        self.nom = np.array([d[0] / n, c[1], c[2] - c[1], d[1]])
        self.T = module_matrix(c, d, self.L)
        self.out = system_matrix(self.c[10:], self.d[10:], self.base.n[10:, 1])
        self.out[1] += self.out[0] * self.d[9]
        p = (1.0 - n) * c[1]
        q = (m - 1.0) * c[2]
        K = p + q - d[1] * p * q
        self.P = p, q, K
        self.kL = d[0] / n + d[1] * q / K
        self.kR = d[2] / m + d[1] * p / K
        self.full_power = np.array([(n - 1.0) * c[0], K, (1.0 - m) * c[3]])
        self.F = np.array([module_matrix(c, d, self.L, w) for w in range(3)])
        self.L0 = np.array(G[self.ids])

    def form(self, L, y):
        """Input y=(reduced left thickness k, common curvature,
        difference of middle curvatures, gap). Use gap=difference=0 for
        cement. Continuous in a separating diopter until a chart pole.
        """
        A, B, C, D = self.T
        n, m = L[..., 0, 1], L[..., 1, 1]
        k, a, dc, g = np.moveaxis(y, -1, 0)
        p = (1.0 - n) * a
        q = (m - 1.0) * (a + dc)
        K = p + q - g * p * q
        z = 1.0 - g * q - K * k
        k2 = (B - (1.0 - g * p) * k - g) / z
        l = (1.0 - g * p - K * k2 - A) / B
        r = (z - D) / B
        c = np.stack((l / (n - 1.0), a, a + dc, r / (1.0 - m)), axis=-1)
        d = np.stack((n * k, g, m * k2), axis=-1)
        return c, d

    def initial(self, L, cement=False, mode="split"):
        k, a, b, g = self.nom
        n, m = L[..., 0, 1], L[..., 1, 1]
        p, q, K = self.P
        o = np.ones_like(n)
        if cement:
            return np.stack((o * self.kL, K / (m - n), 0.0 * o, 0.0 * o), axis=-1)
        if mode == "split":
            left = p / (1.0 - n)
            right = q / (m - 1.0)
            return np.stack((o * k, left, right - left, o * g), axis=-1)
        if mode == "curve":
            return np.broadcast_to(self.nom, L.shape[:-2] + (4,)).copy()
        if mode == "wedge":
            # Solve (m-n)*a+(m-1)*b+(n-1)(m-1)*g*a*(a+b)=K.
            h = (m - 1.0) * (n - 1.0) * g
            f = (m - n) + b * h
            u = K - (m - 1.0) * b
            left = 2.0 * u / (f + np.copysign(np.sqrt(f * f + 4 * h * u), f))
            right = left + b
            ka = self.kL - g * (m - 1.0) * right / K
            return np.stack((ka, left, b * o, g * o), axis=-1)
        raise ValueError(mode)

    def seed(self, I, y):
        z = np.broadcast_to(np.array(self.cfg["z"]), I.shape[:-1] + (25,)).copy()
        ids = np.broadcast_to(self.ids, I.shape[:-1] + (6,)).copy()
        L = G[I]
        c, d = self.form(L, y)
        z[..., 6:10] = 100.0 * self.s * c
        z[..., 18:21] = d / self.s
        ids[..., 3:5] = I
        return qc.pack(z, G[ids]), ids

    def incoming(self, pupil, angles):
        # Stop is S6. The entering state at the first plane of the
        # module is invariant under all changes of the downstream optics.
        b = copy.deepcopy(self.base)
        b.R = b.R[:6]
        b.z = b.z[:7].copy()
        assert b.idx == 5
        inc = []
        for f in angles:
            a = []
            for j in range(3):
                x = b.trace(f, j, pupil)[0]
                b.z[-1] += 1.0
                u = b.trace(f, j, pupil)[0] - x
                b.z[-1] -= 1.0
                a.append(np.vstack([x, u]))
            inc.append(a)
        return np.array(inc).transpose(1, 2, 0, 3).reshape(3, 4, -1)

    def prepare(self, angles=(0.0, 10.0, 14.0), radius=(0.0, 0.70, 1.0), nang=4):
        a = np.arange(nang) * np.pi / nang
        pup = np.column_stack(
            [[0.0, 0.0], np.hstack([v * np.stack((np.sin(a), np.cos(a))) for v in radius if v > 0])]
        )
        self.infan = self.incoming(pup, angles)
        self.angles = angles
        self.width = len(pup.T)
        self.ref = self.transport(self.L[None], self.nom[None], False)

    def transport(self, L, y, cement, diagnose=False):
        c, d = self.form(L, y)
        # Directions at tangent planes x,y,vx/vz,vy/vz. Retain
        # sagittal, meridional, and skew rays at each colour.
        x, b, u, v = self.infan.transpose(1, 0, 2)[:, None]
        z = 1.0 / np.sqrt(1.0 + u * u + v * v)
        u = u * z
        v = v * z
        n = L[:, 0, :, None]
        m = L[:, 1, :, None]
        ratios = (1.0 / n, n / m, 1.0, m) if cement else (1.0 / n, n, 1.0 / m, m)
        w = np.ones((len(y), 3, self.infan.shape[-1]))
        radii = []
        for i in range(4):
            if cement and i == 2:
                if diagnose:
                    radii.append(radii[-1])
                continue
            cur = c[:, i, None, None]
            r = ratios[i]
            q = z - cur * (x * u + b * v)
            h = x * x + b * b
            disc = q * q - h * cur * cur
            ct = 1.0 - r * r * (1.0 - disc)
            w = np.minimum(w, np.minimum(np.minimum(disc, ct), q))
            a = np.sqrt(np.maximum(disc, 1.0e-10))
            t = cur * h / (q + a)
            X = x + t * u
            B = b + t * v
            sag = t * z
            if diagnose:
                radii.append(np.sqrt((X * X + B * B).max((1, 2))))
            amp = np.sqrt(np.maximum(ct, 1.0e-10)) - r * a
            u = r * u - amp * cur * X
            v = r * v - amp * cur * B
            z = r * z + amp * (1.0 - cur * sag)
            w = np.minimum(w, z)
            length = 0.0 if i == 3 else d[:, 2 if cement and i == 1 else i, None, None]
            t = (length - sag) / z
            x = X + t * u
            b = B + t * v
        if diagnose:
            return np.stack((x, b, u / z, v / z), axis=2), w.min((1, 2)), np.stack(radii, axis=1)
        return np.stack((x, b, u / z, v / z), axis=2), w.min((1, 2))

    def residual(self, L, y, cement, kind="fan", orth=0.2):
        # A downstream d-line matrix is used only as a metric to combine
        # millimetres and angles. Both channels stay in the objective.
        if kind == "fan":
            state, disc = self.transport(L, y, cement)
            change = state - self.ref[0]
            A, B = self.out[:2]
            u = change[:, :, :2]
            v = change[:, :, 2:]
            primary = A * u + B * v
            secondary = orth * (B / 12.0 * u - A * 12.0 * v)
            cost = np.concatenate([primary, secondary], axis=2).reshape(len(y), -1)
            return cost / np.sqrt(change.shape[-1] * 3.0), disc
        if kind == "spectral":
            c, d = self.form(L, y)
            M = np.stack([module_matrix(c, d, L, w) for w in (0, 2)], axis=1)
            delta = (M - self.F[[0, 2]]) * [5.0, 0.25, 60.0, 3.0]
            return delta.reshape(len(y), -1), np.ones(len(y))
        raise ValueError(kind)

    def limits(self, L, y, cement):
        c, d = self.form(L, y)
        r = self.base.clear
        R0 = max(r[6:8])
        R1 = max(r[8:10])
        if cement:
            R0 = R1 = max(R0, R1)

        def sag(a, b):
            return a * b * b / (1.0 + np.sqrt(np.maximum(1.0e-8, 1.0 - (a * b) ** 2)))

        a, b, q, r = c.T
        D, g, F = d.T
        R = min(R0, R1)
        vec = [
            D - 2.0,
            D + sag(b, R0) - sag(a, R0) - 1.0,
            F - 2.0,
            F + sag(r, R1) - sag(q, R1) - 1.0,
            self.d[9] + sag(self.c[10], R1) - sag(r, R1),
            self.d[5]
            + sag(a, min(R0, self.base.clear[5]))
            - sag(self.c[5], min(R0, self.base.clear[5])),
            80.0 - sum(self.d) + sum(self.d[6:9]) - D - g - F,
        ]
        if not cement:
            vec.extend([g - 1.0e-8, g + sag(q, R) - sag(b, R) - 1.0e-8])
        vec.extend([0.997 - abs(a) * R0, 0.997 - abs(b) * R0, 0.997 - abs(q) * R1, 0.997 - abs(r) * R1])
        return np.stack(vec, axis=1)

    def direct(self, I, y, cement):
        sim = copy.deepcopy(self.report)
        c, d = self.form(G[I], y)
        rows = sim["prescription"]["surfaces"]
        for j, u in enumerate(rows[6:10]):
            u["radius_mm"] = float(1.0 / c[j])
            if j <= 2:
                u["thickness_after_mm"] = float(d[j])
        elements = sim["geometry"]["elements"]
        for j, i in enumerate(I):
            elements[3 + j]["refractive_indices_FdC"] = G[i].tolist()
        if cement:
            assert y[2] == y[3] == 0.0
            rows[7]["thickness_after_mm"] = rows[8]["thickness_after_mm"]
            del rows[8]
            for el in elements[4:]:
                el["front_surface"] -= 1
                el["back_surface"] -= 1
        return sim


def fit(b, L, start, cement, kind="fan", steps=12, orth=0.2, mu=0.045):
    if kind not in ("fan", "spectral"):
        raise ValueError(kind)
    scale = np.array([0.8, 0.003, 0.0007, 0.12])
    if cement:
        scale = scale[:2]

    def residual(y):
        p, v = b.residual(L, y, cement, kind, orth)
        w = np.minimum(b.limits(L, y, cement), 0.0)
        t = np.concatenate([p, mu * w], axis=1)
        t[~np.isfinite(t)] = 1.0e6
        t[v < 1.0e-7] = 1.0e5
        return t

    z = start.copy()
    p = residual(z)
    S = (p * p).sum(1)
    reg = np.full(len(z), 1.0e-7)
    use = np.zeros(len(z), int)
    for t in range(steps):
        jac = []
        eps = 3.0e-5
        for j, r in enumerate(scale):
            u = z.copy()
            u[:, j] += eps * r
            a = residual(u)
            u[:, j] -= 2.0 * eps * r
            jac.append((a - residual(u)) / (2.0 * eps))
        J = np.stack(jac, axis=1)
        M = J @ J.transpose(0, 2, 1) + reg[:, None, None] * np.eye(len(scale))
        q = np.linalg.solve(M, -J @ p[:, :, None])[:, :, 0]
        travel = np.max(abs(q), axis=1)
        trial = z.copy()
        trial[:, : len(scale)] += q * scale / np.maximum(1.0, travel)[:, None]
        a = residual(trial)
        V = (a * a).sum(1)
        ok = V < S
        reg = np.clip(reg * np.where(ok, 0.35, 6.0), 1.0e-12, 0.5)
        z[ok] = trial[ok]
        p[ok] = a[ok]
        S[ok] = V[ok]
        use += ok
    return z, S, use


def lens(k, cement=False, slot=11, key="f4n1", grid=None):
    from q4_cpu import CPU

    d = qc.read("models/" + key + ".json")
    d.update(slot=int(slot))
    f = CPU(d, k, grid)
    if cement:
        import p4_bond as pb

        f.cfg = np.r_[f.cfg, 8.0]
        f.lib = pb.lib()
    return f


def check(tag="r5ast_module"):
    from f4_kkt import grid

    b = Module()
    b.prepare()
    i = b.ids[3:5]
    L = b.L
    n, m = L[:, 1]
    a = b.initial(L, False, "wedge")
    z = b.initial(L, True)
    assert np.max(abs(a - b.nom)) < 1.0e-12
    assert np.max(abs(b.seed(i, a)[0] - b.x)) < 1.0e-10
    assert abs(1.0 / z[1] + 11.51011948) < 1.0e-6
    _, d = b.form(L, z)
    assert abs(d[0] - b.kL * n) < 1.0e-12 and abs(d[2] - b.kR * m) < 1.0e-12
    print("reference", b.nom, "ABCD", b.T, "cement", 1.0 / z[1], d, flush=True)
    pars = []
    for cement, mode in [(False, "split"), (True, "cement")]:
        z = b.initial(L, cement)
        y, t, p = fit(b, L[None], z[None], cement)
        for q in (z, y[0]):
            c, d = b.form(L, q)
            assert np.max(abs(b.T - module_matrix(c, d, L))) < 1.0e-11
            r, disc = b.residual(L[None], q[None], cement)
            ref = assess(b.direct(i, q, cement))
            x, ids = b.seed(i, q)
            g = grid(16, 64, True)
            theta = np.vstack([np.zeros((1, 3)), g, [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
            f = lens(16, cement, grid=theta)
            R, U = f(np.ascontiguousarray(x), 1, 6)
            exact = np.linalg.norm(R[0])
            source = 25.0 * np.sqrt(ref["score"])
            assert abs(source - exact) < 2.0e-8, (source, exact)
            pars.append(
                dict(
                    case=mode,
                    controls=q.tolist(),
                    curvatures=c.tolist(),
                    thickness=d.tolist(),
                    direct=ref,
                    adjoint_rms=float(exact),
                    min_slack=float(min(U[0])),
                    fan_mm=float(np.linalg.norm(r)),
                    disc=float(disc[0]),
                )
            )
            print(
                "check",
                mode,
                float(np.linalg.norm(r)),
                ref["score"],
                exact,
                min(U[0]),
                ref["blue_red_um"][-1],
                flush=True,
            )
    rng = np.random.default_rng(3456)
    check = []
    for cement in [False, True]:
        select = G[rng.choice(catalogue, (12000, 2))]
        y = b.nom + rng.standard_normal((12000, 4)) * [1.0, 0.006, 0.002, 0.35]
        if cement:
            y[:, 2:] = 0.0
        c, d = b.form(select, y)
        delta = np.max(abs(b.T - module_matrix(c, d, select)), axis=1)
        mask = np.max(abs(c), 1) < 0.2
        valid = mask & (np.max(abs(d), 1) < 40.0)
        err = np.max(delta[valid])
        assert err < 5.0e-12
        check.append(dict(cement=cement, count=int(valid.sum()), delta=float(err)))
    save(
        tag,
        dict(
            src=b.key,
            hash=b.hash,
            matrix=b.T.tolist(),
            reference=b.nom.tolist(),
            verify=pars,
            random=check,
        ),
    )


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
