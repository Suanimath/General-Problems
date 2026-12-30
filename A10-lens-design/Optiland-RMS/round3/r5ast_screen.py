"""Aimed finite ray transfer across an ABCD-preserving module.

The geometric tangent computes a proposal merit. Real objective values
come only from a retrace of the resulting physical prescription.
"""

from r5ast_module import Module, fields, lens, G, catalogue, qc, assess, save
import numpy as np, sys
from scipy.linalg import solve_triangular


def sag(c, r):
    return c * r * r / (1.0 + np.sqrt(np.maximum(0.0001, 1.0 - (c * r) ** 2)))


def zsplit(P, V, w):
    # P shape rows x 5 x 3 x N x 2. The entrance half-disk uses
    # mirror symmetry. The horizontal mean is exactly zero.
    mu = (P * w[None, None, None, :, None]).sum(3, keepdims=True)
    D = P.copy()
    D[..., 1] -= mu[..., 1]
    U = V.copy()
    U[..., 1] -= (V[..., 1] @ w)[..., None]
    a = (U * U).transpose(0, 1, 2, 4, 3) @ w
    b = (U * D).transpose(0, 1, 2, 4, 3) @ w
    c = -(1.0e3 * b) / a
    sep = c[..., 0] - c[..., 1]
    y = np.sqrt(1.0 / np.sum(1.0 / a[:, :, (0, 2)], axis=(-1, -2)) / 15.0)
    return y * (sep[:, :, 0] - sep[:, :, 2]), sep


class Screen(Module):
    def __init__(self, key="f4n1", level=5):
        super().__init__(key)
        self.level = level
        fn = lens(level, key=key)
        p = fn.nodes
        self.w = p[:, 2]
        self.width = len(p)
        self.infan = self.incoming(p.T[:2], fields)
        self.angles = fields
        self.ref = self.transport(self.L[None], self.nom[None], False)
        self.weights = 1.0e3 * np.sqrt(self.w / 15.0)
        self.rows = np.stack([self.d[10:], self.c[10:]], axis=1)
        self.n6 = self.L0[5, :, None]
        self.L01 = self.L[None]

    def rear(self, state):
        x, b, u, v = state.transpose(2, 0, 1, 3)
        x = x + self.d[9] * u
        b = b + self.d[9] * v
        z = 1.0 / np.sqrt(1.0 + u * u + v * v)
        u = u * z
        v = v * z
        R = []
        disc = np.ones(len(state))
        for (length, c), r in zip(self.rows, (1.0 / self.n6, self.n6)):
            t = z - c * (x * u + b * v)
            h = x * x + b * b
            a = t * t - c * c * h
            w = 1.0 - r * r * (1.0 - a)
            disc = np.minimum(disc, np.minimum(a, w).min((1, 2)))
            ct = np.sqrt(np.maximum(a, 1.0e-10))
            d = c * h / (t + ct)
            X = x + d * u
            B = b + d * v
            R.append(np.sqrt((X * X + B * B).max((1, 2))))
            q = d * z
            w = np.sqrt(np.maximum(w, 1.0e-10)) - r * ct
            u = r * u - w * c * X
            v = r * v - w * c * B
            z = r * z + w * (1.0 - c * q)
            disc = np.minimum(disc, z.min((1, 2)))
            l = (length - q) / z
            x = X + l * u
            b = B + l * v
        P = np.stack([x, b], axis=-1).reshape(len(x), 3, 5, self.width, 2).transpose(0, 2, 1, 3, 4)
        V = (
            np.stack([u / z, v / z], axis=-1)
            .reshape(len(x), 3, 5, self.width, 2)
            .transpose(0, 2, 1, 3, 4)
        )
        return P, V, np.stack(R, axis=1), disc

    def geometry(self, L, y, cement, rm):
        c, d = self.form(L, y)
        a, b, q, r = c.T
        D, g, F = d.T
        extra = self.cfg["rim_extra"]
        reserve = self.cfg["reserve"]
        eps = self.cfg["gap"]
        rm = rm * self.cfg["rim_scale"] + extra
        u = rm[:, :2].max(1)
        v = rm[:, 2:4].max(1)
        z = rm[:, 4:].max(1)
        if cement:
            u = v = np.maximum(u, v)
        R = np.minimum(v, z)
        t = np.minimum(u, v)
        g9 = self.d[9] + sag(self.c[10], R) - sag(r, R) - eps
        track = 80.0 - sum(self.d) + sum(self.d[6:9]) - D - g - F - 2.0 * reserve
        s = np.column_stack(
            [
                D - 2.0 - reserve,
                D + sag(b, u) - sag(a, u) - 1.0 - reserve,
                0.992 - abs(a) * u,
                g - eps,
                g + sag(q, t) - sag(b, t) - eps,
                0.992 - abs(b) * u,
                F - 2.0 - reserve,
                F + sag(r, v) - sag(q, v) - 1.0 - reserve,
                0.992 - abs(q) * v,
                self.d[9] * np.ones_like(D) - eps,
                g9,
                0.992 - abs(r) * v,
                self.d[10] * np.ones_like(D) - 2.0 - reserve,
                self.d[10] + sag(self.c[11], z) - sag(self.c[10], z) - 1.0 - reserve,
                0.992 - abs(self.c[10]) * z,
                self.d[11] * np.ones_like(D) - 10.0 - reserve,
                np.ones_like(D),
                0.992 - abs(self.c[11]) * z,
                track,
            ]
        )
        if cement:
            s[:, 3:5] = 1.0
        return s

    def real(self, L, y, cement):
        st, v, r0 = self.transport(L, y, cement, True)
        pt, vel, r1, u = self.rear(st)
        g = self.geometry(L, y, cement, np.hstack([r0, r1]))
        A, S = zsplit(pt, vel, self.w)
        d = np.zeros((len(pt), 5))
        d[:, 1:] = pt[:, 1:, 1, 0, 1] / (self.base.efl * np.tan(np.deg2rad(fields[1:]))) - 1.0
        x = pt.copy()
        x[..., 1] -= (x[..., 1] @ self.w).mean(2)[:, :, None, None]
        x *= self.weights[:, None]
        k = 1.0e3 * np.maximum(abs(d) - 0.0197, 0.0)
        full = np.concatenate([x.reshape(len(x), 5, -1), k[..., None]], axis=2).reshape(len(x), -1)
        return full, g, A, S, np.minimum(v, u)


class Project:
    def __init__(self, b, cement, lam=1.0e-4, eta=7.0):
        self.b, self.cement = b, cement
        y = b.initial(b.L, cement, "wedge")
        x, I = b.seed(b.ids[3:5], y)
        fn = lens(b.level, cement)
        (R, C) = fn(x, 26, 6)
        self.idx = np.r_[18:36, 38]
        self.active = np.array([1, 6, 13, 28, 33])
        self.active = np.unique(np.r_[self.active, np.flatnonzero(C[0] < 1.0e-6)])
        self.fix = C[0].copy()
        cols = np.setdiff1d(qc.geoid, [8, 19] if cement else [])
        J = R[1 + cols].T
        W = C[1 + cols][:, self.active].T
        orig = np.vstack([J, eta * W, np.diag(np.sqrt(lam) * qc.metric[cols])])
        self.cols = cols
        self.Q, self.R = np.linalg.qr(orig, mode="reduced")
        self.eta = eta
        self.nJ = len(J)
        self.nG = len(W)
        self.J, self.W = J, W

    def solve(self, v, s):
        g = np.broadcast_to(self.fix, (len(s), len(self.fix))).copy()
        g[:, self.idx] = s
        a = np.hstack((v, self.eta * g[:, self.active], np.zeros((len(v), len(self.cols)))))
        q = a @ self.Q
        step = solve_triangular(self.R, -q.T, check_finite=False).T
        pred = a - q @ self.Q.T
        val = np.sum(pred**2, 1)
        r = np.zeros((len(v), 43))
        r[:, self.cols] = step
        return val, r


def test(tag="r5ast_screen"):
    B = Screen(level=7)
    n = 48
    rng = np.random.default_rng(721405)
    I = np.tile(B.ids[3:5], (n, 1))
    L = G[I]
    for j in range(2):
        sub = catalogue[np.abs(G[catalogue, 1] - B.L[j, 1]) < 0.025]
        I[1:, j] = rng.choice(sub, n - 1)
    L = G[I]
    target = []
    for cement in [False, True]:
        lin = Project(B, cement)
        y = B.initial(L, cement, "wedge")
        y[1:, :2] += rng.standard_normal((n - 1, 2)) * [0.05, 0.0005]
        if not cement:
            y[1:, 2:] += rng.standard_normal((n - 1, 2)) * [0.00009, 0.005]
        X, ids = B.seed(I, y)
        f = lens(7, cement)
        v, g, A, S, disc = B.real(L, y, cement)
        sol, r = lin.solve(v, g)
        errs = []
        sep = []
        for j, x in enumerate(X):
            z = f(x, 1, 6)
            if z is None:
                continue
            d = np.max(abs(z[0][0] - v[j]))
            e = np.max(abs(z[1][0][lin.idx] - g[j]))
            errs.append([d, e])
            if j == 0:
                diag = assess(B.direct(I[j], y[j], cement))
                f0 = diag["blue_red_um"][-1]
                f1 = S[j, -1, 0] - S[j, -1, 2]
                sep = [float(f0), float(f1)]
        print("accuracy", cement, len(errs), np.max(errs, axis=0), sep, sol[0], flush=True)
        assert max(np.max(errs, axis=0)) < 5.0e-6
        target.append(
            dict(
                cement=cement,
                traces=len(errs),
                error=np.max(errs, axis=0).tolist(),
                split=sep,
                proj=float(sol[0]),
            )
        )
    save(tag, dict(seed=721405, tests=target))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
