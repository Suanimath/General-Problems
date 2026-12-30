"""Exact air-gap continuation of the cement conjugacy.

Preserve a prescribed d-line ABCD and both elemental curvature
differences, hence the whole spectral Petzval sum. Conjugate pairs
also preserve gap and wedge. The logarithmic reduced-thickness ratio
is regular through the curved double root of the inverse wedge map.
"""

from dataclasses import dataclass
import numpy as np, sys
from r5ast_module import G, catalogue, module_matrix, system_matrix, Module, qc, save, assess
from r5ast_trials import prescription
from r5ast_support import mechanics
import p4_bond


@dataclass
class Shape:
    M: np.ndarray
    X: np.ndarray
    n: float
    m: float
    sign: float
    u: float
    gap: float
    anchor: tuple | None = None

    def hyperbola(self, g):
        A, b, C, D = self.M
        n, m = self.n, self.m
        eta = (n - 1.0) / (m - 1.0)
        a = A + b * (n - 1.0) * self.X[0]
        d = D + b * (m - 1.0) * self.X[1]
        t = 2.0 - a - d - g * (1.0 - a * d) / b
        return a, d, t, eta, b

    def form(self, g, u, sign=None):
        a, d, t, eta, b = self.hyperbola(g)
        if sign is None:
            sign = self.sign
        if np.any(t <= 0.0) or np.any(g == b):
            raise ValueError("singular fold chart")
        P = sign * np.sqrt(eta * t) * np.exp(u)
        Q = sign * np.sqrt(t / eta) * np.exp(-u)
        p = (P + a - 1.0) / (b - g)
        q = (Q + d - 1.0) / (b - g)
        K = p + q - g * p * q
        if np.any(abs(K) < 1.0e-12):
            raise ValueError("zero interior power")
        k = Q / K
        h = P / K
        s = p / (1.0 - self.n)
        v = q / (self.m - 1.0)
        c = np.stack([s + self.X[0], s, v, v - self.X[1]], -1)
        dist = np.stack([self.n * k, g + np.zeros_like(k), self.m * h], -1)
        return c, dist

    def wedge(self, g, u):
        a, d, t, eta, b = self.hyperbola(g)
        z = 2.0 * self.sign * np.sqrt(eta * t) * np.cosh(u)
        return (z - (1.0 - a) - eta * (1.0 - d)) / ((b - g) * (self.n - 1.0))

    def inverse(self, g, wedge, center=None):
        a, d, t, eta, b = self.hyperbola(g)
        z = (1.0 - a) + eta * (1.0 - d) + (b - g) * (self.n - 1.0) * wedge
        if center is None:
            center = self.anchor is not None and np.any(abs(t) < 1.0e-5)
        if center:
            k, h, K, w0 = self.anchor
            t = K * K * k * h + (self.gap - g) * (1.0 - a * d) / b
            z = K * (h + eta * k) + (self.n - 1.0) * ((b - g) * (wedge - w0) + (self.gap - g) * w0)
        if np.any(t <= 0.0):
            raise ValueError("nonpositive product")
        co = z / (2.0 * self.sign * np.sqrt(eta * t))
        if np.any(co < 1.0 - 1.0e-13):
            raise ValueError("nonreal thickness split")
        return np.arccosh(np.maximum(co, 1.0))

    @classmethod
    def read(cls, c, d, L):
        M = module_matrix(c, d, L)
        X = np.array([c[0] - c[1], c[2] - c[3]])
        n, m = L[:, 1]
        eta = (n - 1.0) / (m - 1.0)
        p = (1.0 - n) * c[1]
        q = (m - 1.0) * c[2]
        K = p + q - d[1] * p * q
        k = d[0] / n
        h = d[2] / m
        if K == 0.0 or k <= 0.0 or h <= 0.0:
            raise ValueError("outside regular chart")
        return cls(
            M, X, n, m, float(np.sign(K)), 0.5 * np.log(h / (k * eta)), d[1], (k, h, K, c[2] - c[1])
        )


class Split:
    def __init__(self, x, cement, efl=49.500000001):
        x = p4_bond.union(x, 8) if cement else x.copy()
        self.z, self.L = qc.unpack(x)
        self.x = x
        c = self.z[:12] * 0.01
        d = np.r_[self.z[12:23], 0.0]
        n = np.ones(13)
        n[1::2] = self.L[:, 1]
        self.scale = -efl * system_matrix(c, d, n)[2]
        self.r = Shape.read(c[6:10] / self.scale, d[6:9] * self.scale, self.L[3:5])

    def make(self, g, u, glue=False, sign=None):
        c, d = self.r.form(g, u, sign)
        if glue:
            if np.any(abs(c[..., 1] - c[..., 2]) > 1.0e-11) or np.any(g != 0.0):
                raise ValueError("not a contact")
        z = np.broadcast_to(self.z, c.shape[:-1] + (len(self.z),)).copy()
        z[..., 6:10] = c * (100.0 * self.scale)
        z[..., 18:21] = d / self.scale
        h = np.broadcast_to(self.L, z.shape[:-1] + self.L.shape)
        y = qc.pack(z, h)
        y[..., 25:] = self.x[25:]
        return y


def spectral(c, L):
    return (c[0] - c[1]) * (1.0 - 1.0 / L[0]) + (c[2] - c[3]) * (1.0 - 1.0 / L[1])


def verify(tag="r5ast_fold"):
    rng = np.random.default_rng(47812)
    b = Module()
    anchor = Split(b.x, False)
    r = anchor.r
    records = []
    for g in (r.gap, 0.0, 0.025, 0.1, 0.5):
        for name, u in (
            [("same", r.u), ("fold", 0.0), ("partner", -r.u)]
            if g
            else [("bond+", r.inverse(0.0, 0.0)), ("bond-", -r.inverse(0.0, 0.0))]
        ):
            c, d = r.form(g, u)
            x = anchor.make(g, u, not g)
            rec = dict(
                gap=float(g),
                u=float(u),
                wedge=float(r.wedge(g, u)),
                name=name,
                c=c.tolist(),
                d=d.tolist(),
            )
            if min(d[0], d[2]) > 0.0:
                try:
                    rep = prescription(b, x, not g, 11)
                    direct = assess(rep)
                    mech = mechanics(rep, fields=(0.0, 7.0, 10.0, 12.0, 14.0), nr=8, nt=32)
                    rec.update(
                        score=direct["score"],
                        FC=direct["blue_red_um"][-1],
                        min_sep=mech["min_sep"],
                        distort=mech["max_dist"],
                        track=mech["track"],
                    )
                except (ValueError, AssertionError) as exc:
                    rec["invalid"] = str(exc)
            records.append(rec)
            print(
                "fold",
                name,
                g,
                u,
                rec["wedge"],
                rec.get("score"),
                rec.get("FC"),
                rec.get("min_sep"),
                flush=True,
            )
    assert np.max(abs(anchor.make(r.gap, r.u) - b.x)) < 1.0e-10
    err = []
    worst = []
    count = 0
    both = 0
    for i in range(2400):
        L = G[rng.choice(catalogue, 2)]
        c = rng.uniform(-0.12, 0.12, 4)
        d = np.array([rng.uniform(2.0, 14.0), rng.uniform(0.0, 6.0), rng.uniform(2.0, 14.0)])
        q = Shape.read(c, d, L)
        if min(abs(q.M[1]), abs(q.M[1] - q.gap)) < 0.3:
            continue
        c1, d1 = q.form(q.gap, q.u)
        c2, d2 = q.form(q.gap, -q.u)
        o = q.inverse(q.gap, c[2] - c[1], center=False)
        # Evaluating T_g by subtraction loses digits when the two interior powers nearly cancel.
        # Keep the raw binary64 error, and test the recentered formula at the reference gap and wedge.
        original_error = float(abs(o - abs(q.u)))
        A0, D0, T0, eta, B0 = q.hyperbola(q.gap)
        p = (1.0 - q.n) * c[1]
        v = (q.m - 1.0) * c[2]
        K = p + v - q.gap * p * v
        k = d[0] / q.n
        h = d[2] / q.m
        anchor_T = K * K * k * h
        anchor_Z = K * (h + eta * k)
        co = anchor_Z / (2.0 * np.sign(K) * np.sqrt(eta * anchor_T))
        centered = q.inverse(q.gap, c[2] - c[1], center=True)
        assert abs(centered - np.arccosh(max(1.0, co))) < 1.0e-12
        hi = Shape.read(c.astype(np.longdouble), d.astype(np.longdouble), L.astype(np.longdouble))
        wide = hi.inverse(hi.gap, np.longdouble(c[2]) - np.longdouble(c[1]), center=False)
        worst.append(
            [
                original_error,
                float(abs(wide - abs(hi.u))),
                float(abs(centered - abs(q.u))),
                i,
                abs(K),
                abs(q.u),
                anchor_T,
                T0,
            ]
        )
        o = centered
        if min(d2[0], d2[2]) > 0.0:
            both += 1
        m = module_matrix(c2, d2, L)
        if np.max(abs(d2)) > 100.0:
            continue
        err.append(
            [
                abs(c1 - c).max(),
                abs(d1 - d).max(),
                abs(np.diff(c2 - c)).max(),
                abs(o - abs(q.u)),
                abs(m - q.M).max(),
                abs(spectral(c2, L) - spectral(c, L)).max(),
            ]
        )
        count += 1
    peak = np.max(err, axis=0)
    raw = np.array(worst)
    print("recovery", raw[raw[:, 0].argmax()], np.max(raw[:, :3], axis=0), flush=True)
    assert np.max(raw[:, 1]) < 2.0e-7 and np.max(raw[:, 2]) < 2.0e-7
    print("checked", count, both, peak, flush=True)
    assert max(peak) < 2.0e-7
    save(
        tag,
        dict(
            initial=r.u,
            records=records,
            seed=47812,
            inverse_methods=["subtraction_binary64", "extended_precision", "reference_centered"],
            inverse_errors_max=np.max(raw[:, :3], axis=0).tolist(),
            worst=raw[np.argsort(-raw[:, 0])[:8]].tolist(),
            count=count,
            both=both,
            errors=peak.tolist(),
            tests=["c", "d", "rigid_shift", "inverse", "matrix", "petzval"],
        ),
    )


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
