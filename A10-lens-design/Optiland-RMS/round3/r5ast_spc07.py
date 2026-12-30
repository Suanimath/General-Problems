"""SPC example 1 and generalized null menisci with the 2007 singlet geometry.
Units mm, wavelength order F/d/C. All intermediate zero-thickness systems are virtual.
The calculation is independent of CODE V. See R5AST_SPC.md for the exact protocol.
"""

import json, time, sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize, brentq, bisect


def sell(b, c):
    t = np.array([0.48610, 0.58760, 0.65630])[:, None] ** 2
    return np.sqrt(1 + (np.array(b) * t / (t - np.array(c))).sum(1))


air = np.ones(3)
bk = sell([1.03961212, 0.231792344, 1.01046945], [0.00600069867, 0.0200179144, 103.560653])
f2 = sell([1.34533359, 0.209073176, 0.937357162], [0.00997743871, 0.0470450767, 111.886764])


@lru_cache
def quad(k):
    t, w = np.polynomial.legendre.leggauss(k)
    a = np.arange(4 * k) * np.pi / (2 * k)
    r = 10 * np.sqrt((1 + t[:, None]) / 2)
    x = np.r_[(r * np.cos(a)).ravel(), 0.0]
    y = np.r_[(r * np.sin(a)).ravel(), 0.0]
    w = np.r_[w.repeat(len(a)) / (2 * len(a)), 0.0]
    return x, y, w, np.deg2rad([0.0, 3.0, 5.0])[None, :, None]


class Invalid(Exception):
    pass


class Trace:
    """First-surface spherical stop, d-line paraxial image. q=100*c."""

    def __init__(self, k, ds, material=None, chief="each"):
        self.ds = ds
        self.ns = [air, bk, air] if material is None else [air, bk, air, material, air]
        self.k = k
        self.chief = chief
        self.rays = self.completed = self.calls = self.grad = self.invalid = 0

    def counts(self):
        return dict(
            rays=self.rays,
            completed=self.completed,
            traces=self.calls,
            grad=self.grad,
            invalid=self.invalid,
        )

    def solve(self, q):
        # Backward composition in (y,n theta) after first refraction.
        A, B, C, D = 1.0, 0.0, 0.0, 1.0
        for j in reversed(range(1, len(self.ns) - 1)):
            p = (self.ns[j + 1][1] - self.ns[j][1]) * q[j - 1] / 100
            A, C = A - B * p, C - D * p
            h = self.ds[j - 1] / self.ns[j][1]
            B, D = B + A * h, D + C * h
        c1 = (C + 0.01) / (D * (bk[1] - 1))
        return np.r_[c1, q / 100], (A - B * (bk[1] - 1) * c1) * 100

    def objective(self, q):
        c, bfd = self.solve(q)
        x, y, w, theta = quad(self.k)
        u, v, l = 0.0, np.sin(theta), np.cos(theta)

        def root(D):
            if np.any(D.real <= 0):
                raise Invalid
            return np.sqrt(D)

        self.calls += 1
        self.rays += 9 * len(x)
        R = x * x + y * y
        y = y - (v / l) * (c[0] * R / (1 + root(1 - c[0] * c[0] * R)))
        for j, (s, h) in enumerate(zip(c, (*self.ds, bfd))):
            h2 = x * x + y * y
            b = l - s * (u * x + v * y)
            ds = b * b - s * s * h2
            co = root(ds)
            t = s * h2 / (b + co)
            X, Y, z = x + u * t, y + v * t, l * t
            eta = (self.ns[j] / self.ns[j + 1])[:, None, None]
            f = root(1 - eta**2 * (1 - ds)) - eta * co
            u, v, l = eta * u - f * s * X, eta * v - f * s * Y, eta * l + f * (1 - s * z)
            if np.any(l.real <= 0):
                raise Invalid
            a = (h - z) / l
            x, y = X + u * a, Y + v * a
        dx, dy = (a - (a[..., [-1]] if self.chief == "each" else a[[1], :, -1, None]) for a in (x, y))
        self.completed += x.size
        return np.sum(w * (dx * dx + dy * dy)) * 1.0e6 / 9

    def fg(self, q, fail=False):
        self.grad += 1
        try:
            f = self.objective(q)
            g = np.array([self.objective(q + i).imag for i in np.eye(len(q)) * 1e-20j]) * 1e20
            return f, g
        except Invalid:
            self.invalid += 1
            if fail:
                raise
            return 1.0e30, np.zeros_like(q)

    def deriv(self, q, h=2.0e-5):
        f, g = self.fg(q, True)
        eye = np.eye(len(q))
        H = np.column_stack(
            [(self.fg(q + d * h, True)[1] - self.fg(q - d * h, True)[1]) / (2 * h) for d in eye]
        )
        symnorm = np.max(abs(H - H.T))
        eig = np.linalg.eigvalsh((H + H.T) / 2)
        return dict(
            ms=f,
            g=g.tolist(),
            gradmax=abs(g).max(),
            eig=eig.tolist(),
            anti=symnorm,
            last2cross=float(H[-1, -1] - H[-2, -2]) * 0.5 if len(g) > 1 else 0.0,
        )

    def state(self, q):
        c, bfd = self.solve(q)
        f, g = self.fg(q, True)
        return dict(d=self.ds, c=c.tolist(), bfd_mm=bfd, rms_um=np.sqrt(f), gradmax=abs(g).max())

    def fit(self, q):
        prev = self.counts()
        result = minimize(self.fg, q, jac=True, method="BFGS", options={"gtol": 1.0e-7, "maxiter": 180})
        rec = self.state(result.x)
        rec.update(
            status=result.status,
            reason=str(result.message),
            nit=result.nit,
            counts={k: v - prev[k] for k, v in self.counts().items()},
        )
        return result.x, rec


def run(k=5, chief="each", scan=True):
    tic = time.perf_counter()
    tproc = time.process_time()
    tr = []

    def inst(ds, m=None):
        t = Trace(k, ds, m, chief)
        tr.append(t)
        return t

    pre = inst([4])
    qstart = np.array([-100 / 391.44174])
    q0, start = pre.fit(qstart)
    v = q0.item()
    qcontact = np.array([v, v, v])
    ctt = inst([4, 0, 0], bk)
    ref = {
        "k": k,
        "chief": chief,
        "n_bk": bk.tolist(),
        "n_f2": f2.tolist(),
        "source_r1": 59.33336,
        "solved": pre.state(qstart),
        "start": start,
        "base_hess": pre.deriv(q0),
        "contact": ctt.deriv(qcontact),
        "contact_h2": ctt.deriv(qcontact, h=1.0e-5),
    }

    dense = Trace(max(k, 16), [4], None, chief)
    tr.append(dense)
    ref["start_dense"] = dense.state(q0)

    def grow(key, q, ds, mats):
        out = []
        for d, mat in zip(ds, mats):
            t = inst(d, mat)
            before = t.state(q)
            q, rec = t.fit(q)
            rec.update(before=before)
            out.append(rec)
        last = Trace(max(k, 16), ds[-1], mats[-1], chief)
        tr.append(last)
        ref[key] = dict(path=out, dense=last.state(q), hess=t.deriv(q))
        return q

    ds = [[4, 0, t] for t in range(5)] + [[4, g, 4] for g in (1, 2)]
    for sign, name in [(-1, "minus"), (1, "plus")]:
        q = qcontact + np.array([0, 1.0, 1.0]) * sign * 0.003
        q = grow(name, q, ds, [bk] * len(ds))
        if sign < 0:
            grow("F2", q, [[4, 2, 4]], [f2])
    grow(
        "split",
        np.array([0.0, 0.0, v]),
        [[2, 0, 2], [3, 0, 3], [4, 0, 4], [4, 1, 4], [4, 2, 4]],
        [bk] * 5,
    )
    if scan:
        ref["general"] = {}
        for tag, d, material, kind in [
            ("ct", [4, 0, 0], bk, "glass"),
            ("far", [4, 4, 0], bk, "glass"),
            ("flint", [4, 4, 0], f2, "glass"),
            ("air", [2, 0, 2], bk, "air"),
        ]:
            t = inst(d, material)

            def null(b, p=0.0):
                return np.array(
                    [v, b + 0.5 * p, b - 0.5 * p] if kind == "glass" else [b + 0.5 * p, b - 0.5 * p, v]
                )

            def phi(b):
                h = 1.0e-5
                # Equation 11 perturbs only the first inserted surface, restoring EFL via solve.
                step = np.eye(3)[1 if kind == "glass" else 0] * h
                return (t.objective(null(b) + step) - t.objective(null(b) - step)) / (2 * h)

            prev = None
            points = []
            scan = []
            dev = 0.0
            for b in np.linspace(-8, 8, 161):
                try:
                    value = phi(b)
                    dev = max(dev, abs(t.objective(null(b)) - ref["base_hess"]["ms"]))
                except Invalid:
                    prev = None
                    continue
                scan.append([b, value])
                if prev and prev[1] * value <= 0:
                    try:
                        root = bisect(phi, prev[0], b, xtol=1.0e-11)

                        def exact(r):
                            g = t.fg(null(r), True)[1]
                            i = 1 if kind == "glass" else 0
                            return (g[i] - g[i + 1]) / 2

                        b0 = brentq(exact, prev[0], b, xtol=1.0e-13)
                        D = t.deriv(null(b0))
                        D.update(b=b0, b_fd=root, dphi=(exact(b0 + 1.0e-5) - exact(b0 - 1.0e-5)) / 2e-5)
                        points.append(D)
                    except (Invalid, ValueError):
                        pass
                prev = b, value
            ref["general"][tag] = dict(scan=scan, roots=points, ms_error=dev, d=d)
    ref["totals"] = {key: sum(t.counts()[key] for t in tr) for key in tr[0].counts()}
    ref["elapsed"] = time.perf_counter() - tic
    ref["proc_s"] = time.process_time() - tproc
    assert ref["totals"]["completed"] <= ref["totals"]["rays"]
    assert abs(ref["solved"]["bfd_mm"] - 97.703035) < 1.0e-6
    assert abs(ref["minus"]["dense"]["rms_um"] - ref["plus"]["dense"]["rms_um"]) > 20
    assert abs(ref["split"]["dense"]["rms_um"] - ref["plus"]["dense"]["rms_um"]) < 1e-5
    for hess in [ref["contact"], ref["contact_h2"]] + [
        r for a in ref.get("general", {}).values() for r in a["roots"]
    ]:
        assert hess["eig"][0] < 0 < hess["eig"][1] and hess["gradmax"] < 1.0e-3
    f = Path(f"runs/r5ast_spc07_{k}_{chief}.json")
    f.write_text(json.dumps(ref, indent=1, allow_nan=False) + "\n")
    print(k, chief, ref["totals"], round(ref["elapsed"], 3), start["rms_um"], ref["contact"]["eig"])
    for key in ("minus", "plus", "split", "F2"):
        x = ref[key]
        print(key, x["dense"]["rms_um"], x["dense"]["c"], x["hess"]["gradmax"])
    for tag, s in ref.get("general", {}).items():
        print(tag, [(round(x["b"], 6), np.round(x["eig"], 4).tolist()) for x in s["roots"]])
    return ref


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], len(sys.argv) == 3)
