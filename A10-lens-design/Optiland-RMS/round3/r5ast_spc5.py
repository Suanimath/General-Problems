"""Six to five regular contact minima; glass or air identities on a fixed split.
The inherited problem has 19 old freedoms, two extra curvatures on insertion.
Actual six-element endpoints always use full unrelaxed geometry.
"""

import sys, json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from q4_tune import dual
from r5ast_spc_cpu import qc, host, Clock, Cut


def write(tag, d):
    f = Path("runs/" + tag + ".json")
    g = f.with_suffix(".part")
    g.write_text(
        json.dumps(d, ensure_ascii=False, indent=1, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )
    g.replace(f)


def read(tag):
    return json.loads(Path("runs/" + tag + ".json").read_text())


@dataclass
class Five:
    z: np.ndarray  # 10 normalized powers, 9 normalized axial distances, focus
    ids: np.ndarray
    face: int  # zero-based physical five-lens stop surface

    @property
    def gauge(self):
        return int(abs(self.z[: 2 * len(self.ids)]).argmax())

    def dump(self):
        return dict(z=self.z.tolist(), ids=self.ids.tolist(), face=self.face)

    @classmethod
    def load(cls, d):
        return cls(np.array(d["z"]), np.array(d["ids"]), int(d["face"]))


@dataclass
class Chart:
    x: np.ndarray
    M: np.ndarray
    b: np.ndarray
    p: np.ndarray
    slot: int
    I: np.ndarray
    k: int
    where: float

    def tangent(self):
        return np.vstack((self.M, self.b, self.p))

    def withcurv(self, z, dp=0):
        x = self.x.copy()
        x[: len(self.b)] += self.b * z + self.p * dp
        return x

    def val(self, x, level=7, it=4, grad=True, clock=None):
        return host(self.slot, level, len(self.x))(x, 26 if grad else 1, it, pair=self.k, clock=clock)

    def remove(self, x):
        return remove(x, self.I, self.slot, self.k)

    def bmm(self, x, z):
        # Convert a normalized delta on this pair to actual mm^-1 at a null.
        f = host(self.slot, 7, len(self.x))
        return z * 0.0065 / (qc.G[self.I[self.k // 2], 1] - 1) / f.S[-3]


def remove(x, I, slot, k):
    m = 2 * len(I)
    assert abs(x[k] - x[k + 1]) < 1e-8 and abs(x[k + m]) < 1e-8 and slot - 6 not in (k, k + 1)
    s = slot - 6
    real = np.delete(np.arange(m), [k, k + 1])
    J = np.asarray(I)[real[::2] // 2]
    assert np.all(J == np.asarray(I)[real[1::2] // 2])
    power = x[real]
    d = np.array([x[m + a : m + b].sum() for a, b in zip(real, real[1:])])
    return Five(np.r_[power, d, x[2 * m]], J, int(s - 2 * (s > k)))


def insert(q, k, where, imat=None):
    """Affine embedding of an n-lens root (including its scale gauge) into n+1 lenses."""
    k = int(k)
    n = 2 * len(q.ids)
    m = n + 2
    h = 2 * m + 1
    assert n in (10, 12) and 0 <= k <= n
    real = np.delete(np.arange(m), [k, k + 1])
    I = np.insert(q.ids, k // 2, (q.ids[k // 2] if k % 2 else imat))
    basis = np.zeros((2 * n, h))
    basis[:, real] = np.eye(2 * n)[:, :n]
    x = np.zeros(h + 3 * len(I))
    x[h - 2] = 5.0
    if k == 0:
        x[m + 1] = where
    if k == n:
        x[m + n - 1] = where
    for j, (a, b) in enumerate(zip(real, real[1:])):
        if b == a + 1:
            basis[n + j, m + a] = 1.0
        else:
            assert 0 <= where <= 1
            basis[n + j, m + a] = where
            basis[n + j, m + b - 1] = 1.0 - where
    basis[-1, h - 1] = 1.0
    x[:h] += q.z @ basis
    x[h:] = qc.h[I].ravel()
    M = np.delete(basis, q.gauge, axis=0)
    M[n - 1 : -1] *= 4.0
    shift = np.zeros(h)
    shift[k : k + 2] = 1.0
    dp = np.zeros(h)
    dp[k : k + 2] = [0.5, -0.5]
    slot = 6 + q.face + 2 * int(q.face >= k)
    return Chart(x, M, shift, dp, int(slot), I, k, float(where))


def physical(x, k=None, gauge=None):
    allowed = np.arange(12)
    if k is not None:
        allowed = np.delete(allowed, [k, k + 1])
    if gauge is None:
        gauge = int(allowed[abs(x[allowed]).argmax()])
    cols = np.setdiff1d(np.r_[0:23, 24], [gauge] if k is None else [gauge, k + 1, k + 12])
    P = np.eye(25)[cols]
    if k is not None:
        P[cols == k, k + 1] = 1.0
    P[(cols >= 12) & (cols < 23)] *= 4.0
    return P


def relax(s, k, ramp):
    """Virtual opening only. At ramp=1 this leaves all constraints intact."""
    if ramp == 1:
        return s
    t = s.copy()
    t[3 * k] += max(0, 1 - ramp) * (2.0 if not k % 2 else 0.5)
    t[3 * k + 1] += max(0, 1 - ramp) * 2.0
    for a in [k - 1, k + 1]:
        if 0 <= a < (len(t) - 4) // 3 - 1:
            t[3 * a] += max(0, 1 - ramp) * (1.2 if not a % 2 else 0.5)
            t[3 * a + 1] += max(0, 1 - ramp) * 1.2
    return t


def value(r, s, w):
    g = np.minimum(s, 0.0)
    return r @ r + (w * w) * (g @ g)


def step(A, U, P, w, lm, d0=None):
    J = P @ A[1:]
    B = (P @ U[1:]).T
    f = A[0] if d0 is None else A[0] + d0 @ A[1:]
    b = U[0] if d0 is None else U[0] + d0 @ U[1:]
    H = J @ J.T
    H.flat[:: len(H) + 1] += lm
    try:
        C = cho_factor(H, check_finite=False)
    except np.linalg.LinAlgError:
        return None
    u = -cho_solve(C, J @ f, check_finite=False)
    g = B @ u + b
    if min(g) < 0.0:
        W = cho_solve(C, B.T, check_finite=False)
        try:
            mu = dual(np.ascontiguousarray(B @ W), g, 1 / w**2)
        except (np.linalg.LinAlgError, RuntimeError):
            return None
        u += W @ mu
    return u @ P


def fit(
    x,
    slot,
    P,
    level,
    steps,
    w,
    *,
    clock=None,
    pair=None,
    grow=None,
    ramp=1.0,
    lm=0.001,
    d0=None,
    it=4,
    reserve=0.0,
):
    f = host(slot, level, len(x))

    def calc(a, R):
        res = f(a, R, it, pair=pair, clock=clock)
        if res is None:
            return None
        y, c = (tmp.copy() for tmp in res)
        if isinstance(grow, list):
            for face, fraction in grow:
                c[0] = relax(c[0], face, fraction)
        elif grow is not None:
            c[0] = relax(c[0], grow, ramp)
        if reserve:
            c[0] -= reserve
        return y, c

    x = x.copy()
    res = calc(x, 26)
    if res is None:
        return None
    accepted = quiet = 0
    if d0 is not None:
        # One constrained predictor for the scale-preserving contraction.
        for damping in (0.001, 0.04, 1.0, 100.0):
            du = step(*res, P, w, damping, d0)
            if du is None:
                continue
            z = x.copy()
            z[: P.shape[1]] += du + d0
            test = calc(z, 26)
            if test is not None:
                res = test
                x = z
                break
        else:
            return None
    old = value(res[0][0], res[1][0], w)
    if not np.isfinite(old):
        return None
    for j in range(steps):
        du = step(*res, P, w, lm)
        if du is None:
            lm *= 8.0
            if lm > 1e10:
                break
            continue
        z = x.copy()
        z[: P.shape[1]] += du
        test = calc(z, 1)
        nxt = value(test[0][0], test[1][0], w) if test else np.inf
        if nxt < old:
            accepted += 1
            quiet = quiet + 1 if old - nxt < 1.0e-13 * max(1.0, nxt) else 0
            old = nxt
            x = z
            lm = max(lm * 0.38, 2e-10)
            if quiet >= 3 or abs(du).max() < 3.0e-9:
                break
            res = calc(x, 26)
            if res is None:
                return None
        else:
            lm *= 5.5
            if lm > 1e10:
                break
    end = calc(x, 1)
    if end is None:
        return None
    return x, dict(
        steps=j + 1,
        accepted=accepted,
        level=level,
        raw=float(np.linalg.norm(end[0][0])),
        penalty=np.sqrt(old),
        slack=float(min(end[1][0])),
    )


def shrink(key, j, bend, clock=None, N=12):
    x, I, d = qc.baseline(key)
    slot = d["slot"]
    k = int(2 * j)
    assert slot - 6 not in (k, k + 1)
    p = x[k] - x[k + 1]
    t = x[12 + k]
    P = physical(x, k)
    history = []
    for a in np.linspace(1.0, 0.0, N + 1)[1:]:
        d0 = np.zeros(25)
        d0[k : k + 2] = np.array([0.5, -0.5]) * (p * a - (x[k] - x[k + 1]))
        d0[12 + k] = t * a**bend - x[12 + k]
        res = fit(x, slot, P, 4, 22, 5.0, grow=k, ramp=a**bend, clock=clock, d0=d0)
        if res is None:
            return None, history
        x, s = res
        history.append(s)
        if s["penalty"] > 80:
            return None, history
    x[k + 1] = x[k]
    x[12 + k] = 0.0
    q = remove(x, I, slot, k)
    C = insert(q, 10, 0.1, I[j])
    x = C.x.copy()
    for level, w, steps in [(4, 4.0, 55), (7, 30.0, 55), (7, 500.0, 65)]:
        out = fit(x, C.slot, C.M, level, steps, w, pair=C.k, clock=clock)
        if out is None:
            return None, history
        x, s = out
        history.append(s)
    return C.remove(x), history


def survey(tag, key, jlist="0,1,3,4,5", bends="1.", budget="120."):
    out = []
    clock = Clock(float(budget))
    try:
        for bend in map(float, bends.split(",")):
            for j in map(int, jlist.split(",")):
                s = clock.used()
                q, path = shrink(key, j, bend, clock)
                done = clock.used()
                rec = dict(key=key, j=j, bend=bend, time=done - s, path=path)
                if q is not None:
                    rec["q"] = q.dump()
                out.append(rec)
                print(j, bend, "ok" if q else "fail", round(done - s, 3), path[-1] if path else "-")
                write(tag, dict(cases=out, clock=clock.report()))
    except Cut:
        print("budget", clock.report())
    write(tag, dict(cases=out, clock=clock.report()))


if __name__ == "__main__":
    survey(*sys.argv[1:])
