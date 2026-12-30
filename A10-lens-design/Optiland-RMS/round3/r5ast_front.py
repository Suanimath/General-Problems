"""Disjoint E1-E2 and E4-E5 matrix-preserving folds.

Cache the true optical effect of each individual group at the common
sensor. Pair residuals after eliminating a regularized geometric tangent,
then retrace the proposed group combinations. The cached additive model
does not claim exact additivity of finite-separation ray responses.
"""

import numpy as np, sys, time
from r5ast_module import Module, qc, lens, save
from r5ast_fold import Shape
from r5ast_trials import atomic, basis, digest
from r5ast_screen import sag
from r5ast_flux import fc


class Pair:
    def __init__(self, B, i):
        self.B = B
        self.j = j = 2 * i
        self.r = Shape.read(B.c[j : j + 4], B.d[j : j + 3], B.L0[i : i + 2])
        self.a = B.s
        self.q = np.r_[j : j + 4, 12 + j : 15 + j]

    def candidates(self, width=47, size=26):
        r = self.r
        a0, d, t, eta, b = r.hyperbola(0.0)
        # For the positive-T connected component sample both sides
        # of the wedge fold. Include the anchor exactly.
        gaps = np.unique(
            np.r_[np.geomspace(0.0005, 10.0, size), r.gap, r.gap * np.geomspace(0.6, 1.6, 7)]
        )
        grid = np.unique(
            np.r_[r.u, -r.u, 0.0, np.linspace(-1.3, 1.3, width), r.u + np.linspace(-0.075, 0.075, 13)]
        )
        G, U, S = map(np.ravel, np.meshgrid(gaps, grid, [-1.0, 1.0], indexing="ij"))
        valid = (r.hyperbola(G)[2] > 1.0e-9) & (abs(G - b) > 0.01)
        g, u, s = G[valid], U[valid], S[valid]
        c, h = r.form(g, u, s)
        ok = (
            (np.max(abs(c), 1) < 0.23)
            & (np.min(h[:, [0, 2]], 1) > 1.2)
            & (np.max(h[:, [0, 2]], 1) < 42.0)
        )
        L = self.B.base.clear
        j = self.j
        ra, rb = np.max(L[j : j + 2]), np.max(L[j + 2 : j + 4])
        radii = np.array([ra, ra, rb, rb])
        rim = np.array([ra, min(ra, rb), rb])
        edge = h + sag(c[:, 1:], rim) - sag(c[:, :-1], rim)
        ok &= (abs(c * radii).max(1) < 1.06) & ((edge - [1.0, 0.0, 1.0]).min(1) > -1.6)
        a = np.flatnonzero(ok)
        v = np.column_stack([g, u, s])
        # Keep a common exact zero displacement at index 0.
        zero = np.argmin(abs(u - r.u) + abs(g - r.gap) + abs(s - r.sign))
        assert ok[zero]
        a = np.r_[zero, a[a != zero]]
        z = np.broadcast_to(self.B.cfg["z"], (len(a), 25)).copy()
        z[:, j : j + 4] = c[a] * 100.0 * self.a
        z[:, 12 + j : 15 + j] = h[a] / self.a
        X = qc.pack(z, np.broadcast_to(self.B.L0, (len(a), 6, 3)))
        assert np.max(abs(X[0] - self.B.x)) < 1.0e-8
        X[0] = self.B.x
        return (
            X,
            v[a],
            dict(
                total=len(G),
                valid=len(a),
                t0=t,
                base_u=r.u,
                base_g=r.gap,
                transition=b * t / (1.0 - a0 * d) if a0 * d != 1.0 else None,
            ),
        )


def measure(f, X):
    rows = []
    sl = []
    keep = []
    for i, x in enumerate(X):
        z = f(x, 1, 5)
        if z is None:
            continue
        y, s = z[0][0].copy(), z[1][0].copy()
        if np.linalg.norm(y) > 500.0 or min(s) < -3.0:
            continue
        keep.append(i)
        rows.append(y)
        sl.append(s)
    return np.array(keep, int), np.array(rows), np.array(sl)


def projector(f, X, W=12.0, reg=0.00016):
    R, S = f(X, 26, 5)
    active = np.flatnonzero(S[0] < 0.0001)
    D = basis(False)
    Q = np.vstack([R[1 + D].T, W * S[1 + D][:, active].T, np.diag(np.sqrt(reg) * qc.metric[D])])
    U = np.linalg.qr(Q, mode="reduced")[0]

    def key(rows, sl):
        z = np.column_stack([rows, W * sl[:, active], np.zeros((len(rows), len(D)))])
        p = z - (z @ U) @ U.T
        q = np.linalg.norm(np.minimum(sl, 0.0), axis=1)
        return p, np.hypot(np.linalg.norm(p, axis=1), 0.08 * q)

    return key


def slim(codes, raw, score, cap=430):
    if len(codes) <= cap:
        return np.arange(len(codes))
    # Keep broad coverage along signed u and gap, independently of rank.
    bins = np.column_stack(
        [np.round(np.log(codes[:, 0]) * 0.9), np.round(codes[:, 1] * 11.0), codes[:, 2]]
    )
    order = np.argsort(score)
    leaders = order[np.unique(bins[order], axis=0, return_index=True)[1]]
    spread = leaders[np.argsort(score[leaders])[: cap // 2]]
    selected = np.unique(np.r_[0, spread, order[: cap // 3], np.argsort(raw)[: cap // 7]])
    return selected


def bilinear(F, G, zero):
    U = F - zero
    return np.maximum(0.0, np.sum(U * U, 1)[:, None] + np.sum(G * G, 1)[None, :] + 2.0 * (U @ G.T))


def stage(tag="r5ast_front", count="48"):
    B = Module()
    T = time.monotonic()
    f = lens(5)
    key = projector(f, B.x)
    tables = []
    meta = []
    for i in (0, 3):
        M = Pair(B, i)
        X, code, data = M.candidates()
        ix, y, s = measure(f, X)
        assert ix[0] == 0
        pred, score = key(y, s)
        a = slim(code[ix], np.linalg.norm(y, axis=1), score)
        tables.append((X[ix[a]], code[ix[a]], y[a], pred[a], s[a]))
        data.update(propagating=len(ix), slim=len(a))
        meta.append(data)
        print("library", i, data, time.monotonic() - T, flush=True)
    A, D = tables
    raw = bilinear(A[2], D[2], A[2][0])
    proxy = bilinear(A[3], D[3], A[3][0])
    norm = np.linalg.norm
    cost = norm(np.minimum(A[4][:, None, :] + D[4][None, :, :] - A[4][0], 0.0), axis=2)
    valid = (np.arange(len(A[0]))[:, None] != 0) & (np.arange(len(D[0]))[None, :] != 0)
    du1 = np.abs(A[1][:, 1] - A[1][0, 1])[:, None]
    du2 = np.abs(D[1][:, 1] - D[1][0, 1])[None, :]
    ranked = proxy + 0.0001 * raw + 0.01 * cost**2
    metrics = [
        ranked,
        raw + cost**2,
        ranked / (0.001 + du1 * du2),
        ranked / (0.01 + du1 + du2),
        ranked / (0.01 + du2) ** 2,
        ranked / (0.01 + du1) ** 2,
    ]
    keys = []
    for met in metrics:
        take = np.argsort(np.where(valid, met, np.inf).ravel())[:390]
        keys.extend(take.tolist())
    ids = np.unique(np.asarray(keys, int))
    left, right = np.unravel_index(ids, raw.shape)
    keep = valid[left, right]
    i, j = left[keep], right[keep]
    joint = A[0][i] + D[0][j] - B.x
    ix, y, S = measure(f, joint)
    assert len(ix) > 0
    i, j = i[ix], j[ix]
    joint = joint[ix]
    _, est = key(y, S)
    v = norm(y, axis=1)
    moment = []
    for x in joint:
        f(x, 1, 5)
        try:
            moment.append(fc(f, deriv=False)[-1, 0])
        except ValueError:
            moment.append(np.nan)
    moment = np.array(moment)
    overlap = norm(y - A[2][i] - D[2][j] + A[2][0], axis=1)
    length = du1[i, 0] + du2[0, j]
    value = np.hypot(est, 0.01 * v)
    ns = np.column_stack([value, value / (0.025 + length), v, abs(moment) + 3.0 * value, ranked[i, j]])
    selected = []
    seen = set()
    for k in np.argsort(ns, axis=0, kind="stable").ravel():
        if len(selected) >= int(count):
            break
        if (int(i[k]), int(j[k])) in seen or not np.isfinite(moment[k]):
            continue
        selected.append(k)
        seen.add((int(i[k]), int(j[k])))
    assert selected
    q = np.array(selected)
    X = np.stack([A[0][i[q]], D[0][j[q]], joint[q]])
    I = np.broadcast_to(B.ids, (len(q), 6)).copy()
    atomic(
        "models/" + tag + ".npz",
        x=X,
        I=I,
        idx=q,
        arms=["front", "rear", "joint"],
        cement=[False] * 3,
        codes=np.stack([A[1][i[q]], D[1][j[q]]]),
        metrics=ns[q],
        FC=moment[q],
        interaction=overlap[q],
    )
    save(
        tag,
        dict(
            groups=meta,
            combinations=int(sum(valid.ravel())),
            paired=len(ids),
            propagated=len(ix),
            retained=len(q),
            min_forecast=float(min(est)),
            median_interaction=float(np.median(overlap[q])),
            elapsed=time.monotonic() - T,
            source=digest(["r5ast_front.py", "r5ast_fold.py"]),
        ),
    )
    print("paired", len(ix), len(q), time.monotonic() - T, flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
