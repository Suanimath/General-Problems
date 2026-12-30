"""Constrained generalized SPC. Solve old KKT, then certify null saddles by an
indefinite 2 x 2 Schur block and independently by a sampled reduced Hessian.
Coordinates are real glass identities or a split air slot. Conditions are local.
"""

import numpy as np, sys
from scipy.linalg import null_space
from scipy.optimize import brentq, nnls
from r5ast_spc5 import host, insert, Five, read, write, fit, Clock, qc


class Bad(ValueError):
    pass


def maxabs(x):
    return float(np.max(np.abs(x), initial=0.0))


def state(x, M, slot, k, level, clock):
    r = host(slot, level, len(x))(x, 26, 5, pair=k, clock=clock)
    if r is None:
        raise Bad("invalid trace")
    y, u = r
    return 0.5 * (y[0] @ y[0]), M @ (y[1:] @ y[0]), u[0].copy(), (M @ u[1:]).T


def Hmatrix(x, M, slot, k, level, clock, ac, mu, h=5e-6, rich=False):
    def gradient(d):
        z = x.copy()
        z[: M.shape[1]] += d
        _, g, s, A = state(z, M, slot, k, level, clock)
        return g - mu @ A[ac]

    def full(t):
        return np.column_stack([(gradient(d * t) - gradient(-d * t)) / (2 * t) for d in M])

    H = full(h)
    if rich:
        H = (4 * full(h * 0.5) - H) / 3.0
    return 0.5 * (H + H.T), maxabs(H - H.T)


def inertia(H, A):
    Z = null_space(A)
    eig = np.linalg.eigvalsh(Z.T @ H @ Z)
    return eig


def estimate(g, s, A):
    act = np.flatnonzero(s < 3.0e-5)
    if len(act):
        lam = nnls(A[act].T, g)[0]
        idx = (lam > 1.0e-8) | (s[act] < -5.0e-9)
        act = act[idx]
        lam = lam[idx]
    else:
        lam = np.empty(0)
    return act, lam


def polish(x, M, slot, k, level, clock, steps=8, report=False):
    x = x.copy()
    cur = state(x, M, slot, k, level, clock)
    ac, mu = estimate(cur[1], cur[2], cur[3])
    logs = []
    for i in range(steps + 1):
        f, g, s, A = cur
        a = A[ac]
        norm = maxabs(g - mu @ a)
        mismatch = maxabs(s[ac])
        if report:
            print(i, np.sqrt(2 * f), norm, mismatch, s.min(), ac.tolist(), mu.tolist())
        logs.append([norm, mismatch, float(min(s)), float(mu.min(initial=0.0))])
        if mu.min(initial=0.0) < -1.0e-8:
            ix = mu.argmin()
            ac = np.delete(ac, ix)
            mu = np.delete(mu, ix)
            continue
        others = np.setdiff1d(np.arange(len(s)), ac)
        if len(others) and s[others].min() < -3.0e-9:
            j = int(others[s[others].argmin()])
            ac = np.r_[ac, j]
            mu = np.r_[mu, 0.0]
            continue
        if len(ac) and np.linalg.matrix_rank(a) < len(ac):
            raise Bad("dependent contacts")
        if norm < 2.0e-7 and mismatch < 1.0e-9:
            break
        H, anti = Hmatrix(x, M, slot, k, level, clock, ac, mu)
        n, p = len(M), len(mu)
        K = np.block([[H, -a.T], [-a, np.zeros((p, p))]])
        delta = np.linalg.solve(K, np.r_[mu @ a - g, s[ac]])
        old = max(norm, 300 * mismatch)
        for factor in 2.0 ** (-np.arange(6)):
            z = x.copy()
            z[: M.shape[1]] += factor * delta[:n] @ M
            nu = mu + factor * delta[n:]
            try:
                test = state(z, M, slot, k, level, clock)
            except Bad:
                continue
            diff = max(maxabs(test[1] - nu @ test[3][ac]), 300 * maxabs(test[2][ac]))
            if diff < old * 0.999 or diff < 1.0e-7:
                cur = test
                x = z
                mu = nu
                break
        else:
            break
    f, g, s, A = cur
    H, anti = Hmatrix(x, M, slot, k, level, clock, ac, mu, h=8.0e-6, rich=True)
    eig = inertia(H, A[ac])
    others = np.setdiff1d(np.arange(len(s)), ac)
    vals = dict(
        rms_um=np.sqrt(2 * f),
        kkt=maxabs(g - mu @ A[ac]),
        slack=s.min(),
        contact=maxabs(s[ac]),
        dual=mu.min(initial=1.0),
        inactive_min=s[others].min(),
        anti=anti,
        relanti=anti / maxabs(H),
        eig=eig,
        ac=ac,
        mu=mu,
        history=logs,
        level=level,
    )
    vals["strict"] = bool(
        vals["kkt"] < 2.0e-6
        and vals["contact"] < 2.0e-9
        and vals["dual"] > 1.0e-8
        and vals["inactive_min"] > 2.0e-9
        and eig.min() > 1.0e-6
        and vals["relanti"] < 1.0e-6
    )
    return x, vals


def anchor(q, clock, level=7, report=False):
    C = insert(q, len(q.ids) * 2, 0.1, q.ids[0])
    x = C.x
    for w, steps in [(100.0, 35), (4500.0, 90)]:
        res = fit(x, C.slot, C.M, level, steps, w, clock=clock, pair=C.k, it=5)
        if res is None:
            raise Bad("preliminary fit")
        x, s = res
    z, a = polish(x, C.M, C.slot, C.k, level, clock, report=report)
    a["q"] = C.remove(z).dump()
    return a


def phi(C, a, b, clock, record=False):
    M = C.tangent()
    f, g, s, A = state(C.withcurv(b), M, C.slot, C.k, a["level"], clock)
    ac = np.array(a["ac"], int)
    mu = np.array(a["mu"])
    L = g - mu @ A[ac]
    if record:
        return dict(
            f=f,
            norm=maxabs(L),
            null=L[-2],
            normal=L[-1],
            contact=maxabs(s[ac]),
            slack=s.min(),
            rms_um=np.sqrt(2 * f),
            rank=int(np.linalg.matrix_rank(A[ac])) if len(ac) else 0,
        )
    return L[-1]


def scan(C, a, clock, step=1.0, span=12.0, allroots=True):
    def fun(z):
        return phi(C, a, z, clock)

    roots = []
    prev = None
    valid = bad = 0
    for b in np.arange(-span, span + 0.1 * step, step):
        try:
            lam = fun(b)
        except Bad:
            prev = None
            bad += 1
            continue
        valid += 1
        if prev and lam * prev[1] <= 0:
            try:
                root = brentq(fun, prev[0], b, xtol=5.0e-11)
                if roots and abs(root - roots[-1]["b"]) < 1.0e-7:
                    continue
                sl = (fun(root + 5.0e-5) - fun(root - 5.0e-5)) / 1.0e-4
                rs = phi(C, a, root, clock, True)
                rs.update(b=root, slope=sl)
                # At a null the inherited old objective and constraints must be independent of b.
                rs["simple"] = bool(
                    a["strict"]
                    and abs(rs["rms_um"] - a["rms_um"]) < 1.0e-8
                    and rs["norm"] < 3.0e-6
                    and rs["slack"] > -2.0e-9
                    and rs["contact"] < 2.0e-9
                    and abs(sl) > 1.0e-5
                    and rs["rank"] == len(a["ac"])
                )
                roots.append(rs)
                if not allroots:
                    break
            except (Bad, ValueError):
                pass
        prev = (b, lam)
    return dict(roots=roots, valid=valid, invalid=bad)


def verify(C, a, z, clock):
    ac = np.array(a["ac"], int)
    mu = np.array(a["mu"])
    level = a["level"]
    x = C.withcurv(z)
    M = C.tangent()
    _, g, s, A = state(x, M, C.slot, C.k, level, clock)
    A = A[ac]
    # Use a tangent plane with explicit common b and split-power p coordinates.
    old = A[:, :-2]
    Z = null_space(old)
    W = -np.linalg.lstsq(old, A[:, -2:], rcond=None)[0]
    basis = np.block([[Z, W], [np.zeros((2, Z.shape[1])), np.eye(2)]])
    H, anti = Hmatrix(x, M, C.slot, C.k, level, clock, ac, mu, h=7.0e-6, rich=True)
    h = basis.T @ H @ basis
    Schur = h[-2:, -2:] - h[-2:, :-2] @ np.linalg.solve(h[:-2, :-2], h[:-2, -2:])
    eig = inertia(H, A)
    return dict(
        grad=maxabs(g - mu @ A),
        anti=anti,
        relanti=anti / maxabs(H),
        s=null_space(A).shape[1],
        eig=eig,
        oldeig=np.linalg.eigvalsh(h[:-2, :-2]),
        tangent_error=maxabs(A @ basis),
        tangent_b=maxabs(h[:-1, -2]),
        schur=Schur,
        det=np.linalg.det(Schur),
    )


def survey(src, tag, level="7", verbose="0"):
    first = read(src)["cases"]
    clock = Clock(180.0)
    trials = []
    for i, t in enumerate(first):
        if "q" not in t:
            continue
        q = Five.load(t["q"])
        try:
            a = anchor(q, clock, int(level), int(verbose) > 0)
            print(
                "anchor",
                i,
                t["j"],
                a["strict"],
                a["rms_um"],
                a["kkt"],
                a["contact"],
                a["dual"],
                a["eig"][:3],
            )
            rec = dict(i=i, j=t["j"], anchor=a, scan=[])
            if a["strict"]:
                q = Five.load(a["q"])
                for k, where in [(2 * t["j"], 0.5), (3, 0.5), (7, 0.5), (10, 1.0), (0, 0.1)]:
                    M = insert(
                        q,
                        k,
                        where,
                        qc.names.index(qc.read("models/" + t["key"] + ".json")["ids"][t["j"]]),
                    )
                    roots = scan(M, a, clock)
                    print(
                        "roots",
                        k,
                        roots["valid"],
                        [(r["simple"], round(r["b"], 6), round(r["slope"], 5)) for r in roots["roots"]],
                    )
                    if roots["roots"]:
                        r = roots["roots"][0]
                        r["verify"] = verify(M, a, r["b"], clock)
                    rec["scan"].append(dict(k=k, where=where, **roots))
        except (Bad, np.linalg.LinAlgError, RuntimeError) as e:
            print("problem", e)
            rec = dict(i=i, j=t["j"], reason=str(e))
        trials.append(rec)
        write(tag, dict(src=src, trials=trials, clock=clock.report()))
    print(clock.report())


if __name__ == "__main__":
    survey(*sys.argv[1:])
