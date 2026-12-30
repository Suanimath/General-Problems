"""Catalogue selection on a constrained null line and the bordered Hessian descent.
The optical-path formula is a screen only. Each accepted root goes through the
full identity, old-geometry KKT and contact checks before either launch.
"""

import sys
import numpy as np
from scipy.optimize import brentq
from r5ast_spc5 import insert, Five, read, write
from r5ast_spc_cpu import host, Clock, qc
from r5ast_spc_kkt import Bad, phi, Hmatrix, state
from r5ast_spc_phase import shape, price
from r5ast_spc_astig import bundle


def barrier(a, clock):
    q = Five.load(a["q"])
    C = insert(q, len(q.ids) * 2, 0.1, q.ids[0])
    ac = np.asarray(a["ac"], int)
    mu = np.asarray(a["mu"])
    M = C.M
    f, g, s, A = state(C.x, M, C.slot, C.k, a["level"], clock)
    H, anti = Hmatrix(C.x, M, C.slot, C.k, a["level"], clock, ac, mu, h=7e-6, rich=True)
    _, _, _, B, dB, _ = bundle(C, a, clock)
    K = np.block([[H, -A[ac].T], [-A[ac], np.zeros((len(mu), len(mu)))]])
    U = np.linalg.inv(K)
    lam = U @ np.r_[M @ dB, np.zeros(len(mu))]
    # Old variable direction for the derivative w.r.t. a focus-split load.
    h = 3.0e-5 / max(0.1, np.max(abs(lam[: len(M)] @ M)), np.max(abs(lam[len(M) :]), initial=0))
    probes = []
    for sign in (-1, 1):
        x = C.x.copy()
        x[: M.shape[1]] += sign * h * lam[: len(M)] @ M
        m = mu + sign * h * lam[len(M) :]
        probes.append((C.remove(x), dict(a, mu=m)))
    return dict(step=h, probes=probes, U=U, split=B, anti=anti, dB=M @ dB)


def calibrated(C, a, clock):
    for b in [0.0, C.x[max(0, C.k - 1)], C.x[min(2 * len(C.I) - 1, C.k + 2)], -2.0, 2.0, -4.0, 4.0]:
        try:
            return b, shape(C, a, clock, b)
        except Bad:
            continue
    raise Bad("calibration failure")


def sweep(a, k, where, clock, materials=None, mesh=33, info=None):
    q = Five.load(a["q"])
    if k % 2:
        ids = np.array([q.ids[k // 2]], int)
        spec = np.ones((1, 3))
    else:
        ids = np.array(qc.catalogue if materials is None else materials, int)
        spec = qc.G[ids]
    C = insert(q, k, where, ids[0])
    b0, (h, gamma, unit) = calibrated(C, a, clock)
    c = np.linspace(-0.16, 0.16, mesh)
    hstep = c[1] - c[0]
    clock.check()
    F, D = price(h, c, spec, gamma)
    clock.check()
    valid = (D[:-1] > 0) & (D[1:] > 0)
    l, j = np.where(
        (np.signbit(F[:-1]) != np.signbit(F[1:]))
        & valid[:, None]
        & np.isfinite(F[:-1])
        & np.isfinite(F[1:])
    )
    if not len(l):
        return [], dict(bends=len(c), sizes=len(ids), crossings=0)
    mix = abs(F[l, j]) / (abs(F[l, j]) + abs(F[l + 1, j]))
    z = c[l] + hstep * mix
    slope = (F[l + 1, j] - F[l, j]) / hstep

    def interp(X):
        return (1.0 - mix) * X[l, j] + mix * X[l + 1, j]

    if info is not None:
        hb, gb, _, B, _, _ = bundle(C, a, clock, b0)
        dB = interp(price(hb, c, spec, gb)[0])
        for scale, (qp, ap) in zip((-1.0, 1.0), info["probes"]):
            cp = insert(qp, k, where, ids[0])
            hh, gg, up = shape(cp, ap, clock, b0)
            # Hold normalized b fixed in the bordered solver while the affine scale changes.
            ratio = up / unit
            dp = ratio * interp(price(hh, c * ratio, spec, gg)[0])
            dB -= scale * dp / (2.0 * info["step"])
            clock.check()
    else:
        B = dB = None
    # Optical utility at a common physical change of lens power.
    contrast = abs(1.0 - qc.G[ids[j], 1])
    slope_power = abs(slope) / contrast
    rows = []
    for r in range(len(z)):
        t = dict(
            k=int(k),
            where=where,
            mat=int(ids[j[r]]),
            z=float(z[r]),
            lo=c[l[r]],
            hi=c[l[r] + 1],
            slope=float(slope[r]),
            slope_power=float(slope_power[r]),
            col=int(j[r]),
            min_cos2=min(D[l[r]], D[l[r] + 1]),
            gap=bool(k % 2),
        )
        if info is not None:
            t.update(B=B, dBdp=float(dB[r]), astig=abs(dB[r]) / contrast[r])
        rows.append(t)
    return rows, dict(
        sizes=len(ids),
        bends=len(c),
        crossings=len(rows),
        valid_bends=int(valid.sum()),
        finite=int(np.isfinite(F).sum()),
        gamma=gamma,
    )


def direct_root(a, t, clock):
    C = insert(Five.load(a["q"]), t["k"], t["where"], t["mat"])
    f = host(C.slot, a["level"], len(C.x))
    # Affine normalization. An identity has identical system scale at any bend.
    if C.val(C.x, a["level"], 5, False, clock) is None:
        if not C.k % 2:
            raise Bad("invalid flat reference")
        calibrated(C, a, clock)
    unit = 0.0065 / (qc.G[C.I[C.k // 2], 1] - 1) / f.S[-3]

    def call(y):
        return phi(C, a, y, clock)

    x0, x1 = t["lo"] / unit, t["hi"] / unit
    try:
        root = brentq(call, x0, x1, xtol=1.0e-10)
    except ValueError as e:
        raise Bad(str(e)) from e
    slope = (call(root + 5.0e-5) - call(root - 5.0e-5)) / 1.0e-4
    rs = phi(C, a, root, clock, True)
    rs.update(b=root, slope_norm=slope, unit=unit)
    rs["simple"] = bool(
        a["strict"]
        and abs(rs["rms_um"] - a["rms_um"]) < 1.0e-8
        and rs["norm"] < 3.0e-6
        and rs["slack"] > -2.0e-9
        and rs["contact"] < 2.0e-9
        and abs(slope) > 1.0e-5
        and rs["rank"] == len(a["ac"])
    )
    return C, rs


def reduction(C, a, root, info, clock):
    b = root["b"]
    M = C.tangent()
    ac = np.asarray(a["ac"], int)
    mu = np.asarray(a["mu"])
    dim = len(C.M)

    def dL(dp):
        _, g, s, A = state(C.withcurv(b, dp), M, C.slot, C.k, a["level"], clock)
        return g - mu @ A[ac], A

    h = 5.0e-6
    u, A = dL(0.0)
    Lp = (dL(h)[0] - dL(-h)[0]) / (2 * h)
    gap = A[ac, -1]
    v = np.r_[Lp[:dim], -gap]
    sol = -info["U"] @ v
    yp = sol[:dim]
    mp = sol[dim:]
    d = Lp[-2]
    e = Lp[-1] + v @ sol
    eig, V = np.linalg.eigh(np.array([[0.0, d], [d, e]]))
    angle = V[:, 0] * np.sign(V[0, 0])
    code = angle[0] * C.b + angle[1] * (C.p + yp @ C.M)
    _, _, _, B, dB, _ = bundle(C, a, clock, b)
    new = dB @ (C.p + yp @ C.M)
    return dict(
        d=d,
        e=e,
        det=-d * d,
        eig=eig,
        pair_direction=angle,
        dz=yp,
        dmu=mp,
        code=code,
        tangent=max(abs(A[ac, :dim] @ yp + gap), default=0.0),
        dB=new,
        B=B,
        stationarity=max(abs(u)),
        slope_error=d - root["slope_norm"],
    )


def audit(src, tag):
    clock = Clock(120)
    out = []
    for case in read(src)["trials"]:
        a = case.get("anchor", {})
        if not a.get("strict"):
            continue
        info = barrier(a, clock)
        for k, ratio in [
            (2 * case["j"], 0.5),
            (0, 0.6),
            (1, 0.5),
            (4, 0.5),
            (7, 0.5),
            (8, 0.5),
            (10, 0.9),
        ]:
            try:
                pool, summary = sweep(a, k, ratio, clock, info=info)
                print("catalogue", k, summary, clock.used())
                tests = []
                for t in pool[:: max(1, len(pool) // 4)][:4]:
                    try:
                        C, r = direct_root(a, t, clock)
                        z = reduction(C, a, r, info, clock)
                        tests.append(dict(screen=t, root=r, bend=z))
                        print(
                            "  ",
                            t["k"],
                            t["mat"],
                            r["simple"],
                            z["eig"],
                            z["slope_error"],
                            t["dBdp"] * r["unit"],
                            z["dB"],
                        )
                    except Bad:
                        continue
                out.append(dict(k=k, pool=summary, tests=tests))
            except Bad as e:
                print("bad", k, e)
            write(tag, dict(src=src, summary=out, clock=clock.report()))
        break
    print(clock.report())


if __name__ == "__main__":
    audit(*sys.argv[1:])
