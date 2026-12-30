"""Two directed launches, virtual zero-thickness reoptimization and physical growth."""

import numpy as np, sys
from r5ast_spc5 import host, qc, read, write, physical, fit, Clock
from r5ast_spc_kkt import Bad, state
from r5ast_spc_select import direct_root, reduction, barrier, sweep


def launch(C, a, R, red, method, sign, clock):
    center = C.withcurv(R["b"])
    path = []
    # Relative to the 100 mm Example 1, a 49.5 mm system gets a scaled curvature perturbation.
    if method == "spc":
        x = C.withcurv(R["b"] + sign * 3.0e-5 * (100 / 49.5) / R["unit"])
    elif method == "grow":
        # Prior p4-style immediate finite perturbation and opening.
        x = C.withcurv(R["b"] + sign * 0.85, -np.sign(R["slope_norm"]) * sign * 0.85 * 0.36)
        if C.k % 2:
            x[C.k + 12] = 0.21
        else:
            x[C.k + 12] = 0.21 * 1.65 / qc.G[C.I[C.k // 2], 1]
        if C.k > 0:
            x[C.k + 11] -= 0.06
        if C.k < 10:
            x[C.k + 13] -= 0.06
        return x, path
    elif method == "schur":
        direction = red["code"]
        n = 2 * len(C.I)
        # A local displacement bounded in powers and axial distances.
        t = min(
            0.09, 0.15 / max(abs(direction[:n])), 0.18 / max(0.1, max(abs(direction[n : 2 * n - 1])))
        )
        e = red["eig"][0]
        ac = np.asarray(a["ac"], int)
        M = C.tangent()
        for step in t * 2.0 ** (-np.arange(9)):
            x = center.copy()
            x[: len(C.b)] += sign * step * direction
            try:
                for _ in range(3):
                    f, _, s, A = state(x, M, C.slot, C.k, a["level"], clock)
                    if np.max(abs(s[ac]), initial=0) < 1.0e-10:
                        break
                    # Restore inherited contacts using only old variables.
                    d = np.linalg.lstsq(A[ac, :-2], -s[ac], rcond=None)[0]
                    x[: len(C.b)] += d @ C.M
                f, _, s, A = state(x, M, C.slot, C.k, a["level"], clock)
                if min(s) < -2.0e-8 or f >= R["f"]:
                    continue
                path.append(
                    dict(
                        rho=step, ratio=2 * (f - R["f"]) / (step**2 * e), actual=f - R["f"], slack=min(s)
                    )
                )
                break
            except Bad:
                continue
        else:
            raise Bad("no monotone inherited step")
    else:
        raise ValueError(method)
    P = C.tangent()
    for level, steps, w, lm in [(a["level"], 28, 8.0, 0.00015), (a["level"], 24, 65.0, 0.0001)]:
        out = fit(x, C.slot, P, level, steps, w, clock=clock, pair=C.k, lm=lm, it=5)
        if out is None:
            raise Bad("null reoptimization")
        x, s = out
        path.append(s)
    return x, path


def real(x, C, clock):
    path = []
    P = physical(x)
    for ramp, level, n, w, lm in [
        (0.10, 4, 26, 2.0, 0.004),
        (0.32, 4, 31, 4.0, 0.0008),
        (0.70, 4, 26, 6.0, 0.0003),
        (1.0, 7, 44, 15.0, 0.00012),
        (1.0, 13, 34, 120.0, 0.00001),
    ]:
        out = fit(x, C.slot, P, level, n, w, clock=clock, grow=C.k, ramp=ramp, lm=lm)
        if out is None:
            raise Bad("growth")
        x, s = out
        path.append(s)
        if s["penalty"] > 40.0:
            raise Bad("large growth loss")
    return x, path


def measure(x, slot, clock, level=16):
    t = host(slot, level)
    out = t(x, 1, 5, clock=clock)
    if out is None:
        raise Bad("measurement")
    y, s = out
    pen = y[0].reshape(5, -1)
    r = np.linalg.norm(pen[:, :-1])
    # Use actual d chief; the hinge penalty begins at 1.97% and is auxiliary.
    errors = []
    for i, theta in enumerate((0.0, 7.0, 10.0, 12.0, 14.0)):
        if not i:
            continue
        target = t.cfg[0] * np.tan(np.deg2rad(theta))
        errors.append(t.raw[0, (6 * i + 2) * t.N + 1] / target - 1.0)
    valid = bool(np.isfinite(r) and s[0].min() >= 0.0 and max(abs(u) for u in errors) < 0.02)
    return dict(
        rms_um=r, score=r * r / 625, level=level, slack=min(s[0]), distortion=errors, proxy_ok=valid
    )


def refine(x, slot, clock):
    P = physical(x)
    for level, steps, w, lm, reserve in [
        (13, 29, 800.0, 0.00001, 8.0e-6),
        (14, 23, 3500.0, 0.000005, 8.0e-6),
    ]:
        out = fit(x, slot, P, level, steps, w, clock=clock, lm=lm, it=5, reserve=reserve)
        if out is None:
            raise Bad("refine")
        x, s = out
    return x, measure(x, slot, clock)


def audit(src, tag):
    rec = []
    clock = Clock(180)
    for row in read(src)["trials"]:
        a = row.get("anchor", {})
        if not a.get("strict"):
            continue
        I = qc.baseline(read(read(src)["src"])["cases"][row["i"]]["key"])[1]
        k = 2 * row["j"]
        info = barrier(a, clock)
        for idx, ratio in [(k, 0.5), (1, 0.5), (7, 0.5), (0, 0.4), (4, 0.42), (8, 0.9), (10, 0.4)]:
            try:
                pool, data = sweep(a, idx, ratio, clock, materials=[I[row["j"]]])
                if not pool:
                    continue
                C, R = direct_root(a, pool[0], clock)
                if not R["simple"]:
                    continue
                red = reduction(C, a, R, info, clock)
            except Bad as e:
                print("skip", idx, e)
                continue
            for method in ("grow", "spc", "schur"):
                for sign in (-1.0, 1.0):
                    t0 = clock.used()
                    t = dict(idx=idx, where=ratio, b=R["b"], red=red, method=method, sign=sign)
                    try:
                        x, t["virtual"] = launch(C, a, R, red, method, sign, clock)
                        x, t["growth"] = real(x, C, clock)
                        x, t["final"] = refine(x, C.slot, clock)
                        t.update(x=x, I=C.I, slot=C.slot)
                        print(
                            "ok",
                            idx,
                            method,
                            sign,
                            t["final"]["rms_um"],
                            t["final"]["slack"],
                            clock.used() - t0,
                        )
                    except Bad as e:
                        t["reason"] = str(e)
                        print("fail", idx, method, sign, e)
                    rec.append(t)
                    write(tag, dict(src=src, tests=rec, clock=clock.report()))
            if len(rec) >= 18:
                break
        break
    print(clock.report())


if __name__ == "__main__":
    audit(*sys.argv[1:])
