"""Exact blue-red focus-split derivative from a physical 1 mm measurement pair.
Use both the image and the slope derivative. No colour refocus of the scored sensor.
"""

import numpy as np, sys
from r5ast_spc_phase import host, Clock, qc, insert, Five, read, write, Bad, price


def project(Y0, Y1, nodes):
    # Rotational symmetry. The sagittal x is odd in the missing half-plane.
    # Work with the unmixed intercepts. Zeros include chief and rim checks.
    D = Y0.reshape(5, 3, -1, 2).copy()
    U = Y1.reshape(D.shape) - D
    w = nodes[None, None, :, 2, None]
    D[..., 1] -= (D * w).sum(2, keepdims=True)[..., 1]
    U[..., 1] -= (U * w).sum(2, keepdims=True)[..., 1]
    A = (w * U * U).sum(2, keepdims=True)
    B = (w * D * U).sum(2, keepdims=True)
    focus = -1000 * B / A
    H = np.zeros_like(A)
    H[-1, :, 0, :] = np.array([[1, -1], [0, 0], [-1, 1]])
    total = float((H * focus).sum())
    q = -1000.0 * w * H / A
    dD = q * U
    dU = q * (D - 2.0 * B / A * U)
    return total, (dD - dU).ravel(), dU.ravel(), focus.reshape(5, 3, 2)


def bundle(C, a, clock, b=0.0, dp=0.0, need=True):
    level = a["level"]
    f = host(C.slot, level, len(C.x))
    g = f.lib
    N = f.N * 15
    raw = np.zeros((2, 2 * N + len(f.rad), 9))
    q = []
    O = []
    for shift in range(2):
        if need:
            g.capture(C.k + 1, raw[shift].ctypes.data)
        g.pull(float(shift))
        try:
            r = f(C.withcurv(b, dp), 26 if need else 1, 5, pair=C.k, clock=clock)
        finally:
            g.pull(0.0)
            g.capture(-1, None)
        if r is None:
            raise Bad("astigmatism probe invalid")
        Y = f.out if need else f.raw
        q.append(Y[0, : 2 * N].copy())
        if need:
            O.append(Y[1 : 1 + len(C.b), : 2 * N].copy())
    angle, dx, dy, focus = project(*q, f.nodes)
    if not need:
        return angle
    grad = O[0] @ dx + O[1] @ dy
    n = qc.G[C.I[C.k // 2]]
    incident = n if C.k % 2 else np.ones(3)
    placed = np.ones(3) if C.k % 2 else n
    unit = 0.0065 / (n[1] - 1.0) / f.S[-3]
    ray = raw[:, : 2 * N].reshape(2, N, 2, 9)
    state = ray[0, :, 0].copy()
    state[:, 5:] = np.einsum("scij,sci->cj", ray[..., 5:], np.stack((dx, dy)).reshape(2, N, 2))
    wave = np.arange(N) // f.N % 3
    rows = np.ascontiguousarray(np.column_stack((wave, incident[wave], state)))
    fraw = price(rows, [b * unit], [placed], 0.0)[0].item()
    term = (C.p @ grad / unit - fraw) / (placed[1] - incident[1])
    return rows, term, unit, angle, grad, focus


def tests(q, a, clock):
    trials = []
    mats = qc.catalogue[::353]
    for k in (0, 1, 2, 5, 6, 7, 8, 9, 10):
        group = mats[:1] if k % 2 else mats
        C = insert(q, k, 0.42, group[0])
        for b in [0.0, C.x[max(0, k - 1)], -2.0, 2.0]:
            try:
                h, gamma, unit, B, _, focus = bundle(C, a, clock, b)
                break
            except Bad:
                continue
        else:
            continue
        mat = np.ones((1, 3)) if k % 2 else qc.G[group]
        steps = np.arange(-7, 8) * 0.012
        preds, _ = price(h, steps, mat, gamma)
        check = []
        for j, index in enumerate(group):
            T = insert(q, k, 0.42, index)
            norm = unit if k % 2 else unit * (qc.G[group[0], 1] - 1.0) / (qc.G[index, 1] - 1.0)
            for l, c in enumerate(steps):
                z = c / norm
                try:
                    _, _, _, B0, grad, _ = bundle(T, a, clock, z)
                    exact = T.p @ grad
                    hfd = 1.0e-5
                    numeric = (
                        bundle(T, a, clock, z, hfd, False) - bundle(T, a, clock, z, -hfd, False)
                    ) / (2 * hfd)
                except Bad:
                    continue
                pred = preds[l, j] * norm
                if not np.isfinite(pred):
                    continue
                check.append(
                    [
                        B - B0,
                        exact,
                        pred,
                        abs(exact - pred) / max(0.1, abs(exact)),
                        abs(exact - numeric) / max(0.1, abs(exact)),
                    ]
                )
        assert check
        err = np.max(abs(np.asarray(check)[:, [0, 3, 4]]), axis=0)
        print("astig", k, len(check), B, gamma, err)
        trials.append(dict(k=k, err=err, gamma=gamma, steps=len(check), examples=check[:2], focus=focus))
    return trials


def audit(src, tag):
    clock = Clock(120)
    out = []
    for t in read(src)["trials"]:
        if "anchor" in t:
            a = t["anchor"]
            q = Five.load(a["q"])
            out.append(tests(q, a, clock))
            if a["strict"]:
                break
    write(tag, dict(src=src, tests=out, clock=clock.report()))
    print(clock.report())


if __name__ == "__main__":
    audit(*sys.argv[1:])
