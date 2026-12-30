"""Optical-path shape derivative of a null interface. An adjoint bundle on the
identity prices arbitrary inserted catalogue glasses and common curvatures.
Direct q4 re-aiming is still necessary before growth or candidate selection.
"""

import sys
import numpy as np
from r5ast_spc_cpu import library, host, Clock, qc
from r5ast_spc5 import insert, Five, read, write
from r5ast_spc_kkt import Bad, phi


def channels(f, C, y, ac, mu):
    m = len(f.rad)
    M = 30 * f.N + m
    grad = np.zeros(M)
    group = y.reshape(5, -1)
    grad[:-m] = (
        group[:, :-1].reshape(5, 3, f.N, 2) * (1000 * np.sqrt(f.nodes[:, 2] / 15))[None, None, :, None]
    ).ravel()
    # Distortion residual applies to the d chief if active.
    for j in range(1, 5):
        row = 6 * j * f.N + 2 * f.N + 1
        target = f.cfg[0] * np.tan(np.deg2rad([0.0, 7.0, 10.0, 12.0, 14.0][j]))
        side = f.out[0, row] / target - 1.0
        grad[row] += 1000 * group[j, -1] * np.sign(side) / target
    if len(ac):
        temp = np.zeros((m + 1, f.T.shape[1]))
        rr = np.vstack((f.out[0, -m:], np.eye(m)))
        df = np.empty((m + 1, f.inherit.shape[1]))
        f.lib.inherited(C.k, m + 1, 0, *(a.ctypes.data for a in (f.cfg, f.S, temp, rr, df)))
        grad[-m:] -= df[1:, ac] @ mu
    return grad


def shape(C, a, clock, b=0.0):
    """Freeze aimed ray state and pupil adjoint. Calibrate the d-line affine term once."""
    level = a["level"]
    ac = np.asarray(a["ac"], int)
    mu = np.asarray(a["mu"])
    f = host(C.slot, level, len(C.x))
    g = f.lib
    M = f.N * 30 + len(f.rad)
    raw = np.zeros((M, 9))
    g.capture(C.k + 1, raw.ctypes.data)
    try:
        r = f(C.withcurv(b), 26, 5, pair=C.k, clock=clock)
    finally:
        g.capture(-1, None)
    if r is None:
        raise Bad("reference ray cannot enter null")
    y, u = r
    v = C.p @ (y[1:] @ y[0] - u[1:, ac] @ mu)
    n = qc.G[C.I[C.k // 2]]
    incident = n if C.k % 2 else np.ones(3)
    placed = np.ones(3) if C.k % 2 else n
    unit = 0.0065 / (n[1] - 1.0) / f.S[-3]
    v /= unit
    s = channels(f, C, y[0], ac, mu)
    rays = np.r_[np.arange(f.N * 15), np.argmax(f.rad, axis=1)]
    wave = (rays // f.N) % 3
    # Both detector channels use the same incident state. Combine their adjoints.
    N = f.N * 15
    z = raw[: 2 * N].reshape(N, 2, 9)
    summed = np.vstack((z[:, 0], raw[2 * N :]))
    summed[:N, 5:] = np.einsum("cij,ci->cj", z[..., 5:], s[: 2 * N].reshape(N, 2))
    summed[N:, 5:] *= s[2 * N :, None]
    rows = np.ascontiguousarray(np.column_stack((wave, incident[wave], summed)))
    assert rows.shape == (N + len(f.rad), 11) and min(rows[:, 6]) > 0.07
    base = price(rows, [b * unit], [placed], 0.0)[0].item()
    return rows, (v - base) / (placed[1] - incident[1]), unit


def price(rows, cs, G, correction):
    gl = np.ascontiguousarray(G, float).reshape(-1, 3)
    c = np.ascontiguousarray(cs, float).ravel()
    a = np.empty((len(c), len(gl)))
    d = np.empty(len(c))
    library().price(
        len(rows),
        rows.ctypes.data,
        c.ctypes.data,
        len(c),
        gl.ctypes.data,
        len(gl),
        a.ctypes.data,
        d.ctypes.data,
        0.0,
    )
    # Most calls use air as incident glass. For a split use the d incident index.
    idx = np.flatnonzero(rows[:, 0] == 1)[0]
    a += correction * (gl[None, :, 1] - rows[idx, 1])
    return a, d


def tests(q, a, clock):
    rows = []
    which = qc.catalogue[::243]
    for k in (0, 1, 2, 5, 6, 7, 8, 9, 10):
        gx = which if not k % 2 else which[:1]
        where = 0.42
        C = insert(q, k, where, gx[0])
        for b in [0.0, C.x[max(0, k - 1)], -2.0, 2.0]:
            try:
                h, gamma, unit = shape(C, a, clock, b)
                break
            except Bad:
                continue
        else:
            continue
        m = np.ones((1, 3)) if k % 2 else qc.G[gx]
        steps = np.arange(-8, 9) * 0.012
        prices, _ = price(h, steps, m, gamma)
        check = []
        for j, index in enumerate(gx):
            T = insert(q, k, where, index)
            unit2 = unit if k % 2 else unit * (qc.G[gx[0], 1] - 1.0) / (qc.G[index, 1] - 1.0)
            for l, curv in enumerate(steps):
                try:
                    true = phi(T, a, curv / unit2, clock)
                except Bad:
                    continue
                expected = prices[l, j] * unit2
                if not np.isfinite(expected):
                    continue
                check.append([true, expected, true - expected, (true - expected) / max(0.1, abs(true))])
        assert check
        err = np.max(abs(np.asarray(check)[:, 2:]), axis=0)
        print("phase", k, len(check), gamma, err)
        rows.append(dict(k=k, err=err, gamma=gamma, steps=len(check), examples=check[:2]))
    return rows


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
