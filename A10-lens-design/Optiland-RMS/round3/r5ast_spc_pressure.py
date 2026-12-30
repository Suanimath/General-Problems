"""At a spherical null, evaluate two thickness/power prices as a function
of both axial position and common curvature. All responses are per physical
mm or per mm^-1 in air. An inherited-geometry construction is not a permitted
competition endpoint.
"""

import ctypes as ct
import functools
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
from r5ast_spc5 import Five, insert, host, qc, Clock, read, write
from r5ast_spc_select import calibrated, Bad
from r5ast_spc_kkt import state
from r5ast_spc_phase import price


@functools.lru_cache()
def thickness_kernel():
    """The normal displacement of the outgoing surface is 1-c²W, W=z h/(b+sqrt(D)).
    Reuse exactly the same spectral quadrature and the same validity tests.
    """
    src = Path("r5ast_spc.cpp").read_text()
    src = src[src.index("struct SPSpectral {") :]
    curv = "z*K*(W*(db+.5*dD/B)-dh)-dz*W,-.5*z*W*n*n*dD"
    assert src.count(curv) == 1
    change = "c*c*(z*K*(W*(db+.5*dD/B)-dh)-dz*W),.5*(1.-c*c*z*W)*n*n*dD"
    src = src.replace(curv, change).replace('"C" int price(', '"C" int thickness(')
    src = (
        "#include <cmath>\n#include <cstring>\n#include <algorithm>\n#include <vector>\nusing namespace std;\n"
        + src
    )
    path = Path("runs/r5ast_spc_t" + hashlib.sha256(src.encode()).hexdigest()[:15] + ".so")
    if not path.is_file():
        tmp = path.with_suffix(".tmp.so")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-march=native",
                "-ffp-contract=fast",
                "-O3",
                "-fno-math-errno",
                "-fPIC",
                "-x",
                "c++",
                "-shared",
                "-o",
                str(tmp),
                "-",
            ],
            input=src,
            text=True,
            check=True,
        )
        tmp.replace(path)
    obj = ct.CDLL(str(path))
    i, p = ct.c_int, ct.c_void_p
    obj.thickness.argtypes = [i, p, p, i, p, i, p, p, ct.c_double]
    return obj


def thick(rows, cs, G):
    gl = np.ascontiguousarray(G, float).reshape(-1, 3)
    c = np.ascontiguousarray(cs, float).ravel()
    assert rows.flags.c_contiguous and rows.shape[1] == 11
    a = np.empty((len(c), len(gl)))
    d = np.empty(len(c))
    thickness_kernel().thickness(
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
    return a


def vectors(C, scale):
    """Physical dz moves both faces. Physical dt moves only the outgoing face.
    Both leave all old vertex positions fixed before EFL and focus compensation.
    """
    n = 2 * len(C.I)
    k = C.k
    assert 0 < k < n - 2
    index = qc.G[C.I[k // 2], 1]
    nin, nout = (index, 1.0) if k % 2 else (1.0, index)
    fi = index / 1.65 if k % 2 else 1.0
    fo = 1.0 if k % 2 else index / 1.65
    z = np.zeros_like(C.p)
    z[n + k - 1] = 1.0 / (scale * fi)
    z[n + k + 1] = -z[n + k - 1]
    t = np.zeros_like(C.p)
    t[n + k] = 1.0 / (scale * fo)
    t[n + k + 1] = z[n + k + 1]
    length = (C.x[n + k - 1] + C.x[n + k + 1]) * scale * fi
    unit = 0.0065 / (index - 1.0) / scale
    return z, t, nin, nout, length, unit


def direct(C, a, scale, c, clock, full=False):
    z, t, n, m, L, unit = vectors(C, scale)
    M = np.vstack([C.M, C.b, z, C.p, t])
    x = C.withcurv(c / unit)
    f, g, s, A = state(x, M, C.slot, C.k, a["level"], clock)
    ac = np.asarray(a["ac"], int)
    mu = np.asarray(a["mu"], float)
    grad = g - mu @ A[ac]
    if full:
        return x, M, f, grad, s, A
    return grad[-2:] / np.array([unit, 1.0])


def point(H, c, glass):
    """Independent directional derivatives of the two generating functions."""
    wave, n, x, y, u, v, w, qx, qy, qu, qv = H.T
    m = glass[wave.astype(int)]
    dx, dy, du, dv = qu / n, qv / n, -qx / n, -qy / n
    dw = -(u * du + v * dv) / w
    h = x * x + y * y
    dh = 2.0 * (x * dx + y * dy)
    b = w - c * (x * u + y * v)
    db = dw - c * (dx * u + dy * v + x * du + y * dv)
    D = b * b - c * c * h
    dD = 2.0 * b * db - c * c * dh
    D2 = m * m - n * n * (1.0 - D)
    if min(D.min(), D2.min()) <= 1.0e-5 or b.min() <= 0:
        raise Bad("unreachable reference")
    a = np.sqrt(D)
    e = np.sqrt(D2)
    W = w * h / (a + b)
    dW = (dw * h + w * dh - W * (db + 0.5 * dD / a)) / (a + b)
    k = e - n * a
    dk = 0.5 * dD * n * (n / e - 1.0 / a)
    up = -dk * W - k * dW
    ut = dk + c * c * up
    return np.array([up.sum(), ut.sum()])


def calibrate(q, a, k, clock, where=0.5, mat=None):
    """Determine the three paraxial responses once. α prices diag(1,-1),
    β the upper-right entry, -γ the lower-left entry.
    """
    if mat is None:
        mat = int(qc.catalogue[np.argmax(qc.G[qc.catalogue, 1])])
    C = insert(q, k, where, mat)
    b0, (H, gamma, unit) = calibrated(C, a, clock)
    scale = host(C.slot, a["level"], len(C.x)).S[-3]
    z, t, n, m, L, r = vectors(C, scale)
    assert abs(unit / r - 1.0) < 2.0e-12
    stock = np.ones(3) if k % 2 else qc.G[mat]
    vals = []
    for diff in (0.0, 2.0, -2.0, 0.5, -0.5, 0.15, -0.15):
        c = (b0 + diff) * unit
        try:
            tr = direct(C, a, scale, c, clock)
            raw = point(H, c, stock)
        except Bad:
            continue
        K = (m - n) * c
        vals.append((-K / m, 1.0 / m - 1.0 / n, tr[1] - raw[1] - gamma * K * K / m))
        if len(vals) == 2:
            break
    if len(vals) < 2:
        raise Bad("not enough calibration probes")
    vals = np.array(vals)
    alpha, beta = np.linalg.solve(vals[:, :2], vals[:, 2])
    return dict(H=H, alpha=alpha, beta=beta, gamma=gamma, n=n, scale=scale, length=L, where=where, k=k)


def translate(info, where):
    """Coadjoint transport through the original homogeneous interval."""
    dz = info["length"] * (where - info["where"])
    a, b, g = info["alpha"], info["beta"], info["gamma"]
    u = dz / info["n"]
    h = info["H"].copy()
    s = h[:, 4:6] / h[:, 6:7]
    x = h[:, 7:9]
    h[:, 2:4] += dz * s
    h[:, 9:11] -= (dz / h[:, 6:7]) * (x + s * (s * x).sum(1)[:, None])
    return h, a + 2.0 * b * u, b, g + a * u + b * u * u


def prices(info, where, c, glass):
    c = np.atleast_1d(c)
    spec = np.asarray(glass, float).reshape(-1, 3)
    h, a, b, g = translate(info, where)
    n = info["n"]
    m = spec[:, 1]
    K = (m - n) * c[:, None]
    gp, valid = price(h, c, spec, g)
    gt = thick(h, c, spec) + (b * (1.0 / m - 1.0 / n) - a * K / m + g * K * K / m)
    return gp, gt, valid


def check(tag="r5ast_spcPressure"):
    a = read("r5ast_spc7A")["trials"][0]["anchor"]
    q = Five.load(a["q"])
    thickness_kernel()
    clock = Clock(80.0)
    rows = []
    for k in (4, 6, 2, 8, 10, 1, 3, 5, 7, 9, 11):
        try:
            info = calibrate(q, a, k, clock)
        except Bad as e:
            print("skip", k, e)
            continue
        errors = []
        exact = []
        examples = []
        for w in (0.08, 0.5, 0.94):
            seq = qc.catalogue[::349] if not k % 2 else [q.ids[k // 2]]
            stock = qc.G[seq] if not k % 2 else np.ones((1, 3))
            c0 = np.arange(-7, 8) * 0.013
            gp, gt, valid = prices(info, w, c0, stock)
            if not k % 2:
                ap, at, _ = prices(info, w, c0, qc.G[qc.catalogue])
                differences = np.stack((ap[:, ::349] - gp, at[:, ::349] - gt))
                exact.append(np.nanmax(abs(differences), axis=(1, 2)))
            for j, mat in enumerate(seq):
                C = insert(q, k, w, mat)
                for i, c in enumerate(c0):
                    pred = np.array([gp[i, j], gt[i, j]])
                    if not np.isfinite(pred).all() or valid[i] <= 0:
                        continue
                    try:
                        target = direct(C, a, info["scale"], c, clock)
                    except Bad:
                        continue
                    diff = abs(pred - target)
                    rel = diff / np.maximum([100.0, 1.0], abs(target))
                    errors.append(np.r_[diff, rel])
                    if w != 0.5 and j == 0 and abs(c) < 0.01:
                        examples.append(dict(w=w, c=c, mat=int(mat), actual=target, pred=pred))
        if errors:
            idx = np.argmax(np.max(np.array(errors)[:, 2:], axis=1))
            row = dict(
                k=k,
                n=len(errors),
                peak=np.max(errors, axis=0),
                worst=errors[idx],
                spectral=np.max(exact, axis=0) if exact else None,
                info={key: v for key, v in info.items() if key != "H"},
                examples=examples,
            )
            print(k, len(errors), info["length"], row["peak"], row["spectral"], flush=True)
            rows.append(row)
            write(tag, dict(clock=clock.report(), rows=rows))
    assert len(rows) >= 8
    print("max", np.max([r["peak"] for r in rows], axis=0))


if __name__ == "__main__":
    check(*sys.argv[1:])
