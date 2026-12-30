"""Forward-mode exact derivatives of the finite-aperture surface balance.
F/C signs are conventional. Optimizations still use the same sensor.
"""

from functools import lru_cache
from pathlib import Path
import numpy as np, ctypes as ct, subprocess, sys
from r5ast_balance import audit
from r5ast_module import Module, lens, qc, save
from r5ast_trials import digest, basis, prescription


@lru_cache(1)
def kernel():
    path = Path("runs/r5ast_flux.so")
    if not path.exists() or path.stat().st_mtime < max(
        Path(k).stat().st_mtime for k in ("r5ast_flux.cpp", "f4_kkt.cpp")
    ):
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-O3",
                "-march=native",
                "-fno-math-errno",
                "r5ast_flux.cpp",
                "-o",
                str(path),
            ],
            check=True,
        )
    f = ct.CDLL(str(path)).flux
    p, i, d = ct.c_void_p, ct.c_int, ct.c_double
    f.argtypes = [p, p, i, i, d, i, i, p, i, p]
    return f


def value(fn, angle=14.0, wave=0, deriv=True, nodes=None):
    a = np.empty((12, 26 if deriv else 1))
    grid = fn.nodes if nodes is None else nodes
    assert grid.dtype == np.float64 and grid.flags.c_contiguous
    assert fn.S.shape == (47,) and fn.T.shape == (44, 45)
    glue = len(fn.cfg) == 7
    if glue:
        assert fn.cfg[6] == 8
    rc = kernel()(
        fn.S.ctypes.data,
        fn.T.ctypes.data,
        int(fn.mode - 6),
        int(glue),
        angle,
        int(wave),
        len(grid),
        grid.ctypes.data,
        int(deriv),
        a.ctypes.data,
    )
    if rc or not np.isfinite(a).all():
        raise ValueError("Invalid area derivative " + str(rc))
    return a


def fc(fn, angle=14.0, deriv=True, nodes=None):
    return value(fn, angle, 0, deriv, nodes) - value(fn, angle, 2, deriv, nodes)


def jumps(x):
    return np.diff(x, axis=0, prepend=np.zeros_like(x[:1]))


def check(tag="r5ast_flux"):
    from f4_kkt import grid

    b = Module()
    seed = 872973
    rng = np.random.default_rng(seed)
    rows = []
    for cement in (False, True):
        y = b.initial(b.L, cement, "wedge")
        x = b.seed(b.ids[3:5], y)[0]
        f = lens(7, cement)
        assert f(x, 26, 5) is not None
        r = fc(f)
        u = fc(f, nodes=np.ascontiguousarray(grid(16, 64, True)))
        C = basis(cement)
        v = rng.normal(size=(10, len(C)))
        v /= np.linalg.norm(v, axis=1)[:, None]
        eps = 8.0e-5

        def scalar(q):
            assert f(q, 1, 5) is not None
            return fc(f, deriv=False)[:, 0]

        def diff(d):
            q = x.copy()
            q[C] += d * eps
            a = scalar(q)
            q[C] -= 2.0 * d * eps
            return (a - scalar(q)) / (2.0 * eps)

        H = np.stack([diff(h) for h in v])
        raw = r[:, 1 + C] @ v.T
        A = H.T - raw
        rel = np.linalg.norm(A) / np.linalg.norm(raw)
        direct = prescription(b, x, cement, 11)
        record = audit(direct, 16, 64, (14.0,))
        expected = np.array(record["F_C_um"][0])
        if cement:
            expected = np.insert(expected, 8, 0.0)
        err = np.max(abs(expected - jumps(u)[:, 0]))
        print("balance", cement, rel, abs(A).max(), err, "FC", u[-1, 0], flush=True)
        assert err < 2.0e-6 and rel < 1.0e-5, (err, rel)
        rows.append(
            dict(
                cement=cement,
                grid7=r[:, 0].tolist(),
                dense=u[:, 0].tolist(),
                error=float(err),
                absolute=float(abs(A).max()),
                relative=float(rel),
            )
        )
    save(
        tag,
        dict(seed=seed, geometry_only=True, results=rows, cpp=digest(["r5ast_flux.cpp", "f4_kkt.cpp"])),
    )


def modes(fn, x, limit=0.00003, reg=1.0e-6, angle=14.0, node=None):
    data = fn(x, 26, 5)
    if data is None:
        raise ValueError("nonreal ray")
    Y, H = data
    cm = len(fn.cfg) == 7
    geom = basis(cm)
    J = Y[1 + geom]
    weights = H[0] < limit
    W = H[1 + geom][:, weights]
    C = fc(fn, angle, nodes=node)
    Q = jumps(C)
    # Restrict infinitesimal curvature modes to the tangent subspace
    # of the current contacts. Release every contact during continuation.
    _, d, V = np.linalg.svd(W.T, full_matrices=True)
    N = V[(d > 1.0e-9).sum() :].T
    if not N.shape[1]:
        raise ValueError("no available direction")
    L = np.linalg.cholesky(N.T @ (J @ J.T + np.diag(reg * qc.metric[geom] ** 2)) @ N)
    L0 = np.linalg.solve(L, N.T)
    A = Q[:, 1 + geom] @ L0.T
    U, S, VT = np.linalg.svd(A, full_matrices=False)
    M = C[:, 1 + geom] @ L0.T
    relax = np.linalg.norm(M[-1])
    # Amount of each local movement attributable to a mode that keeps
    # the overall F/C difference at 14 degrees unchanged.
    q = M[-1] / max(relax, 1.0e-15)
    K = A - (A @ q)[:, None] * q[None, :]
    U0, S0, V0 = np.linalg.svd(K, full_matrices=False)
    out = dict(
        contact=np.flatnonzero(weights).tolist(),
        nullspace=N.shape[1],
        spec=S.tolist(),
        constant_fc=S0.tolist(),
        initial=C[:, 0].tolist(),
        steer=U.T.tolist(),
        steer_fixed=U0.T.tolist(),
        cumulative=np.linalg.norm(M, axis=1).tolist(),
        gain=float(relax),
        FC_only=(A @ q).tolist(),
        fc_impact=U.sum(0).tolist(),
        tangent=float(np.max(abs(W.T @ N))) if W.size else 0.0,
    )
    return out


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
