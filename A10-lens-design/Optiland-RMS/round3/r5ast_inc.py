"""Non-paraxial continuation via signed meridional tangential momentum.
A contact with |n4 sin(i8)|>1 requires direct refraction for the same
incident ray and cap. No evanescent propagation is modelled.
"""

from r5ast_trials import basis, lm_fixed, signature, digest, atomic
from r5ast_module import Module, lens, au, qc, save
import numpy as np, sys
from pathlib import Path
from functools import lru_cache
from q4_tune import dual
import ctypes as ct, subprocess


@lru_cache(None)
def library():
    path = Path("runs/r5ast_inc.so")
    if not path.exists() or path.stat().st_mtime < max(
        Path(k).stat().st_mtime for k in ["r5ast_inc.cpp", "f4_kkt.cpp"]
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
                "r5ast_inc.cpp",
                "-o",
                str(path),
            ],
            check=True,
        )
    f = ct.CDLL(str(path)).incidence
    f.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
    ]
    return f


def incidence(fn, deg, py, wave, derivative=True):
    out = np.empty(30)
    assert fn.S.flags.c_contiguous and fn.T.flags.c_contiguous and fn.T.shape == (44, 45)
    rc = library()(
        fn.S.ctypes.data,
        fn.T.ctypes.data,
        fn.mode - 6,
        float(deg),
        float(py),
        int(wave),
        int(derivative),
        out.ctypes.data,
    )
    if rc or not np.isfinite(out).all():
        raise ValueError("failed incident state %d" % rc)
    return out


def signed_report(report, pupil, angles):
    z = au.System(report)
    assert z.idx < 7
    kappa = z.R[7]
    z.R = z.R[:7]
    z.z = z.z[:8].copy()
    cov = []
    for theta in angles:
        temp = []
        for j in range(3):
            x = z.trace(theta, j, pupil)[0]
            z.z[-1] += 1.0
            v = z.trace(theta, j, pupil)[0] - x
            z.z[-1] -= 1.0
            w = 1.0 / np.sqrt(1.0 + (v * v).sum(axis=0))
            v = v * w
            sig = (w - (v * x).sum(axis=0) / kappa) ** 2 - (x * x).sum(axis=0) / (kappa * kappa)
            J2 = z.n[7, j] ** 2 * (1.0 - sig)
            J = z.n[7, j] * (v[1] + x[1] * w / kappa)
            temp.append(np.stack([J, J2]))
        cov.append(temp)
    return np.array(cov)


def critical(report, nr=16, nt=64, angles=np.arange(15)):
    p, w = au.pupil(nr, nt, True)
    k = signed_report(report, p, angles)[:, :, 1]
    a = np.unravel_index(k.argmax(), k.shape)
    m = report["geometry"]["elements"][4]["refractive_indices_FdC"]
    sl = np.asarray(m)[None, :, None] ** 2 - k
    return dict(
        peak=float(np.sqrt(k[a])),
        critical_count=int((k > 1.0).sum()),
        total=int(k.size),
        min_direct_margin2=float(sl.min()),
        angle=float(angles[a[0]]),
        wave=int(a[1]),
        pupil=p[:, a[2]].tolist(),
    )


def check(tag="r5ast_inc"):
    B = Module()
    p = np.array([[0.0, 0.0], [-1.0, 1.0]])
    rng = np.random.default_rng(27136)
    angles = (0.0, 7.0, 14.0)
    records = []
    for g in [False, True]:
        i = B.ids[3:5]
        y = B.initial(B.L, g, "wedge")
        x = B.seed(i, y)[0]
        rep = B.direct(i, y, g)
        W = signed_report(rep, p, angles)
        ct = critical(rep)
        f = lens(5, g)
        assert f(x, 26, 5) is not None
        rows = []
        ids = []
        for j, deg in enumerate(angles):
            for m in range(3):
                for k, side in enumerate([-1.0, 1.0]):
                    obs = incidence(f, deg, side, m)
                    assert (
                        abs(obs[0] - W[j, m, 0, k]) < 1.0e-9
                        and abs(obs[0] ** 2 - W[j, m, 1, k]) < 1.0e-9
                    )
                    ids.append((float(deg), side, m))
                    rows.append(obs)
        M = np.stack(rows)
        v = rng.normal(size=(9, len(x)))
        v[:, 25:] = 0.0
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        eps = 2.0e-5

        def scan(z):
            assert f(z, 1, 5) is not None
            return np.array([incidence(f, *id, False)[0] for id in ids])

        H = np.stack([(scan(x + eps * e) - scan(x - eps * e)) / (2.0 * eps) for e in v])
        err = float(np.max(abs(H - v[:, :25] @ M[:, 1:26].T)))
        assert err < 1.0e-7, err
        peak = int(np.argmax(abs(M[:, 0])))
        print("critical", g, ct, "slope_err", err, "winner", ids[peak], M[peak, 0], flush=True)
        records.append(
            dict(
                cement=g,
                rows=ids,
                signed=M[:, 0].tolist(),
                peak_meridional=ids[peak],
                err=err,
                full=ct,
                reference=digest(["models/f4n1.report.json"]),
            )
        )
    save(
        tag,
        dict(
            records=records,
            seed=27136,
            ad=signature("control"),
            cpp=digest(["r5ast_inc.cpp", "f4_kkt.cpp"]),
        ),
    )


def steer(fn, x, features, target, wj, w=14.0, steps=40, reg=0.00017):
    geom = basis(True)
    y = x.copy()
    itok = 0
    for t in range(steps + 1):
        z = fn(y, 26, 5)
        if z is None:
            return None
        R, T = z
        h = incidence(fn, *features)
        r0 = R[0].copy()
        g = T[0].copy()
        M = R[1 + geom].copy()
        C = T[1 + geom].copy()
        r = np.r_[r0, wj * (h[0] - target)]
        J = np.column_stack([M, wj * h[1 + geom]])
        old = r @ r + w * w * (np.minimum(g, 0.0) @ np.minimum(g, 0.0))
        if t == steps:
            return y, dict(
                rms=float(np.linalg.norm(r0.reshape(5, -1)[:, :-1])),
                J=float(h[0]),
                target=target,
                active=w,
                weight=wj,
                merit=float(np.sqrt(old)),
                slack=float(min(g)),
                accepted=itok,
                steps=steps,
            )
        A = J @ J.T + np.diag(reg * qc.metric[geom] ** 2)
        v = np.linalg.solve(A, np.column_stack([-J @ r, C]))
        B = C.T @ v
        mu = dual(np.ascontiguousarray(B[:, 1:]), np.ascontiguousarray(B[:, 0] + g), 1.0 / w**2)
        step = v[:, 0] + v[:, 1:] @ mu
        candidate = y.copy()
        candidate[geom] += step
        u = fn(candidate, 1, 5)
        trial = np.inf
        if u is not None:
            try:
                j = incidence(fn, *features, False)
                b = u[0][0]
                s = np.minimum(u[1][0], 0.0)
                trial = b @ b + w * w * (s @ s) + wj * wj * (j[0] - target) ** 2
            except ValueError:
                pass
        if trial < old:
            y = candidate
            itok += 1
        reg = np.clip(reg * (0.38 if trial < old else 6.0), 1.0e-10, 1.0e7)


@lru_cache(15)
def lens_cached(k, glue, slot):
    return lens(k, glue, slot)


def fit_geometry(x, gs, slot, phases):
    y = x.copy()
    for j, (lev, w, it, reg) in enumerate(phases):
        fn = lens_cached(lev, gs, slot)
        y, row = lm_fixed(fn, y, basis(gs), it, w, reg)
        if not np.isfinite(row).all():
            return None
    return y, row


def profile(x, slot, idx=0, count=8, end=1.13, sign=1, detail=False):
    stages = [(5, 2.0, 44, 0.0004), (7, 16.0, 46, 0.00003), (13, 105.0, 30, 0.00001)]
    result = fit_geometry(x, True, slot, stages)
    if result is None:
        return None
    z, record = result
    F = lens_cached(7, True, slot)
    F(z, 26, 5)
    targets = [(f, p, k) for f in (14.0, 0.0, 7.0) for p in (-1.0, 1.0) for k in range(3)]
    j0 = np.array([incidence(F, *t)[0] for t in targets])
    ids = []
    for k in np.argsort(-abs(j0)):
        if targets[k][:2] not in [targets[i][:2] for i in ids]:
            ids.append(k)
    k = ids[idx]
    j = float(j0[k])
    feat = targets[k]
    print("root", slot, feat, j, record[:3], flush=True)
    trace = []
    seeds = []
    anchor = z
    for it, goal in enumerate(np.linspace(j, np.sign(j) * sign * end, count + 1)[1:]):
        target = float(goal)
        try:
            p = steer(F, anchor, feat, target, 18.0, w=22.0, steps=38)
        except (ValueError, np.linalg.LinAlgError):
            break
        if p is None:
            break
        anchor, obs = p
        branch = None
        if it in (1, 3, 5, count - 1) or abs(obs["J"]) >= 0.995:
            out = fit_geometry(anchor, True, slot, [(7, 7.0, 43, 0.00008), (13, 75.0, 39, 0.00001)])
            if out is not None:
                branch, v = out
                if F(branch, 1, 5) is not None:
                    obs["free"] = dict(
                        J=float(incidence(F, *feat, False)[0]), rms=float(v[1]), slack=float(v[2])
                    )
        seeds.append(np.stack((anchor, branch if branch is not None else anchor)))
        trace.append(obs)
        if detail:
            print("step", it, target, obs["J"], obs["rms"], obs["slack"], obs.get("free"), flush=True)
        if obs["rms"] > 2.0 or obs["slack"] < -0.035 or abs(obs["J"] - target) > 0.10:
            break
    return dict(slot=slot, feature=feat, initial=record.tolist(), J=j, path=trace), np.array(seeds)


def run(tag="r5ast_incArcs", key="f4n1"):
    B = Module(key)
    iz = B.ids[3:5]
    y = B.initial(B.L, True)
    x = B.seed(iz, y)[0]
    rows = []
    values = {}
    import json

    folder = Path("runs/" + tag + "_parts")
    folder.mkdir(exist_ok=True)
    stamp = digest(["r5ast_inc.cpp", "r5ast_inc.py", "r5ast_trials.py", "models/" + key + ".json"])
    for slot in (11, 12, 10):
        for idx in (0, 1, 2):
            path = folder / ("%d_%d.npz" % (slot, idx))
            if path.exists():
                with np.load(path) as data:
                    assert str(data["stamp"]) == stamp
                    info = json.loads(str(data["row"]))
                    mat = data["mat"]
            else:
                p = profile(x, slot, idx, detail=slot == 11)
                if p is None:
                    continue
                info, mat = p
                atomic(path, row=json.dumps(info), mat=mat, stamp=stamp)
            values["a" + str(len(rows))] = mat
            rows.append(info)
            save(tag + "_partial", dict(src=key, tests=rows))
            atomic("models/" + tag + ".npz", **values)
    save(tag, dict(src=key, tests=rows, stamp=stamp))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
