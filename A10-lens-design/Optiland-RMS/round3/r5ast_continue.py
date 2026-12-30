"""Continuation of projected finite-ray contributions with active-set changes.
Every branch is released onto a common sensor before it is compared.
Control trajectories run identical iterations with a zero feature weight.
"""

from pathlib import Path
import numpy as np, sys, time, json
from r5ast_flux import fc, jumps, modes
from r5ast_module import qc, save, desc, Module, assess
from r5ast_trials import basis, atomic, digest, prescription
from r5ast_inc import lens_cached, fit_geometry
from q4_tune import dual


def profile_step(f, x, e, target, wj, w=25.0, steps=30, reg=0.00008):
    cols = basis(len(f.cfg) == 7)
    scale = qc.metric[cols] ** 2
    y = x.copy()
    take = 0
    for it in range(steps + 1):
        a = f(y, 26, 5)
        if a is None:
            raise ValueError("current invalid")
        P, S = a
        t = fc(f)
        h = e @ jumps(t)
        r = np.r_[P[0], wj * (h[0] - target)]
        J = np.column_stack((P[1 + cols], wj * h[1 + cols]))
        g = S[0].copy()
        C = S[1 + cols].copy()
        old = r @ r + w * w * np.minimum(0.0, g) @ np.minimum(0.0, g)
        if it == steps:
            score = float(np.linalg.norm(P[0].reshape(5, -1)[:, :-1]))
            return y, dict(
                target=float(target),
                reg=float(reg),
                rms_um=score,
                merit_um=float(np.sqrt(old)),
                slack=float(g.min()),
                accepted=take,
                steps=steps,
                FC=float(t[-1, 0]),
                value=float(h[0]),
                jump=jumps(t)[:, 0].tolist(),
                contact=np.flatnonzero(g < 2.0e-5).tolist(),
            )
        M = J @ J.T + np.diag(reg * scale)
        V = np.linalg.solve(M, np.column_stack([-J @ r, C]))
        B = C.T @ V
        lag = dual(np.ascontiguousarray(B[:, 1:]), np.ascontiguousarray(g + B[:, 0]), 1.0 / w**2)
        step = V[:, 0] + V[:, 1:] @ lag
        trial = y.copy()
        trial[cols] += step
        z = f(trial, 1, 5)
        new = np.inf
        if z is not None:
            try:
                v = fc(f, deriv=False)
                feature = e @ jumps(v)[:, 0]
                a = z[0][0]
                c = np.minimum(z[1][0], 0.0)
                new = a @ a + (wj * (feature - target)) ** 2 + w * w * (c @ c)
            except ValueError:
                pass
        if new < old:
            y = trial
            take += 1
        reg = float(np.clip(reg * (0.4 if new < old else 6.0), 2.0e-10, 1.0e6))


def controls(mode):
    U = np.array(mode["steer"])
    S = np.array(mode["spec"])
    A = (U.T * S[None, :]) @ U

    def gain(e):
        return np.linalg.norm(A @ e)

    for i in (0, 1):
        e = U[i].copy()
        if e.sum() > 0:
            e = -e
        for side in [1, -1]:
            yield ("soft%d" % i) + ("+" if side == 1 else "-"), e * side, gain(e)
    # Direct losses and front/stop exchanges, each normalized by its
    # local inverse-metric response. The final branch forces A_F=A_C.
    p = np.ones(12)
    yield "front", -np.r_[np.ones(3), np.zeros(9)], mode["cumulative"][2]
    yield "stop", -np.r_[np.ones(6), np.zeros(6)], mode["cumulative"][5]
    yield "F-C", -p, mode["gain"]
    yield "control", p, 0.0


def plan(mode, name, e, sigma):
    Q = np.diff(np.r_[0.0, mode["initial"]])
    z0 = float(e @ Q)
    x = np.array([0.03, 0.08, 0.16, 0.30])
    if name == "F-C":
        z = z0 * (1.0 - np.array([0.25, 0.50, 0.78, 1.0]))
        rate = 3.0 / max(sigma, 1.0e-5)
    elif name == "control":
        z = z0 + 0.0 * x
        rate = 0.0
    else:
        z = z0 + x * sigma
        rate = 3.0 / max(sigma, 1.0e-5)
    return z0, z, rate


def release(x, cement, slot):
    # Equal caps across arms, separate from the primary experiment.
    ans = fit_geometry(x, cement, slot, [(7, 12.0, 39, 0.00008), (13, 130.0, 25, 0.000006)])
    if ans is None:
        return None
    y, val = ans
    f = lens_cached(13, cement, slot)
    if f(y, 1, 5) is None:
        return None
    t = fc(f, deriv=False)
    return y, dict(
        rms_um=float(val[1]),
        merit_um=float(val[0]),
        slack=float(val[2]),
        FC=float(t[-1, 0]),
        contact=np.flatnonzero(f.slack[0] < 2.0e-5).tolist(),
    )


def walk(x, slot, cement, mode, name, e, sigma):
    f = lens_cached(7, cement, slot)
    z0, z, rate = plan(mode, name, e, sigma)
    t = x.copy()
    values = []
    trial = []
    for i, target in enumerate(z):
        t, details = profile_step(f, t, e, target, rate)
        pair = t.copy()
        if i == len(z) - 1 or i == 1:
            ans = release(t, cement, slot)
            if ans is not None:
                pair, details["free"] = ans
        trial.append(np.stack([t, pair]))
        values.append(details)
    return np.stack(trial), dict(method=name, initial=z0, gain=float(sigma), wj=float(rate), path=values)


def scan(tag="r5ast_walk", src="r5ast_full", slots="11,12,10", skip_second="0"):
    data = np.load("models/" + src + ".npz")
    base = Module()
    t0 = time.monotonic()
    starts = []
    for s in map(int, slots.split(",")):
        for g in (False, True):
            best_glue = int(np.argmin(data["scores"][-1, 4, :, 0]))
            assert data["arms"][1] == "air-ABCD" and data["arms"][4] == "cement-ABCD"
            for i in [0] if int(skip_second) else sorted({0, best_glue}):
                starts.append((s, g, i))
    fd = Path("runs/" + tag + "_parts")
    fd.mkdir(exist_ok=True)
    stamp = digest(
        [
            "r5ast_continue.py",
            "r5ast_flux.py",
            "r5ast_flux.cpp",
            "r5ast_trials.py",
            "models/" + src + ".npz",
        ]
    )
    out = []
    rows = []
    mat = []
    order = []
    for n, (slot, cement, i) in enumerate(starts):
        x0 = data["x"][4 if cement else 1, i].copy()
        gls = data["I"][i]
        # Each physical stop gets its own released optimum before
        # differentiating the modal chart.
        q = release(x0, cement, slot)
        if q is None:
            continue
        root, info = q
        F = lens_cached(7, cement, slot)
        try:
            mode = modes(F, root)
        except (ValueError, np.linalg.LinAlgError):
            continue
        obs = dict(start=i, slot=slot, cement=cement, glass=desc(gls), root=info, metric=mode, rows=[])
        print("root", n, slot, cement, i, info, mode["spec"][:2], mode["gain"], flush=True)
        for j, (name, e, s) in enumerate(controls(mode)):
            p = fd / ("%03d_%02d.npz" % (n, j))
            if not p.exists():
                try:
                    a, d = walk(root, slot, cement, mode, name, e, s)
                except (ValueError, np.linalg.LinAlgError, ArithmeticError) as exc:
                    a = np.zeros((0, 2, 43))
                    d = dict(method=name, error=str(exc))
                atomic(p, sig=stamp, x=a, report=json.dumps(d))
            with np.load(p) as q:
                assert str(q["sig"]) == stamp
                a = q["x"]
                d = json.loads(str(q["report"]))
            obs["rows"].append(d)
            if len(a):
                index = len(mat)
                mat.append(a)
                rows.append(gls)
                order.append((n, j, i, slot, int(cement)))
                for k, pair in enumerate(d["path"]):
                    if "free" in pair:
                        score = pair["free"]["merit_um"]
                        out.append((score, index, k))
        save(tag + "_root%03d" % n, obs)
        print("exit", n, len(obs["rows"]), min(out) if out else None, time.monotonic() - t0, flush=True)
    if not mat:
        save(tag, dict(src=src, sig=stamp, starts=starts, valid=0))
        return
    out.sort()
    atomic("models/" + tag + ".npz", x=mat, I=rows, order=order, free=out)
    leaders = []
    seen = set()
    for score, i, k in out:
        n, j, row, slot, g = order[i]
        if n in seen:
            continue
        seen.add(n)
        x = mat[i][k, 1]
        try:
            check = assess(prescription(base, x, g, slot))
            leaders.append(
                dict(
                    score=float(score),
                    mode=n,
                    control=j,
                    stage=k,
                    idx=i,
                    slot=slot,
                    cement=bool(g),
                    direct=check,
                )
            )
            print(n, score, check["score"], check["blue_red_um"][-1], flush=True)
        except ValueError:
            pass
    save(
        tag,
        dict(
            src=src,
            sig=stamp,
            starts=starts,
            valid=len(mat),
            rows=len(out),
            best=leaders,
            elapsed=time.monotonic() - t0,
        ),
    )


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
