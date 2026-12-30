"""Relax every outer optical restriction while continuing through K=0.

The physical entrance pupil, d-line focal length, fixed catalogue,
overall scoring plane and real apertures are still traced as before.
Profiles compare control, signed inner power, thickness exchange and
joint steering. Every direction uses identical iteration caps.
"""

from pathlib import Path
import numpy as np, sys, json, time
from r5ast_module import Module, qc, save, lens, assess, desc
from r5ast_inc import lens_cached
from r5ast_trials import digest, basis, atomic, prescription
from r5ast_continue import release
from r5ast_support import mechanics
from q4_tune import dual

labels = ["control", "K", "fold", "K-fold", "K-X", "K-Y"]


def response(f):
    s = f.S
    D = f.T[1:26, 1:45].T
    n, m = s[34], s[37]
    p, q, g = (1.0 - n) * s[7], (m - 1.0) * s[8], s[19]
    K = p + q - g * p * q
    u = 0.5 * np.log((s[20] * n * (m - 1.0)) / (s[18] * m * (n - 1.0)))
    if s[18] <= 0.0 or s[20] <= 0.0:
        raise ValueError("negative centre thickness")
    dk = (1.0 - q * g) * (1.0 - n) * D[7] + (1.0 - g * p) * (m - 1.0) * D[8] - p * q * D[19]
    du = 0.5 * (D[20] / s[20] - D[18] / s[18])
    z = np.array([K, u, s[6] - s[7], s[8] - s[9]])
    dz = np.stack([dk, du, D[6] - D[7], D[8] - D[9]])
    return z, dz


def check(tag="r5ast_free_test"):
    b = Module()
    x = b.x.copy()
    fn = lens(5)
    rng = np.random.default_rng(5712)
    D = basis(False)
    assert fn(x, 26, 5) is not None
    q, J = response(fn)
    rows = []
    for v in rng.normal(size=(12, len(D))):
        v /= np.linalg.norm(v)
        h = 1.0e-5
        y = x.copy()
        y[D] += h * v
        assert fn(y, 1, 5) is not None
        o = response(fn)[0]
        y[D] -= 2.0 * h * v
        assert fn(y, 1, 5) is not None
        rows.append(abs((o - response(fn)[0]) / (2.0 * h) - J[:, D] @ v))
    err = np.max(rows, axis=0)
    assert np.max(err) < 1.0e-7
    save(tag, dict(seed=5712, values=q.tolist(), err=err.tolist()))
    print("power", q, err, flush=True)


def guide(fn, x, goal, weight, w=35.0, steps=40, reg=5.0e-5):
    geom = basis(False)
    scale = qc.metric[geom] ** 2
    y = x.copy()
    accept = 0
    for step in range(steps + 1):
        d = fn(y, 26, 5)
        if d is None:
            raise ValueError("invalid geometry")
        res, sl = d
        val, mat = response(fn)
        r = np.r_[res[0], weight * (val - goal)]
        g = sl[0].copy()
        h = np.minimum(g, 0.0)
        before = r @ r + (w * w) * (h @ h)
        if step == steps:
            rms = np.linalg.norm(res[0].reshape(5, -1)[:, :-1])
            return y, dict(
                measured=val.tolist(),
                target=goal.tolist(),
                weights=weight.tolist(),
                rms=float(rms),
                merit=float(np.sqrt(before)),
                min_slack=float(min(g)),
                gap=float(fn.S[19]),
                accept=accept,
                steps=steps,
                contacts=np.flatnonzero(g < 2.0e-5).tolist(),
            )
        J = np.column_stack([res[1 + geom], mat[:, geom].T * weight])
        C = sl[1 + geom]
        A = J @ J.T + np.diag(reg * scale)
        V = np.linalg.solve(A, np.column_stack([-J @ r, C]))
        M = C.T @ V
        eta = dual(np.ascontiguousarray(M[:, 1:]), np.ascontiguousarray(g + M[:, 0]), 1.0 / w**2)
        t = y.copy()
        t[geom] += V[:, 0] + V[:, 1:] @ eta
        cand = fn(t, 1, 5)
        after = np.inf
        if cand is not None:
            try:
                a = cand[0][0]
                c = np.minimum(cand[1][0], 0.0)
                f = weight * (response(fn)[0] - goal)
                after = a @ a + (w * w) * (c @ c) + f @ f
            except ValueError:
                pass
        if after < before:
            y = t
            accept += 1
        reg = float(np.clip(reg * (0.40 if after < before else 6.0), 1.0e-10, 1.0e7))


def path(root, slot, mode):
    f = lens_cached(7, False, slot)
    if f(root, 26, 5) is None:
        raise ValueError("root")
    begin = response(f)[0]
    mask = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ]
    )[mode]
    y = root.copy()
    steps = []
    states = []
    for i, phase in enumerate([0.2, 0.44, 0.68, 0.87, 1.0, 1.20]):
        desired = begin.copy()
        desired[0] = begin[0] * (1.0 - phase)
        desired[1] = begin[1] * (1.0 - (2.0 if mode == 2 else 1.0) * phase)
        weights = mask * np.array([500.0, 8.0, 460.0, 460.0])
        if i >= 4:
            weights *= 2.0
        y, info = guide(f, y, desired, weights, steps=36)
        post = y.copy()
        if i in (4, 5):
            free = release(y, False, slot)
            if free is not None:
                post, t = free
                info["release"] = t
        steps.append(info)
        states.append(np.stack([y, post]))
    return dict(method=labels[mode], start=begin.tolist(), steps=steps), np.stack(states)


def run(tag="r5ast_free", src="r5ast_full"):
    t = time.monotonic()
    initial = np.load("models/" + src + ".npz")
    B = Module()
    folder = Path("runs/" + tag + "_parts")
    folder.mkdir(exist_ok=True)
    sign = digest(["r5ast_free.py", "r5ast_continue.py", "r5ast_trials.py", "models/" + src + ".npz"])
    results = []
    vals = []
    coords = []
    ids = []
    for slot, j in [(11, 0), (11, 4), (12, 0), (10, 0)]:
        x = initial["x"][1, j]
        p = release(x, False, slot)
        if p is None:
            continue
        root, start = p
        for mode, name in enumerate(labels):
            file = folder / ("%d_%d_%d.npz" % (slot, j, mode))
            if not file.exists():
                try:
                    row, z = path(root, slot, mode)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as err:
                    row = dict(method=name, error=str(err))
                    z = np.zeros((0, 2, 43))
                atomic(file, sig=sign, x=z, log=json.dumps(row))
            with np.load(file) as d:
                assert str(d["sig"]) == sign
                y = d["x"]
                data = json.loads(str(d["log"]))
            if not len(y):
                continue
            r = dict(slot=slot, source=j, glass=desc(initial["I"][j]), initial=start, **data)
            fraction = data["steps"][4]
            print(
                "free",
                slot,
                j,
                name,
                fraction["measured"][:2],
                fraction["rms"],
                fraction.get("release", {}).get("rms_um"),
                time.monotonic() - t,
                flush=True,
            )
            for k, rec in enumerate(data["steps"]):
                if "release" in rec:
                    vals.append((rec["release"]["merit_um"], len(results), k))
            coords.append(y)
            results.append(r)
            ids.append(initial["I"][j])
    candidates = [i for i, r in enumerate(results) if r["method"] in ["K", "K-X", "K-Y", "K-fold"]]
    if candidates:
        i = min(candidates, key=lambda i: results[i]["steps"][4]["merit"])
        rec = results[i]
        y = coords[i][4, 0]
        mask = {
            "K": [1.0, 0.0, 0.0, 0.0],
            "K-X": [1.0, 0.0, 1.0, 0.0],
            "K-Y": [1.0, 0.0, 0.0, 1.0],
            "K-fold": [1.0, 1.0, 0.0, 0.0],
        }[rec["method"]]
        for k, w, h, n in ((13, 300.0, 2500.0, 54), (14, 1900.0, 9000.0, 35)):
            f = lens(k, False, rec["slot"])
            f.cfg[2:4] = 3.0e-6
            f.cfg[5] = 2.0e-6
            y, meta = guide(
                f,
                y,
                np.array(rec["steps"][4]["target"]),
                np.array([h, h * 0.03, h * 0.75, h * 0.75]) * mask,
                w,
                n,
                1.0e-5,
            )
        try:
            rep = prescription(B, y, False, rec["slot"])
            rec.update(
                at_zero_target=dict(
                    guide=meta,
                    independent=assess(rep),
                    dense=assess(rep, 32, 128),
                    mechanics=mechanics(rep),
                )
            )
            print("promoted", i, meta["measured"], rec["at_zero_target"]["dense"]["score"], flush=True)
        except (ValueError, AssertionError) as exc:
            rec.update(check_failure=str(exc))
        atomic("models/" + tag + "_nearzero.npz", x=y, I=ids[i], idx=i)
    if vals:
        vals.sort()
        merit, i, k = vals[0]
        try:
            r = results[i]
            rep = prescription(B, coords[i][k, 1], False, r["slot"])
            r["released_best"] = assess(rep)
            print("release", merit, r["released_best"]["score"], flush=True)
        except ValueError:
            pass
    atomic("models/" + tag + ".npz", x=coords, I=ids, release=vals)
    save(tag, dict(sig=sign, src=src, rows=results, elapsed=time.monotonic() - t))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
