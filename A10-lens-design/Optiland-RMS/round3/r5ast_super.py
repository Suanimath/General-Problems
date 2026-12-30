"""Screen direct-contact branches needing glass-to-glass refraction.
The air continuation diagnostic fixes one witness only. A strict positive
margin is checked independently on the actual final ray bundle.
"""

from r5ast_chart import analytic, intervals, pet, refpet, peak, control
from r5ast_module import Module, G, desc, save, fields, assess, qc
from r5ast_screen import Screen, Project
from r5ast_trials import prescription, atomic, digest
import numpy as np, json, time, sys
from pathlib import Path
from r5ast_inc import critical, incidence, steer, lens_cached, fit_geometry


def scan(B, project, I, resolution=28):
    rho0, s0 = analytic(B)
    # Parameterize by A of the interior transfer matrix.
    samples = np.linspace(1.12, 1.76, resolution)
    L = G[I]
    r = np.column_stack(
        [np.broadcast_to(samples, (len(I), len(samples))), L[:, 0, 1], np.full(len(I), rho0)]
    )
    idx = np.repeat(np.arange(len(I)), r.shape[1])
    rho = r.ravel()
    D, A, abc, R = intervals(B, L[idx], rho)
    P, Q = pet(B, L[idx], rho)
    petmatch = (refpet(B) - P) / Q
    lo, hi = D.T
    w0, w1 = A.T
    valid = np.isfinite(lo + hi) & (hi > lo) & (hi < 1.0e4)
    overlap = w0 < w1
    # Intersections with an open supercritical interval on either side.
    a = np.where(overlap, w1, lo)
    b = np.where(overlap, w0, hi)
    allseeds = []
    for j, (l, u) in enumerate([(a, hi), (lo, b)]):
        good = valid & (u > l)
        if j:
            good &= overlap
        left = np.where(good, l, 0.0)
        right = np.where(good, u, 0.0)
        w = right - left
        for d in (0.004, 0.12, 0.38) if j == 0 else (0.996, 0.88):
            g = left + d * w
            allseeds.append((np.flatnonzero(good), g[good]))
        match = np.clip(petmatch, left + 0.01 * w, right - 0.01 * w)
        use = good & np.isfinite(match)
        allseeds.append((np.flatnonzero(use), match[use]))
    if not any(len(p) for p, q in allseeds):
        return np.empty((0, 15))
    J, S = map(np.concatenate, zip(*allseeds))
    H = peak([a[J] for a in abc], S)
    keep = H > 1.0 + 1.0e-6
    J = J[keep]
    S = S[keep]
    H = H[keep]
    out = []
    for start in range(0, len(J), 350):
        sl = slice(start, start + 350)
        u = J[sl]
        s = S[sl]
        group = idx[u]
        g = L[group]
        y = control(B, g, rho[u], s)
        v, b, f, a, dom = B.real(g, y, True)
        merit, tr = project.solve(v, b)
        raw = np.linalg.norm(v, axis=1)
        bad = np.linalg.norm(np.minimum(b, 0.0), axis=1)
        distance = np.linalg.norm(tr * qc.metric, axis=1)
        total = np.sqrt(
            np.maximum(0.0, merit) + (0.01 * raw) ** 2 + (0.15 * bad) ** 2 + (0.0003 * distance) ** 2
        )
        valid = np.isfinite(total) & (dom > 1.0e-6) & (bad < 4.0)
        wP = P[u] + Q[u] * s - refpet(B)
        records = np.column_stack(
            [group, rho[u], s, total, raw, bad, H[sl], wP, dom, distance, a[:, -1, 0] - a[:, -1, 2], y]
        )
        out.append(records[valid])
    return np.vstack(out) if out else np.empty((0, 15))


def pool(tag="r5ast_super", source="r5ast_panel", count="64"):
    B = Screen(level=5)
    t = time.monotonic()
    J = Project(B, True)
    if source == "base":
        I = B.ids[3:5][None]
    else:
        I = np.load("models/" + source + ".npz")["I"][: int(count), 3:5]
    parts = []
    for lo in range(0, len(I), 20):
        with np.errstate(all="ignore"):
            u = scan(B, J, I[lo : lo + 20])
        if len(u):
            u[:, 0] += lo
            parts.append(u)
        print(tag, lo, len(u), time.monotonic() - t, flush=True)
    allrows = np.vstack(parts) if parts else np.empty((0, 15))
    selected = []
    for j in range(len(I)):
        r = allrows[allrows[:, 0] == j]
        if not len(r):
            continue
        m = r[:, 3]
        best = r[m.argmin()]
        selected.append(best)
    info = dict(
        source=source,
        total=len(I),
        selected=len(selected),
        direct=len(allrows),
        elapsed=time.monotonic() - t,
        columns=[
            "pair",
            "rho",
            "s",
            "criterion",
            "raw",
            "deficit",
            "J",
            "Petzval_change",
            "domain",
            "travel",
            "split14",
            "k",
            "curvature",
            "delta",
            "gap",
        ],
    )
    if len(selected):
        best = np.stack(selected)
        ids = I[best[:, 0].astype(int)]
        X, U = B.seed(ids, best[:, 11:])
        order = np.argsort(best[:, 3])
        info.update(
            leader=best[order[0]].tolist(),
            materials=desc(ids[order[0]]),
            median=np.median(best, axis=0).tolist(),
            minimum_deficit=float(min(allrows[:, 5])),
            feasible_hint=int(sum(allrows[:, 5] < 1.0e-7)),
        )
        atomic(
            "models/" + tag + ".npz",
            x=X[order],
            I=U[order],
            summary=best[order],
            records=allrows,
            source=source,
        )
    save(tag, info)
    print("complete", info, flush=True)


def search(src="r5ast_super", tag="r5ast_follow", count="35"):
    if json.loads(Path("runs/" + src + ".json").read_bytes())["selected"] == 0:
        save(tag, dict(src=src, rows=[], reason="No survivors in finite-ray gate"))
        return
    a = np.load("models/" + src + ".npz")
    B = Module()
    results = []
    t = time.monotonic()
    X = []
    ids = []
    rates = []
    slot = 11
    fn = lens_cached(7, True, slot)
    folder = Path("runs/" + tag + "_blocks")
    folder.mkdir(exist_ok=True)
    sign = digest(
        ["models/" + src + ".npz", "r5ast_inc.cpp", "r5ast_inc.py", "r5ast_trials.py", "r5ast_super.py"]
    )
    for j, x in enumerate(a["x"][: int(count)]):
        fp = folder / ("%04d.npz" % j)
        if fp.exists():
            with np.load(fp) as p:
                assert str(p["sig"]) == sign
                r = json.loads(str(p["row"]))
                y = p["data"]
        else:
            if fn(x, 1, 5) is None:
                continue
            u = a["I"][j]
            rays = [(f, p, k) for f in fields for p in (-1.0, 1.0) for k in range(3)]
            w = np.array([incidence(fn, *t, False)[0] for t in rays])
            i = int(np.argmax(abs(w)))
            feature = rays[i]
            goals = [1.012, 1.001]
            z = x.copy()
            r = dict(idx=j, glass=desc(u), feature=feature, initial=float(w[i]), phases=[])
            stages = []
            for l, fact in enumerate(goals):
                f = lens_cached(7 + 6 * l, True, slot)
                p = steer(
                    f,
                    z,
                    feature,
                    float(np.sign(w[i]) * fact),
                    50.0 + 250.0 * l,
                    w=12.0 + 130.0 * l,
                    steps=56,
                )
                if p is None:
                    break
                z, info = p
                stages.append(z)
                r["phases"].append(info)
            if len(stages) < 2:
                continue
            out = fit_geometry(z, True, slot, [(7, 6.0, 49, 0.00009), (13, 80.0, 33, 0.00001)])
            if out is None:
                continue
            y0, st = out
            stages.append(y0)
            if fn(y0, 1, 5) is None:
                continue
            r["release"] = dict(
                J=float(incidence(fn, *feature, False)[0]), rms=float(st[1]), slack=float(st[2])
            )
            y = np.stack(stages)
            atomic(fp, sig=sign, row=json.dumps(r), data=y)
        X.append(y)
        ids.append(a["I"][j])
        results.append(r)
        rates.append([r["phases"][-1]["rms"], r["release"]["rms"]])
        if j % 5 == 0:
            print("follow", j, r["phases"][-1], r["release"], time.monotonic() - t, flush=True)
    if len(X):
        X = np.stack(X)
        ids = np.stack(ids)
        rates = np.stack(rates)
        atomic("models/" + tag + ".npz", x=X, I=ids, cost=rates, src=src)
        for l in range(2):
            j = int(np.argmin(rates[:, l]))
            z = X[j, l + 1]
            try:
                rep = prescription(B, z, True, slot)
                check = critical(rep)
                info = assess(rep)
                results[j]["direct" + str(l)] = dict(critical=check, diag=info)
                print("leader", l, info["score"], check, flush=True)
            except ValueError:
                pass
    save(tag, dict(src=src, rows=results, elapsed=time.monotonic() - t, digest=sign))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
