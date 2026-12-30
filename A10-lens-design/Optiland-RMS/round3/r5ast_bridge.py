"""Exchange physical air and cement branches, retaining the full d module
and all Petzval contributions of both elements in the proposal only.
"""

import numpy as np, time, sys
from pathlib import Path
from r5ast_fold import Split
from r5ast_module import Module, save, assess, desc, lens
from r5ast_trials import digest, atomic, lm_fixed, basis, prescription
from r5ast_inc import lens_cached
from r5ast_flux import fc
from r5ast_support import mechanics

names = ["same", "air-compact", "air-fold", "air-partner", "air-wide", "bond-plus", "bond-minus"]


def seed(mx, cement, j):
    r = mx.r
    if j == 0:
        return mx.x.copy(), cement
    if j == 1:
        return mx.make(0.01, r.u), False
    if j == 2:
        return mx.make(0.09, 0.0), False
    if j == 3:
        return mx.make(0.09, -r.u), False
    if j == 4:
        return mx.make(0.52, 0.5 * r.u), False
    if j in (5, 6):
        return mx.make(0.0, (1 if j == 5 else -1) * r.inverse(0.0, 0.0), True), True
    raise KeyError(j)


def optimize(y, cement, slot):
    metrics = []
    for lev, n, w, reg in ((5, 27, 2.0, 0.00065), (7, 35, 22.0, 0.00009)):
        f = lens_cached(lev, cement, slot)
        y, q = lm_fixed(f, y, basis(cement), n, w, reg)
        if not np.isfinite(q).all():
            raise ValueError("nonfinite")
        metrics.append(q)
    # Retrace only. Unfiltered status is a proxy with explicit slack.
    f = lens_cached(13, cement, slot)
    r = f(y, 1, 5)
    if r is None:
        raise ValueError("nonphysical")
    J = fc(f, deriv=False)
    h = np.linalg.norm(np.minimum(r[1][0], 0.0)) * 22.0
    m = np.linalg.norm(r[0][0])
    u = np.linalg.norm(r[0][0].reshape(5, -1)[:, :-1])
    return y, np.array(
        [np.hypot(m, h), u, r[1][0].min(), J[-1, 0], metrics[0][3], metrics[0][4], metrics[1][4]]
    )


def run(tag="r5ast_bridge", src="r5ast_walk", which="3"):
    a = np.load("models/" + src + ".npz")
    sign = digest(
        [
            "r5ast_fold.py",
            "r5ast_bridge.py",
            "r5ast_trials.py",
            "r5ast_flux.cpp",
            "models/" + src + ".npz",
        ]
    )
    t = time.monotonic()
    fd = Path("runs/" + tag + "_parts")
    fd.mkdir(exist_ok=True)
    rows = []
    X = []
    I = []
    V = []
    Y = []
    order = []
    glue = []
    for i, (n, arm, mid, slot, cement) in enumerate(a["order"]):
        x = a["x"][i, int(which), 0]
        try:
            mx = Split(x, cement)
        except ValueError:
            continue
        p = fd / ("row_%04d.npz" % i)
        if not p.exists():
            z = []
            v = []
            g = []
            y = []
            for j in range(len(names)):
                c = False
                s1 = x.copy()
                try:
                    s1, c = seed(mx, bool(cement), j)
                    if np.max(abs(s1[:12])) > 75.0:
                        raise ValueError("too far")
                    s, obs = optimize(s1, c, int(slot))
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    s = x.copy()
                    obs = np.full(7, np.inf)
                g.append(c)
                v.append(obs)
                z.append(s)
                y.append(s1)
            atomic(p, sig=sign, x=z, c=g, v=v, y=y)
        with np.load(p) as d:
            assert str(d["sig"]) == sign
            X.append(d["x"])
            Y.append(d["y"])
            V.append(d["v"])
            glue.append(d["c"])
        I.append(a["I"][i])
        order.append((i, n, arm, mid, slot, cement))
        if not i % 12:
            print("bridge", i, np.stack(V)[:, :, 0].min(0), time.monotonic() - t, flush=True)
    X = np.stack(X)
    Y = np.stack(Y)
    V = np.stack(V)
    glue = np.stack(glue)
    I = np.stack(I)
    atomic("models/" + tag + ".npz", x=X, y=Y, v=V, cement=glue, I=I, order=order, names=names)
    ref = V[:, 0, 0]
    for j, name in enumerate(names):
        ok = np.isfinite(V[:, j, 0])
        common = ok & np.isfinite(ref)
        u = V[common, j, 0] - ref[common]
        idx = np.flatnonzero(ok)[np.argsort(V[ok, j, 0])[:4]]
        rank = [
            dict(
                row=int(i),
                source=list(map(int, order[i])),
                glue=bool(glue[i, j]),
                glass=desc(I[i]),
                proxy=V[i, j].tolist(),
            )
            for i in idx
        ]
        data = dict(
            name=name,
            valid=int(sum(ok)),
            common=int(sum(common)),
            better=int(sum(u < -1.0e-6)),
            worse=int(sum(u > 1.0e-6)),
            lead=rank,
        )
        rows.append(data)
    save(
        tag,
        dict(src=src, stage=which, sig=sign, rows=rows, count=len(order), elapsed=time.monotonic() - t),
    )
    print(
        "bridge summary",
        [(r["valid"], r["lead"][0]["proxy"][0] if r["lead"] else None) for r in rows],
        flush=True,
    )


def refine(tag="r5ast_bridge_end", src="r5ast_bridge"):
    d = np.load("models/" + src + ".npz")
    b = Module()
    x = d["x"]
    v = d["v"]
    g = d["cement"]
    order = d["order"]
    found = []
    X = []
    I = []
    for j, name in enumerate(names):
        used = set()
        for i in np.argsort(v[:, j, 0]):
            if len(used) >= 4 or not np.isfinite(v[i, j, 0]):
                break
            slot, gls = map(int, order[i, -2:])
            cement = bool(g[i, j])
            key = (slot, tuple(d["I"][i]), cement)
            if key in used:
                continue
            u = x[i, j]
            try:
                for k, w, reg, n in [(13, 90.0, 0.000017, 42), (14, 1600.0, 0.000001, 29)]:
                    h = lens(k, cement, slot)
                    h.cfg[2:4] = 2.0e-6
                    h.cfg[5] = 2.0e-6
                    u, r = lm_fixed(h, u, basis(cement), n, w, reg)
                    if not np.isfinite(r).all():
                        raise ValueError("nonfinite")
                rep = prescription(b, u, cement, slot)
                a = assess(rep)
                rec = dict(
                    name=name,
                    idx=int(i),
                    slot=slot,
                    cement=cement,
                    glass=desc(d["I"][i]),
                    score=a["score"],
                    FC=a["blue_red_um"][-1],
                    raw=r.tolist(),
                )
                if not used or a["score"] < b.report["score"]:
                    rec.update(mech=mechanics(rep), dense=assess(rep, 32, 128))
                    print("refined", name, i, a["score"], rec["mech"]["min_sep"], rec["FC"], flush=True)
            except (ValueError, AssertionError, np.linalg.LinAlgError):
                continue
            used.add(key)
            found.append(rec)
            X.append(u)
            I.append(d["I"][i])
    atomic("models/" + tag + ".npz", x=X, I=I)
    save(tag, dict(src=src, rows=found))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
