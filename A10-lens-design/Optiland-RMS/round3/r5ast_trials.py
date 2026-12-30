"""A paired comparison of ABCD, finite rays and ordinary glass swaps.
All downstream fits retain one common image plane. The initial scan
screens a restricted high-index rear group, not all admissible systems.
"""

from r5ast_screen import Screen, Project
from r5ast_module import Module, lens, fit, system_matrix, G, h, qc, catalogue, desc, assess, save
import numpy as np, time, hashlib, sys, json, copy
from pathlib import Path
from q4_tune import dual


def atomic(path, **kw):
    q = Path(path)
    temp = q.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **kw)
    temp.replace(q)


def digest(files):
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def signature(*args):
    files = ["r5ast_module.py", "r5ast_screen.py", "r5ast_trials.py", "q4_adj.so", "runs/p4_bond.so"]
    return hashlib.sha256((digest(files) + json.dumps(args)).encode()).hexdigest()


def samples(B, count, seed):
    # Always include every single substitution in this index range.
    lo = catalogue[G[catalogue, 1] < 1.82]
    hi = catalogue[G[catalogue, 1] > 1.77]
    a, b = np.where(G[hi, 1][None, :] - G[lo, 1][:, None] > 0.23)
    I = np.column_stack([lo[a], hi[b]])
    fixed = np.array([catalogue[np.where((G[catalogue] == G[i]).all(1))[0][0]] for i in B.ids[3:5]])
    assert (fixed == B.ids[3:5]).all()
    q = (I == fixed).sum(1)
    singles = I[q == 1]
    pool = I[q == 0]
    if count > 0 and len(pool) > count:
        pool = np.random.default_rng(seed).choice(pool, count, replace=False)
    return np.vstack([fixed, singles, pool])


def estimate(B, J, I, glue, mode):
    L = G[I]
    z = B.initial(L, glue, mode)
    c, d = B.form(L, z)
    gate = (np.isfinite(d).all(1)) & (np.isfinite(c).all(1))
    gate &= (d[:, [0, 2]].min(1) > 1.0) & (d[:, [0, 2]].max(1) < 36.0) & (np.abs(c).max(1) < 0.17)
    q = np.flatnonzero(gate)
    obs = np.full((len(L), 8), np.inf)
    if len(q):
        v, s, r, A, k = B.real(L[q], z[q], glue)
        m, t = J.solve(v, s)
        ok = (k > 0.0001) & np.isfinite(m)
        dis = A[:, 4, 0] - A[:, 4, 2]
        travel = np.linalg.norm(t * qc.metric, axis=1)
        init = np.linalg.norm(v, axis=1)
        bad = np.minimum(s, 0.0)
        cost = m + (travel * 0.0002) ** 2 + np.sum(bad**2, 1) * 0.002
        obs[q[ok]] = np.column_stack(
            [np.sqrt(cost), np.sqrt(m), init, travel, np.linalg.norm(r, axis=1), dis, s.min(1), k]
        )[ok]
    return z, obs


def screen(tag="r5ast_rank", count="11000", seed="8143", level="5", mode="wedge"):
    assert tag.startswith("r5ast_")
    B = Screen(level=int(level))
    T = time.monotonic()
    I = samples(B, int(count), int(seed))
    U = []
    Ys = []
    folder = Path("runs/" + tag + "_parts")
    folder.mkdir(exist_ok=True)
    key = signature(tag, count, seed, level, mode, B.hash, hashlib.sha256(I.tobytes()).hexdigest())
    for g in (False, True):
        J = Project(B, g)
        vals = []
        seeds = []
        for k in range(0, len(I), 320):
            p = folder / ("%d_%07d.npz" % (g, k))
            if not p.exists():
                with np.errstate(all="ignore"):
                    Y, C = estimate(B, J, I[k : k + 320], g, mode)
                atomic(p, y=Y, c=C, signature=key)
            with np.load(p) as a:
                assert str(a["signature"]) == key
                seeds.append(a["y"])
                vals.append(a["c"])
            if k % 16000 == 0:
                print("scan", g, k, len(I), time.monotonic() - T, flush=True)
        val = np.vstack(vals)
        y = np.vstack(seeds)
        U.append(val)
        Ys.append(y)
        j = np.argmin(val[:, 0])
        print(
            "best", g, sum(np.isfinite(val[:, 0])), desc(I[j]), val[j], time.monotonic() - T, flush=True
        )
    C = np.stack(U)
    Z = np.stack(Ys)
    atomic("models/" + tag + ".npz", I=I, C=C, Z=Z, signature=key, level=int(level), mode=mode)
    save(
        tag,
        dict(
            signature=key,
            n=len(I),
            screened=np.isfinite(C[:, :, 0]).sum(1).tolist(),
            cols=[
                "proposal_um",
                "linear_um",
                "start_um",
                "travel",
                "FC_component_um",
                "FC_split14_um",
                "worst_mm_or_fraction",
                "ray_domain",
            ],
            best=[dict(glass=desc(I[np.argmin(v[:, 0])]), merit=float(np.min(v[:, 0]))) for v in C],
            elapsed=time.monotonic() - T,
            level=level,
            mode=mode,
            seed=int(seed),
        ),
    )


def choose(B, I, C, n):
    # Keep both structures on the same pairs. Include exact anchor.
    valid = np.isfinite(C[:, :, 0]).all(0)
    assert valid[0] and (I[0] == B.ids[3:5]).all()
    d = (I != B.ids[3:5]).sum(1)
    vals = []
    for a in C:
        for v in [a[:, 0], np.hypot(a[:, 0], a[:, 4]), np.hypot(a[:, 0], a[:, 2] * 0.07)]:
            vals.append(np.argsort(np.where(valid, v, np.inf), kind="stable"))
        vals.append(np.argsort(np.where(valid & (d == 2), a[:, 0], np.inf), kind="stable"))
    order = np.array(vals).T.ravel()
    accept = [0]
    while len(accept) < n:
        before = len(accept)
        for i in order:
            if i in accept or not valid[i]:
                continue
            accept.append(int(i))
            if len(accept) >= n:
                break
        if before == len(accept):
            break
    assert len(accept) == n
    return np.array(accept)


def panel(src="r5ast_rank", tag="r5ast_panel", count="60", iterations="14"):
    B = Screen(level=7)
    d = np.load("models/" + src + ".npz")
    sel = choose(B, d["I"], d["C"], int(count))
    I = d["I"][sel]
    L = G[I]
    dirs = []
    modes = []
    info = []
    raw = np.broadcast_to(B.x, (len(I), 43)).copy()
    raw[:, 34:40] = h[I].reshape(len(I), 6)
    dirs.append(raw)
    modes.append("power")
    for j, g in enumerate((False, True)):
        y = d["Z"][j, sel].copy()
        dirs.append(B.seed(I, y)[0])
        name = "cement" if g else "air"
        modes.append(name + "-ABCD")
        r0, k = B.residual(L, y, g)
        for style in ("fan", "spectral"):
            z, s, v = fit(B, L, y, g, style, int(iterations))
            r1, k1 = B.residual(L, z, g)
            dirs.append(B.seed(I, z)[0])
            modes.append(name + "-" + style)
            e0 = np.linalg.norm(r0, axis=1)
            e1 = np.linalg.norm(r1, axis=1)
            S = B.real(L, z, g)
            m = dict(
                mode=modes[-1],
                before=float(np.median(e0)),
                after=float(np.median(e1)),
                ratio=float(np.median(e1[1:] / np.maximum(e0[1:], 1.0e-12))),
                better=int((e1 < e0).sum()),
                min_domain=float(k1.min()),
                median_steps=float(np.median(v)),
                rms=float(np.median(np.linalg.norm(S[0], axis=1))),
                astig=float(np.median(abs(S[3][:, -1, 0] - S[3][:, -1, 2]))),
            )
            print("fan", m, flush=True)
            info.append(m)
    X = np.stack(dirs)
    ids = B.seed(I, d["Z"][0, sel])[1]
    assert np.max(abs(X[:, :, 25:] - h[ids].reshape(1, len(I), 18))) < 1.0e-11
    atomic(
        "models/" + tag + ".npz",
        x=X,
        I=ids,
        idx=sel,
        arms=modes,
        cement=[s.startswith("cement") for s in modes],
    )
    save(
        tag,
        dict(
            source=src,
            source_sha256=digest(["models/" + src + ".npz"]),
            n=len(I),
            arms=modes,
            results=info,
        ),
    )


def lm_fixed(fn, x, cl, iters, w, reg, quiet=False):
    # The actual C++ tracer computes the implicit derivative of aiming.
    # Every trial reserves one derivative call and one value call.
    x = np.ascontiguousarray(x.copy())
    init = float("inf")
    scale = qc.metric[cl] ** 2
    acc = 0
    cost = np.inf
    n = 0
    for n in range(iters):
        z = fn(x, 26, 5)
        if z is None:
            return x, np.full(7, np.inf)
        y, s = z
        r = y[0]
        g = s[0]
        J = y[1 + cl]
        C = s[1 + cl]
        M = J @ J.T + np.diag(reg * scale)
        V = np.linalg.solve(M, np.column_stack([-J @ r, C]))
        T = C.T @ V
        lam = dual(np.ascontiguousarray(T[:, 1:]), np.ascontiguousarray(g + T[:, 0]), 1.0 / w**2)
        d = V[:, 0] + V[:, 1:] @ lam
        trial = x.copy()
        trial[cl] += d
        h = np.minimum(g, 0.0)
        before = r @ r + w * w * (h @ h)
        if n == 0:
            init = float(np.sqrt(before))
        q = fn(trial, 1, 5)
        after = np.inf
        if q is not None:
            v = q[0][0]
            h = np.minimum(q[1][0], 0.0)
            after = v @ v + w * w * (h @ h)
        if after < before:
            x = trial
            reg = max(1.0e-10, 0.38 * reg)
            acc += 1
            cost = after
        else:
            reg = min(1.0e7, reg * 6.0)
            cost = before
        if quiet and (reg >= 1.0e6 or (before >= after and before - after < 1.0e-14)):
            break
    q = fn(x, 1, 5)
    if q is None:
        return x, np.full(7, np.inf)
    raw = float(np.linalg.norm(q[0][0].reshape(5, -1)[:, :-1]))
    v = float(q[1][0].min())
    return x, np.array([np.sqrt(cost), raw, v, init, acc, n + 1, reg])


def basis(cement):
    return np.setdiff1d(qc.geoid, [8, 19]) if cement else qc.geoid


def experiment(src="r5ast_panel", tag="r5ast_full", slot="11", budget="standard"):
    a = np.load("models/" + src + ".npz")
    J = a["cement"]
    modes = a["arms"]
    X = a["x"].copy()
    I = a["I"]
    route = [(5, 1.1, 32, 0.00035), (7, 8.0, 35, 0.00008), (13, 75.0, 28, 0.000012)]
    if budget == "pilot":
        route = [(5, 1.1, 22, 0.0004), (7, 16.0, 26, 0.00006)]
    assert budget in ("pilot", "standard")
    key = signature(src, tag, slot, budget, route, digest(["models/" + src + ".npz"]))
    folder = Path("runs/" + tag + "_parts")
    folder.mkdir(exist_ok=True)
    stages = []
    time0 = time.monotonic()
    for phase, (k, w, it, reg) in enumerate(route):
        F = [lens(k, g, int(slot)) for g in (False, True)]
        aux = []
        for j in range(len(I)):
            file = folder / ("%02d_%06d.npz" % (phase, j))
            if not file.exists():
                rows = []
                cost = []
                for arm, (name, g) in enumerate(zip(modes, J)):
                    f = F[int(g)]
                    try:
                        z, v = lm_fixed(f, X[arm, j], basis(g), it, w, reg)
                    except (np.linalg.LinAlgError, ValueError, FloatingPointError, ArithmeticError):
                        z = X[arm, j]
                        v = np.full(7, np.inf)
                    rows.append(z)
                    cost.append(v)
                atomic(file, x=rows, y=cost, id=key)
            with np.load(file) as part:
                assert str(part["id"]) == key
                X[:, j] = part["x"]
                aux.append(part["y"])
            if j % 16 == 0:
                print(
                    "fit",
                    phase,
                    j,
                    np.min(np.stack(aux)[:, :, 0], 0),
                    time.monotonic() - time0,
                    flush=True,
                )
        values = np.stack(aux, axis=1)
        stages.append(values)
        atomic(
            "models/" + tag + ".npz",
            x=X,
            I=I,
            scores=np.stack(stages),
            src=src,
            cement=J,
            arms=modes,
            slot=int(slot),
        )
        print("stage", phase, values[:, :, 0].min(1), time.monotonic() - time0, flush=True)
    out = []
    for j, (name, c) in enumerate(zip(modes, values)):
        rows = np.argsort(c[:, 0])
        v = rows[np.isfinite(c[rows, 0])]
        if not len(v):
            out.append(dict(arm=str(name), valid=0))
            continue
        best = int(v[0])
        idx = v[:8]
        out.append(
            dict(
                arm=str(name),
                valid=len(v),
                median=float(np.median(c[v, 0])),
                index=best,
                best=c[best].tolist(),
                lead=[dict(index=int(k), score=c[k].tolist(), glass=desc(I[k])) for k in idx],
            )
        )
    common = np.isfinite(values[:, :, 0]).all(0)
    comparisons = []
    for j, k in ((0, 1), (1, 2), (1, 3), (4, 5), (4, 6), (1, 4), (2, 5)):
        if j >= len(values) or k >= len(values):
            continue
        delta = values[j, common, 0] - values[k, common, 0]
        comparisons.append(
            dict(
                arms=[str(modes[j]), str(modes[k])],
                better=int(sum(delta > 1.0e-8)),
                equal=int(sum(abs(delta) <= 1.0e-8)),
                worse=int(sum(delta < -1.0e-8)),
                median=float(np.median(delta)) if len(delta) else None,
            )
        )
    save(
        tag,
        dict(
            src=src,
            plan=route,
            signature=key,
            source=digest(["models/" + src + ".npz"]),
            slot=int(slot),
            n=len(I),
            metrics=["merit_um", "rms_um", "slack_min", "initial_merit", "accepted", "steps", "damping"],
            arms=out,
            common=int(common.sum()),
            tests=comparisons,
            elapsed=time.monotonic() - time0,
        ),
    )
    print("all", tag, [r.get("best", [None])[0] for r in out], flush=True)


def prescription(B, x, cement, slot):
    if cement:
        import p4_bond

        x = p4_bond.union(x, 8)
    z, L = qc.unpack(x)
    c = z[:12] / 100.0
    d = np.r_[z[12:23], 0.0]
    n = np.ones(13)
    n[1::2] = L[:, 1]
    A, B0, C, D = system_matrix(c, d, n)
    scale = -B.cfg["efl"] * C
    d[-1] = -A / C + 0.05 * z[24]
    c /= scale
    d *= scale
    j = slot - 6
    A = system_matrix(c[:j], d[:j], n[: j + 1])[0] if j else 1.0
    sim = copy.deepcopy(B.report)
    q = sim["prescription"]
    q["stop_surface"] = j
    q["stop_radius_mm"] = float(A * B.cfg["efl"] / (2.0 * B.cfg["fno"]))
    rows = q["surfaces"]
    for k, row in enumerate(rows):
        row["radius_mm"] = float(1.0 / c[k]) if c[k] else None
        row["thickness_after_mm"] = float(d[k])
    for k, e in enumerate(sim["geometry"]["elements"]):
        e["refractive_indices_FdC"] = L[k].tolist()
    if cement:
        assert abs(c[8] - c[7]) < 1.0e-10 and not d[7]
        rows[7]["thickness_after_mm"] = rows[8]["thickness_after_mm"]
        del rows[8]
        for el in sim["geometry"]["elements"][4:]:
            el["front_surface"] -= 1
            el["back_surface"] -= 1
        if j >= 8:
            q["stop_surface"] = j - 1
    return sim


def polish(src="r5ast_full", tag="r5ast_end", count="5"):
    from f4_kkt import grid

    g = grid(16, 64, True)
    nodes = np.vstack([np.zeros((1, 3)), g, [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
    a = np.load("models/" + src + ".npz")
    V = a["scores"][-1]
    I = a["I"]
    modes = a["arms"]
    J = a["cement"]
    X = a["x"]
    slot = int(a["slot"])
    B = Module()
    f = {}
    out = []
    ids = []
    cost = []
    arm = []
    order = []
    ys = []
    for i, (name, s) in enumerate(zip(modes, V)):
        g = bool(J[i])
        if g not in f:
            f[g] = [lens(13, g, slot), lens(14, g, slot), lens(16, g, slot, grid=nodes)]
        seen = set()
        for j in np.argsort(s[:, 0]):
            if not np.isfinite(s[j, 0]) or len(seen) >= int(count):
                break
            if tuple(I[j]) in seen:
                continue
            z = X[i, j].copy()
            for fn, (w, it, reg) in zip(f[g], [(110.0, 36, 4.0e-6), (1150.0, 29, 9.0e-7)]):
                z, v = lm_fixed(fn, z, basis(g), it, w, reg)
            p = f[g][-1](z, 1, 5)
            if p is None:
                continue
            r = np.linalg.norm(p[0][0].reshape(5, -1)[:, :-1])
            slack = np.min(p[1][0])
            score = float(r * r / 625)
            if not np.isfinite(score) or slack < -1.0e-5:
                continue
            rec = dict(
                arm=str(name),
                index=int(j),
                glass=desc(I[j]),
                merit=score,
                rms_um=float(r),
                min_slack=float(slack),
                cement=g,
            )
            if not len(seen):
                try:
                    d = assess(prescription(B, z, g, slot))
                    rec.update(independent=d)
                    assert abs(d["score"] - score) < 1.0e-9, (name, d["score"], score)
                except ValueError as e:
                    rec.update(failed=str(e))
                print(
                    "best",
                    name,
                    j,
                    r,
                    slack,
                    score,
                    rec.get("independent", {}).get("blue_red_um", [-1])[-1],
                    flush=True,
                )
            seen.add(tuple(I[j]))
            out.append(rec)
            ids.append(I[j])
            cost.append(score)
            arm.append(i)
            order.append(j)
            ys.append(z)
    rank = np.argsort(cost)
    atomic(
        "models/" + tag + ".npz",
        x=np.array(ys)[rank],
        I=np.array(ids)[rank],
        cost=np.array(cost)[rank],
        arm=np.array(arm)[rank],
        idx=np.array(order)[rank],
        names=modes,
        src=src,
        cement=J[np.asarray(arm, int)[rank]],
        slot=slot,
    )
    save(tag, dict(src=src, results=[out[j] for j in rank], elapsed=None))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
