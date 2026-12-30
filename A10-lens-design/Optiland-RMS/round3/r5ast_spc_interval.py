"""Incidence intervals for equal-radius zero-thickness lenses and air slits.

Bounds are necessary, not sufficient. The exact solver still checks outgoing
direction, branch changes, stop aim, controls and all inherited contacts.
"""

import numpy as np
from r5ast_spc_phase import price
from r5ast_spc5 import Five, read, write, qc, insert, Clock
from r5ast_spc_select import Bad, calibrated, direct_root


def interval(H, air_slot, delta=1.0e-5):
    """Intersection of both cos² lower bounds across all sampled incoming rays.

    D = (w - c X·U)^2 - c² X·X, D2 = 1 - (n/m)^2 (1-D).
    Air has n=1 <= m for every catalogue glass. In that case D is limiting.
    Conversely, m=1 for a split in a homogeneous medium n>1.
    """
    wave, n, x, y, u, v, w = H[:, :7].T
    h = x * x + y * y
    t = x * u + y * v
    a = h - t * t
    assert np.all(w > 0.0) and np.all(a >= 0.0)
    cut = np.full(len(H), delta) if air_slot else 1.0 - (1.0 - delta) / n**2
    live = h > 1.0e-30
    if np.any((~live) & (w * w <= cut)):
        raise Bad("on-axis incidence is inadmissible")
    disc = h * w * w - a * cut
    if np.any(disc[live] <= 0):
        raise Bad("no real interval for a sampled ray")
    sqrt = np.sqrt(np.maximum(0, disc[live]))
    lo = (-w[live] * t[live] - sqrt) / a[live]
    hi = (-w[live] * t[live] + sqrt) / a[live]
    i, j = int(lo.argmax()), int(hi.argmin())
    if not lo[i] < hi[j]:
        raise Bad("empty intersection of all incidence intervals")
    details = []
    for idx in (i, j):
        p = int(np.flatnonzero(live)[idx])
        details.append(dict(ray=p, wave=int(wave[p]), threshold=cut[p]))
    return float(lo[i]), float(hi[j]), details


def make_grid(H, k, num, margin=2.0e-5):
    lo, hi, _ = interval(H, k % 2 == 0)
    # Place samples near both critical endpoints, remaining strictly interior.
    return 0.5 * (lo + hi) - 0.5 * (hi - lo) * (1.0 - margin) * np.cos(np.linspace(0, np.pi, num))


def crossings(H, gamma, mat, c):
    M, V = price(H, c, mat, gamma)
    flags = np.isfinite(M[:-1]) & np.isfinite(M[1:]) & (V[1:, None] > 0) & (V[:-1, None] > 0)
    changes = flags & (np.signbit(M[:-1]) != np.signbit(M[1:]))
    return np.where(changes), int(np.isfinite(M).sum())


def audit(tag="r5ast_spcInterval"):
    a = read("r5ast_spc7A")["trials"][0]["anchor"]
    q = Five.load(a["q"])
    clock = Clock(90.0)
    out = []
    for k in range(13):
        C = insert(q, k, 0.5, q.ids[0])
        try:
            b, (H, gamma, unit) = calibrated(C, a, clock)
            lower, upper, details = interval(H, k % 2 == 0)
        except Bad as e:
            out.append(dict(k=k, fail=str(e)))
            continue
        ids = qc.catalogue if k % 2 == 0 else np.array([q.ids[k // 2]])
        mat = qc.G[ids] if k % 2 == 0 else np.ones((1, 3))
        grids = {
            "equal": np.linspace(-0.16, 0.16, 33),
            "bounded": make_grid(H, k, 33),
            "dense": make_grid(H, k, 129),
        }
        rec = dict(k=k, lower=lower, upper=upper, details=details)
        for name, c in grids.items():
            (l, j), finite = crossings(H, gamma, mat, c)
            counts = np.bincount(j, minlength=len(ids))
            outside = np.flatnonzero((c[l + 1] < -0.16) | (c[l] > 0.16))
            record = dict(
                count=len(l),
                finite=finite,
                per_glass_hist=np.bincount(counts).tolist(),
                outside_016=len(outside),
                test=[],
            )
            sample = np.unique(np.r_[np.linspace(0, len(l) - 1, min(3, len(l)), dtype=int), outside[:2]])
            for index in sample:
                v = int(l[index])
                t = dict(k=k, where=0.5, mat=int(ids[j[index]]), lo=c[v], hi=c[v + 1])
                try:
                    pair, root = direct_root(a, t, clock)
                    t.update(root_mm=root["b"] * root["unit"], simple=root["simple"], norm=root["norm"])
                except Bad as exc:
                    t.update(simple=False, reason=str(exc))
                record["test"].append(t)
            rec[name] = record
        print(k, lower, upper, [(key, rec[key]["count"], rec[key]["outside_016"]) for key in grids])
        out.append(rec)
        write(tag, dict(rows=out, clock=clock.report()))


if __name__ == "__main__":
    audit()
