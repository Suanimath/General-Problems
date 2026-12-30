"""Independent Cartesian spot decomposition with a common sensor.
The virtual focus displacements are never used for scoring.
"""

import numpy as np, sys, json, hashlib, importlib.util as util
from pathlib import Path

spec = util.spec_from_file_location("r5audit", Path("../../Optiland-Doublet/audit.py"))
au = util.module_from_spec(spec)
spec.loader.exec_module(au)
fields = (0.0, 7.0, 10.0, 12.0, 14.0)


def save(tag, d):
    assert tag.startswith("r5ast_")
    Path("runs/" + tag + ".json").write_text(json.dumps(d, indent=1, allow_nan=False) + "\n")


def partition(P, V, w):
    mu = P @ w
    D = P - mu[..., None]
    U = V - (V @ w)[..., None]
    a = U**2 @ w
    b = (U * D) @ w
    z = (D**2 @ w).sum((1, 2))
    t = (b * b / a).sum((1, 2))
    l = (b.sum(2) ** 2 / a.sum(2)).sum(1)
    h = b.sum((1, 2)) ** 2 / a.sum((1, 2))
    delta = mu - mu.mean(1, keepdims=True)
    chrom = (delta**2).sum((1, 2))
    s = np.column_stack((z - t, t - l, l - h, h, chrom)) * 1.0e6 / 3
    rms = np.sqrt((((P - mu.mean(1)[:, None, :, None]) ** 2) @ w).sum((1, 2)) / 3) * 1.0e3
    assert np.max(abs(rms**2 - s.sum(1))) < 1.0e-9 and np.min(s) > -1.0e-11
    f = -1.0e3 * b / a
    A = f[:, :, 0] - f[:, :, 1]
    e = 1.0 / (1.0 / a).sum(-1)
    ac = (A * e).sum(1) / e.sum(1)
    ac_cost = ac**2 * e.sum(1) / 3.0
    scattered = ((A - ac[:, None]) ** 2 * e).sum(1) / 3.0
    u = (e[:, 0] * e[:, 2]) / (e[:, 0] + e[:, 2]) * (A[:, 0] - A[:, 2]) ** 2 / 3.0
    assert np.max(abs(scattered + ac_cost - s[:, 1])) < 1.0e-10
    chrom_disp = (A[:, 0] * e[:, 0] + A[:, 2] * e[:, 2]) / (e[:, 0] + e[:, 2]) - A[:, 1]
    q = chrom_disp**2 * (e[:, 0] + e[:, 2]) * e[:, 1] / e.sum(1) / 3.0
    assert np.max(abs(q + u - scattered)) < 1.0e-10
    return dict(
        score=float(np.mean(rms**2) / 625.0),
        rms_um=rms.tolist(),
        focus_um=f.tolist(),
        split_um=A.tolist(),
        blue_red_um=(A[:, 0] - A[:, 2]).tolist(),
        energy_um2=s.tolist(),
        shares_pct=(100.0 * s.sum(0) / s.sum()).tolist(),
        split_common_um=ac.tolist(),
        split_energy_um2=np.stack([ac_cost, u, q], axis=1).tolist(),
        split_shares_pct=(100.0 * np.array([ac_cost.sum(), u.sum(), q.sum()]) / s.sum()).tolist(),
        split_weights=e.tolist(),
        a=a.tolist(),
        centroid_color_um=(1.0e3 * delta).tolist(),
    )


def assess(report, nr=16, nt=64, allfields=fields):
    model = au.System(report)
    p, w = au.pupil(nr, nt)
    P = []
    V = []
    radii = 0.0
    mt = np.inf
    mtir = np.inf
    err = 0.0
    distort = []
    for theta in allfields:
        row = []
        v = []
        for k in range(3):
            point, rad, tt, tir, m = model.trace(theta, k, p)
            model.z[-1] += 1.0
            u = model.trace(theta, k, p)[0] - point
            model.z[-1] -= 1.0
            radii = np.maximum(radii, rad)
            mt = min(mt, tt)
            mtir = min(mtir, tir)
            err = max(err, m)
            row.append(point)
            v.append(u)
        P.append(row)
        V.append(v)
        distort.append(
            float(row[1][1, 0] / (model.efl * np.tan(np.deg2rad(theta))) - 1.0) if theta else 0.0
        )
    diag = partition(np.asarray(P), np.asarray(V), w)
    diag.update(
        rings=nr,
        azimuth=nt,
        distortion=distort,
        efl=float(model.efl),
        epd=float(model.epd),
        radii=radii.tolist(),
        minimum_travel_mm=float(mt),
        cos2=float(mtir),
        miss=float(err),
    )
    return diag


def audit(key="f4n1", tag="r5ast_budget"):
    p = Path("models/" + key + ".report.json")
    report = json.loads(p.read_text())
    result = dict(
        src=key,
        source_hash=hashlib.sha256(p.read_bytes()).hexdigest(),
        fields=fields,
        components=[
            "directional residual",
            "separation",
            "longitudinal colour",
            "field focus",
            "lateral colour",
        ],
        separation_subspaces=["common", "F-C", "d versus F,C"],
        reference=report["score"],
        traces=[],
    )
    for n in (16, 32):
        u = assess(report, n, 4 * n)
        result["traces"].append(u)
        print(n, u["score"], u["shares_pct"], u["split_shares_pct"], flush=True)
        print("field", u["focus_um"][-1], u["blue_red_um"][-1], flush=True)
        assert abs(u["score"] - report["score"]) < 5.0e-13
    save(tag, result)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
