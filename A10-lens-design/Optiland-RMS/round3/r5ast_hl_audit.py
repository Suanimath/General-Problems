"""Data-only HyperLens replay. Loading pickle and model weights is forbidden.

Run from round3 under guard.py. HL_ROOT points to a detached published snapshot,
HL_DL_ROOT to the checkout of public DeepLens used only by r5ast_hl_replay.py.
No third-party Python source is executed in this module.
"""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import yaml

ROOT = Path(os.environ.get("HL_ROOT", "/tmp/hlpaper-1627/original")).resolve()
DLROOT = Path(os.environ.get("HL_DL_ROOT", "/tmp/hlpaper-1627/r5ast_hl_dl/source")).resolve()
REV = "11096ad41c5aeac97493ef71f89f66b0402b2d63"
DLREV = "f129c598c79ac94b2fb69e619fc9580be4c1085c"
Q = ROOT / "optical_rl/qd/lensmega"
CONFIG = Q / "config/examples/sixlet_apsc_discovery_v2.yaml"
F = ROOT / "figures/fig5_data"
A = ROOT / "figures/sixlet_methodabl_data"
MOMENT = np.array([0, 1, 2, 2, 3])
GLASS_I = [0, 2, 4, 7, 9, 11]
OUT = Path("runs/r5ast_hl_audit.json")
FILES = {}


def datafile(path):
    path = path.resolve()
    assert path.is_relative_to(ROOT)
    FILES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def load(path):
    return json.loads(datafile(path).read_text())


def csvfile(path):
    with datafile(path).open() as file:
        return list(csv.DictReader(file))


def cases():
    selected = load(F / "selected_designs.json")
    result = {}
    for name in ("sixlet_hl", "sixlet_saga"):
        for i, data in enumerate(selected[name]):
            key = f"{name}_{i}"
            assert data["rank"] == i
            result[key] = data
    for group, path in (
        ("sweep", "figures/sixlet_top4_designs_json/design_*.json"),
        ("fnum", "fnum4_designs/sixlet_fnum4_*.json"),
    ):
        for i, p in enumerate(sorted(ROOT.glob(path))):
            src = load(p)
            d = src["design"]
            result[f"{group}_{i}"] = dict(
                theta=d["theta"],
                refined_RMS_um=d["rms_um"],
                refined_fitness=d["refined_fitness"],
                fnum_actual=d["fnum_actual"],
                efl_mm=d["efl_mm"],
                **{f"S_{k}": d["metrics"][f"seidel_S{k}"] for k in range(1, 6)},
                invalid_fraction=d["metrics"]["invalid_fraction"],
                source_run=src["source_run"],
                d_sensor_mm=d["metrics"]["d_sensor"],
            )
    return result


def parax(theta):
    """Exact first-order ABCD and unit tan(field) Seidel sums in air."""
    assert len(theta) == 37
    c = np.insert(theta[:12], 6, 0.0)
    d = np.r_[theta[12:24], 0.0]
    n = np.ones(13)
    n[GLASS_I] = theta[25::2]
    nb = np.r_[1.0, n[:-1]]
    M = np.eye(2)
    prior = []
    for i in range(13):
        prior.append(M.copy())
        M[1] -= (n[i] - nb[i]) * c[i] * M[0]
        M[0] += d[i] / n[i] * M[1]
    (a, b) = prior[6][0]
    chief = np.array([-b / a, 1.0])
    terms = np.zeros((13, 5))
    for i, pre in enumerate(prior):
        if n[i] == nb[i]:
            continue
        h, u = pre[:, 0]
        hbar, ubar = pre @ chief
        I = nb[i] * c[i] * h + u
        Ibar = nb[i] * c[i] * hbar + ubar
        unew = u - (n[i] - nb[i]) * c[i] * h
        D = h * (unew / n[i] ** 2 - u / nb[i] ** 2)
        s3 = -(Ibar**2) * D
        s4 = -c[i] * (1.0 / n[i] - 1.0 / nb[i])
        den = I if abs(I) > 1.0e-10 else 1.0e-10
        terms[i] = (-(I**2) * D, -I * Ibar * D, s3, s4, -Ibar / den * (s3 + s4))
    return -1.0 / M[1, 0], terms.sum(axis=0), a, float(np.linalg.det(M))


def spot_stats(x):
    """Recover valid-only per-colour centroids from published float32 endpoints."""
    assert x.shape == (3, 3, 256, 2)
    good = np.isfinite(x[..., 0])
    assert np.array_equal(good, np.isfinite(x[..., 1]))
    x = np.where(good[..., None], x.astype(np.float64), 0)
    n = good.sum(axis=2)
    center = x.sum(axis=2) / np.maximum(n, 1)[..., None]
    sq = np.square(x - center[:, :, None, :]).sum(axis=-1)
    rms = 1e3 * np.sqrt((sq * good).sum(axis=2) / np.maximum(n, 1) + 1e-12)
    inv = 1.0 - n / x.shape[2]
    poly_center = center.mean(axis=1)
    offset = 1.0e6 * np.square(center - poly_center[:, None, :]).sum(axis=-1)
    poly_rms = np.sqrt(np.mean(rms**2 + offset, axis=1))
    w = np.array([1, 2, 4]) / 7.0
    return dict(
        count_valid=n.tolist(),
        rms_um=rms.tolist(),
        invalid_uniform=float(inv.mean()),
        invalid_124=float(w @ inv.mean(axis=-1)),
        arithmetic_uniform_um=float(rms.mean()),
        arithmetic_124_um=float(w @ rms.mean(axis=-1)),
        polychromatic_per_field_um=poly_rms.tolist(),
        polychromatic_uniform_um=float(np.sqrt((poly_rms**2).mean())),
    )


def norm_points(designs, bounds):
    return (np.array([r["theta"] for r in designs]) - bounds[:, 0]) / np.ptp(bounds, axis=1)


def nearest(designs, bounds):
    x = norm_points(designs, bounds)
    d = np.sqrt(np.mean((x[None, :, :] - x[:, None, :]) ** 2, axis=2))
    np.fill_diagonal(d, np.inf)
    return float(np.min(d)), (np.min(d, axis=1) > 0.2).sum().item()


def distributions(bounds):
    summary = load(F / "rms_pool_summary.json")
    pca = csvfile(F / "sixlet_pca_projection.csv")
    seidel = csvfile(F / "seidel_per_design.csv")
    result = {}
    for method in ("hl", "saga"):
        key = "sixlet_" + method
        r = [r for r in pca if r["method"] == method]
        p = {row["design_id"]: float(row["refined_rms_um"]) for row in r}
        s = {
            row["design_id"]: float(row["refined_RMS_um"])
            for row in seidel
            if row["method"] == method and row["system"] == "sixlet"
        }
        q = np.array(list(s.values()))
        curve = {
            float(row["epsilon"]): int(row["count"]) for row in csvfile(F / f"eps_curves_{key}.csv")
        }
        result[key] = dict(
            source_summary=summary[key],
            pca_count=len(p),
            seidel_count=len(s),
            pca_only=sorted(p.keys() - s.keys()),
            seidel_only=sorted(s.keys() - p.keys()),
            rounded_rms_max_difference_um=max(abs(s[i] - p[i]) for i in s.keys() & p.keys()),
            recomputed_percentiles_um=np.percentile(q, [0, 25, 50, 75, 95, 100]).tolist(),
            recomputed_lt10_30_100_1000=[int((q < t).sum()) for t in (10, 30, 100, 1000)],
            distinct_e020_csv=curve[0.20],
            distinct_pca_flagged=sum(int(row["is_basin_rep"]) for row in r),
            pca_quality_flagged=sum(int(row["passes_quality"]) for row in r),
        )
    d = load(F / "all_distinct_below30um.json")["sixlet"]
    nearest_distance, passing = nearest(d["designs"], bounds)
    result["other_cross_seed_data"] = dict(
        source_n=d["n_combined_input"],
        n_saved=len(d["designs"]),
        methods={k: sum(r["method"] == k for r in d["designs"]) for k in ("hl", "saga")},
        nearest_l2_normalized=nearest_distance,
        all_neighbors_above_e020_count=passing,
    )
    trajectories = csvfile(A / "trajectories.csv")
    per_seed = csvfile(A / "per_seed.csv")
    pairs = []
    for t in trajectories:
        other = next((s for s in per_seed if (s["arm"], s["seed"]) == (t["arm"], t["seed"])), None)
        pairs.append(
            dict(
                arm=t["arm"],
                seed=int(t["seed"]),
                search_evals=int(t["final_evals"]),
                best_um=float(other["min_rms_um"]) if other else None,
                n_distinct_020_lt30=int(other["eps0p20_rms_lt_30um"]) if other else None,
            )
        )
    result["other_ablation_rows"] = pairs
    return result


def invert_width(row):
    f, unit, _, _ = parax(row["theta"])
    t = math.sqrt(row["S_4"] / unit[3])
    return 4.0 * abs(row["efl_mm"]) * t / (1.0 - t * t)


def recover(row, width, bounds):
    f, unit, a, det = parax(row["theta"])
    obs = np.array([row[f"S_{i}"] for i in range(1, 6)])
    t = math.tan(0.5 * math.atan(0.5 * width / abs(row["efl_mm"])))
    S = unit * np.power(t, MOMENT)
    box = norm_points([row], bounds)
    return dict(
        reported_fnum=row["fnum_actual"],
        reported_RMS_um=row["refined_RMS_um"],
        reported_EFL_mm=row["efl_mm"],
        reconstructed_EFL_mm=float(f),
        full_field_deg=math.degrees(2 * math.atan(t)),
        det_error=det - 1.0,
        paraxial_fnum_first_order_stop5_mm=float(f * abs(a) / 10.0),
        ttl_mm=sum(row["theta"][12:25]),
        seidel=S.tolist(),
        delta=(S - obs).tolist(),
        inferred_width_mm=float(invert_width(row)),
        scaled_bounds_violation=max(0.0, float(np.max(box) - 1), float(-np.min(box))),
    )


def main():
    wall, cpu = time.monotonic(), time.process_time()
    config = yaml.safe_load(datafile(CONFIG).read_text())
    bounds = np.asarray(config["problem"]["theta_bounds"])
    records = cases()
    train_id = "sixlet_hl_0"
    width = float(invert_width(records[train_id]))
    result = {}
    with np.load(datafile(F / "spot_diagrams.npz"), allow_pickle=False) as endpoints:
        for key, row in records.items():
            out = recover(row, width, bounds)
            result[key] = out
            if key in endpoints:
                out["plot"] = spot_stats(endpoints[key])
                out["plot"]["hfov_deg"] = math.degrees(
                    math.atan(0.5 * width / abs(row["lens_geometry"]["foclen_mm"]))
                )
            print(
                key,
                "EFL",
                f"{out['reconstructed_EFL_mm']:.8g}",
                "width",
                f"{out['inferred_width_mm']:.8g}",
                "RMS",
                round(out["reported_RMS_um"], 6),
                "plot",
                round(out.get("plot", {}).get("arithmetic_124_um", -1.0), 6),
            )
    selected = load(F / "all_distinct_below30um.json")["sixlet"]["designs"]
    check = [recover(x, width, bounds) for x in selected]
    extra = [v for k, v in result.items() if k != train_id]
    stats = {}
    for key, rows in (("selected_minus_first", extra), ("cross_seed_not_independent", check)):
        stats[key] = dict(
            count=len(rows),
            max_abs_error_EFL_mm=max(
                abs(r["reported_EFL_mm"] - r["reconstructed_EFL_mm"]) for r in rows
            ),
            max_abs_error_width_mm=max(abs(r["inferred_width_mm"] - width) for r in rows),
            max_abs_seidel_difference=np.max(np.abs([r["delta"] for r in rows]), axis=0).tolist(),
        )
    report = dict(
        author_revision=REV,
        config=str(CONFIG.relative_to(ROOT)),
        width_source=train_id,
        width_mm=width,
        checks=stats,
        cases=result,
        distributions=distributions(bounds),
        hashes_sha256=FILES,
        audit_cpu_s=time.process_time() - cpu,
        audit_wall_s=time.monotonic() - wall,
    )
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
