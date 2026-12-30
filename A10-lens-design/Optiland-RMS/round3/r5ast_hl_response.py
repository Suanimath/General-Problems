"""Restore optical chain terms dropped by the HyperLens CPU implementation.

This is an ablation using common double precision, not the published mixed
precision evaluation. All partial derivatives come from the original score or
from differentiated entrance-pupil and ray-target boundary conditions.
"""

import json
from pathlib import Path
import sys
import time
import numpy as np
from r5ast_hl_audit import REV, DLREV, cases
from r5ast_hl_runtime import prepare_program
from r5ast_hl_replay import refined_program
from r5ast_hl_search import count_optics


def boundary(env, prob, x):
    """32-ray pupil as in the source, with vertex and entrance-plane derivatives."""
    torch = env.torch
    lens = prob._reusable_lens
    Ray = env.m["problem.tracing"].Ray
    ap = lens.surfaces[lens.aper_idx]
    d = ap.d.reshape(())
    u = torch.linspace(-0.01, 0.01, 32)
    origin = torch.stack((torch.full_like(u, 0.01), torch.zeros_like(u), d.expand_as(u)), dim=1)
    direction = torch.stack((u.sin(), torch.zeros_like(u), -u.cos()), dim=1)
    ray, _ = lens.trace(Ray(origin, direction, device="cpu"), surf_range=range(0, lens.aper_idx))
    valid = ray.is_valid > 0
    locations = lens.compute_intersection_points_2d(ray.o[valid][:, [0, 2]], ray.d[valid][:, [0, 2]])
    assert len(locations)
    r, z = locations.mean(0)
    r = abs(r / 0.01 * ap.r)
    cc, gg, _, nv = prob._unpack_theta(x)
    c = prob._build_c_full(cc, x)
    g = prob._build_gaps_full(gg, x)
    nb, na = prob._build_n_full(nv, x)
    f = prob._full_dof_solver.efl(c, g, n_bef=nb, n_aft=na)
    hf = torch.atan(0.5 * prob.template.sensor_size_mm[0] / abs(f))
    # An independently differentiable paraxial chief and marginal basis.
    T = torch.eye(2)
    for i in range(lens.aper_idx):
        u = T[1] - (na[i] - nb[i]) * c[i] * T[0]
        T = torch.stack((T[0] + g[i] / na[i] * u, u))
    zp = T[0, 1] / T[0, 0]
    rp = ap.r / abs(T[0, 0])
    return torch.stack((hf, z, r, zp, rp))


def boundary_derivatives(env, prob, x):
    torch = env.torch

    def grad(value, argument):
        return torch.autograd.grad(value, argument, retain_graph=True)[0]

    f, S, m = prob._fitness_and_metrics(x)
    partial = torch.stack([grad(y, x) for y in (f, *S)])
    q = boundary(env, prob, x)
    sensitivity = torch.stack([grad(y, x) for y in q])
    # Keep the base geometry but give all three coordinates independent leaves.
    y = q[:3].detach().clone().requires_grad_(True)
    hf, z, r = y
    trace = env.m["problem.tracing"]
    lens = prob._reusable_lens
    angles = torch.tensor([0.0, 0.5, 1.0]) * hf
    depth = torch.full_like(angles, prob.cfg.object_depth_mm)
    object3 = torch.stack((angles * 0, depth * torch.tan(angles), depth), dim=-1)
    disk = prob._fitness_unit_disk * r
    target3 = torch.cat([disk, z.expand(len(disk), 1)], dim=1)
    obj = object3[:, None, :].expand(3, len(disk), 3)
    fw = torch.tensor(prob.cfg.field_weights or (1.0, 1.0, 1.0))
    fw = fw / fw.sum()
    moments = []
    for lam in prob.cfg.fitness_wavelengths_um:
        ray = trace.Ray(obj, target3[None, :, :] - obj, wvln=lam, device="cpu")
        rms, _ = trace.rms_spot_batch(lens.trace2sensor(ray))
        moments.append(rms @ fw)
    metric = -torch.stack(moments).mean()
    assert abs(float(metric.detach()) + m["rms_spot"]) < 3.0e-8
    g = grad(metric, y)
    # S2 and S3 scale respectively with tan(hf/2) and its square on this chart.
    dln = 1.0 / torch.sin(hf)
    L = torch.stack(
        (
            g,
            torch.stack((S[0].reshape(()) * dln, 0.0 * z, 0.0 * r)),
            torch.stack((2.0 * S[1].reshape(()) * dln, 0.0 * z, 0.0 * r)),
        )
    )
    raw = torch.stack([z.reshape(()) for z in (f, *S)])
    assert torch.isfinite(partial).all() and torch.isfinite(sensitivity).all()
    return [a.detach().cpu().numpy() for a in (raw, partial, q, sensitivity, L)], m


def investigate(env, prob, row, ndirs=4):
    torch = env.torch
    scale = np.ptp(prob.theta_bounds, axis=1) / 2.0
    x = np.array(row["theta"], float)
    params = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    (raw, partial, q, J, L), m = boundary_derivatives(env, prob, params)
    models = {
        "frozen": partial,
        "field_only": partial + L[:, :1] @ J[:1],
        "ABCD": partial + L @ J[[0, 3, 4]],
        "full": partial + L @ J[:3],
    }

    def evaluate(z):
        t = torch.tensor(z, dtype=torch.float64)
        f, s, m = prob._fitness_and_metrics(t)
        return np.array([f.item(), *(a.item() for a in s)]), m["invalid_fraction"]

    rng = np.random.default_rng(4321)
    vectors = rng.normal(size=(ndirs, 37))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    corr = (models["full"][0] - partial[0]) * scale
    vectors = np.vstack([vectors, corr / np.linalg.norm(corr)])
    vectors *= scale
    proj = {k: (vectors @ G.T).tolist() for k, G in models.items()}
    runs = []
    for h in (1.0e-5, 1.0e-6, 1.0e-7):
        truth = []
        mask = []
        for v in vectors:
            fp, vp = evaluate(x + h * v)
            fm, vm = evaluate(x - h * v)
            truth.append((fp - fm) / (2 * h))
            mask.append(max(abs(vp - m["invalid_fraction"]), abs(vm - m["invalid_fraction"])) < 1.0e-12)
        ok = np.array(mask)
        t = np.array(truth)
        errors = {}
        for name, p in proj.items():
            d = np.array(p)[ok] - t[ok]
            if any(ok):
                errors[name] = dict(
                    absolute=np.abs(d).max(axis=0).tolist(),
                    relative=(
                        np.linalg.norm(d, axis=0) / np.maximum(1e-16, np.linalg.norm(t[ok], axis=0))
                    ).tolist(),
                )
        runs.append(dict(h=h, fd=t.tolist(), constant_invalid_count=mask, errors=errors))
    return dict(
        fitness=raw.tolist(),
        metrics=m,
        boundaries=q.tolist(),
        boundary_jacobian=J.tolist(),
        partials=L.tolist(),
        gradients={k: v.tolist() for k, v in models.items()},
        directional=proj,
        directions=vectors.tolist(),
        tests=runs,
    )


def main(tag="r5ast_hlResponse", names="sixlet_hl_0,sweep_0,fnum_0"):
    assert tag.startswith("r5ast_hl") and tag.replace("_", "").isalnum()
    rows = cases()
    t0, wall = time.process_time(), time.monotonic()
    env = prepare_program(rows["sixlet_hl_0"]["lens_geometry"])
    prob = refined_program(env)
    # Isolate derivative omissions from low-precision quantization.
    prob._fitness_unit_disk = prob._fitness_unit_disk.double()
    counts = count_optics(env)
    result = {}
    for name in names.split(","):
        result[name] = investigate(env, prob, rows[name])
        print(
            name,
            [
                (
                    a["h"],
                    a["errors"].get("frozen", {}).get("relative"),
                    a["errors"].get("full", {}).get("relative"),
                )
                for a in result[name]["tests"]
            ],
        )
        payload = dict(
            author_rev=REV,
            dl_rev=DLREV,
            results=result,
            counts=dict(counts),
            cpu_s=time.process_time() - t0,
            wall_s=time.monotonic() - wall,
            cuda_initialized=env.torch.cuda.is_initialized(),
        )
        assert not payload["cuda_initialized"]
        Path("runs/" + tag + ".json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
