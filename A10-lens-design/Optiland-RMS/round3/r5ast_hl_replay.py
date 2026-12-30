"""CPU replay of public HyperLens sixlets and raw Fig. 5 endpoints."""

import dataclasses
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from r5ast_hl_audit import REV, DLREV, F, cases, spot_stats
from r5ast_hl_runtime import prepare_program


def refined_program(env):
    names = ("efl_penalty_weight", "intersect_penalty_weight", "invalid_penalty_weight", "field_weights")
    cfg = dataclasses.replace(env.prob.cfg, **{name: env.cfg["io"]["refine_" + name] for name in names})
    problem = type(env.prob)(cfg, type(env.prob.descriptor)(seidel_terms=("S2", "S3")))
    problem._ensure_backend()
    return problem


def compare_scores(prob, data, grad):
    result = prob.evaluate(np.array(data["theta"]), with_grads=grad)
    m = result.metrics
    observed = 1.0e3 * m["rms_spot"]
    diff = [m[f"seidel_S{k}"] - data[f"S_{k}"] for k in range(1, 6)]
    out = dict(
        reported_um=data["refined_RMS_um"],
        observed_um=observed,
        delta_um=observed - data["refined_RMS_um"],
        fitness=result.fitness,
        fitness_delta=result.fitness - data["refined_fitness"],
        metrics=m,
        efl_delta_mm=m["efl_actual"] - data["efl_mm"],
        fnum_delta=m["fnum_actual"] - data["fnum_actual"],
        seidel_errors=diff,
    )
    if "invalid_fraction" in data:
        out["invalid_delta"] = m["invalid_fraction"] - data["invalid_fraction"]
    if grad:
        out["grads"] = {k: v.tolist() for k, v in result.grads.items()}
    return out


def compare_plot(env, data, expected):
    """Use published Fig. 5 geometry, including renderer focal length and static local apertures."""
    torch = env.torch
    dtype = torch.get_default_dtype()
    templ = env.prob.template
    apply = env.hl.extract(
        "optical_rl/qd/render_lensmega_archive.py", ("_apply_theta_full_dof",), dict(np=np, torch=torch)
    )["_apply_theta_full_dof"]
    plot = env.hl.extract(
        "scripts_throwaway/fig5_extract.py", ("compute_spot_endpoints",), dict(np=np, torch=torch)
    )["compute_spot_endpoints"]
    cfg = env.prob.cfg
    g = data["lens_geometry"]
    try:
        lens = env.GeoLens(filename=cfg.lens_path, device="cpu")
        lens.foclen = g["foclen_mm"]
        lens.post_computation = lambda: None
        apply(
            lens,
            np.array(data["theta"]),
            template=templ,
            free_curvature_indices=cfg.free_curvature_indices,
            free_gap_indices=cfg.free_gap_indices,
            variable_flange=True,
            variable_materials=True,
            free_material_indices=cfg.free_material_indices,
            device="cpu",
        )
        d_err = max(
            [abs(float(s.d) - r["d"]) for s, r in zip(lens.surfaces, g["surfaces"])]
            + [abs(float(lens.d_sensor) - g["d_sensor_mm"])]
        )
        c_err = max(
            abs(float(getattr(s, "c", 0)) - (r["c"] or 0.0))
            for s, r in zip(lens.surfaces, g["surfaces"])
        )
        r_err = max(abs(float(s.r) - r["r"]) for s, r in zip(lens.surfaces, g["surfaces"]))
        obs = plot(lens, cfg, cfg, num_rays=256)
    finally:
        torch.set_default_dtype(dtype)
    valid = np.isfinite(obs[..., 0])
    reference = np.isfinite(expected[..., 0])
    diffs = (obs[valid & reference].astype(float) - expected[valid & reference]) * 1.0e3
    return dict(
        valid=int(valid.sum()),
        mask_errors=int((valid != reference).sum()),
        d_max_mm=d_err,
        c_max_invmm=c_err,
        r_max_mm=r_err,
        xy_max_error_um=float(abs(diffs).max()),
        xy_scalar_rms_error_um=float(np.sqrt(np.mean(diffs**2))),
        invalid_fraction=1.0 - float(valid.mean()),
        replay=spot_stats(obs),
    )


def main(tag="r5ast_hlReplay", limit="99"):
    assert tag.startswith("r5ast_hl") and tag.replace("_", "").isalnum()
    t0, wall = time.process_time(), time.monotonic()
    rows = cases()
    env = prepare_program(rows["sixlet_hl_0"]["lens_geometry"])
    prob = refined_program(env)
    from r5ast_hl_search import count_optics
    counts = count_optics(env)
    t1 = time.process_time()
    entries = {}
    info = dict(
        author_rev=REV,
        dl_rev=DLREV,
        torch=env.torch.__version__,
        np=np.__version__,
        device="cpu",
        source_files_HL=env.hl.used,
        source_files_DL=env.dl.used,
        setup_s=t1 - t0,
        entries=entries,
    )
    with np.load(F / "spot_diagrams.npz", allow_pickle=False) as saved:
        for i, (key, d) in enumerate(rows.items()):
            if i >= int(limit):
                break
            counts["evaluations"] += 2
            counts["gradient_evaluations"] += int(i == 0) * 2
            training = compare_scores(env.prob, d, i == 0)
            refined = compare_scores(prob, d, i == 0)
            obj = dict(training=training, refined=refined)
            entries[key] = obj
            print(
                key,
                "reported",
                round(d["refined_RMS_um"], 8),
                "replay",
                round(refined["observed_um"], 8),
                "F/# delta",
                f"{refined['fnum_delta']:.5g}",
                "delta",
                f"{refined['delta_um']:.5g}",
            )
            if key in saved:
                counts["figure_traces"] += 1
                obj["plot"] = plot = compare_plot(env, d, saved[key])
                print("plot", key, plot["mask_errors"], plot["xy_max_error_um"])
            info.update(
                counts=dict(counts),
                cpu_s=time.process_time() - t0,
                wall_s=time.monotonic() - wall,
                maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cuda_initialized=env.torch.cuda.is_initialized(),
            )
            Path("runs/" + tag + ".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    assert entries and not info["cuda_initialized"]
    print("Max RMS difference (um)", max(abs(e["refined"]["delta_um"]) for e in entries.values()))


if __name__ == "__main__":
    main(*sys.argv[1:])

