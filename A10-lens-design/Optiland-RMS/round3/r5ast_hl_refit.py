"""Replay the public stability protocol and inspect one LBFGS step.

Reconstruction uses existing published theta rather than unreleased raw elites.
The optional short run does not represent an original 100-step optimization.
"""

import copy
import dataclasses
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS
import numpy as np
from r5ast_hl_audit import REV, DLREV, ROOT, cases, load
from r5ast_hl_runtime import prepare_program
from r5ast_hl_search import count_optics
from r5ast_hl_replay import refined_program


def restore(env):
    factory = env.hl.extract(
        "optical_rl/qd/lensmega/run.py",
        ("_build_descriptor", "_build_problem"),
        dict(
            np=np,
            SeidelDescriptor=type(env.prob.descriptor),
            LensProblemConfig=type(env.prob.cfg),
            FullDOFLensProblem=type(env.prob),
        ),
    )
    program = env.hl.extract(
        "sa_ga_refine_baseline.py",
        ("stability_basin", "lbfgs_refine_one"),
        dict(np=np, torch=env.torch, time=time, copy=copy, **factory),
    )
    cfg = NS(**{k: NS(**v) for k, v in env.cfg.items()})
    cfg.problem = NS(**dataclasses.asdict(env.prob.cfg))
    cfg.io.device = "cpu"
    return cfg, program


def main(tag="r5ast_hlRefit", mode="both", steps="1", limit="2"):
    assert tag.startswith("r5ast_hl") and tag.replace("_", "").isalnum()
    assert mode in ("both", "stability", "lbfgs")
    rows = cases()
    t0, wall = time.process_time(), time.monotonic()
    env = prepare_program(rows["sixlet_hl_0"]["lens_geometry"])
    cfg, prog = restore(env)
    weights = cfg.io
    prob = refined_program(env)
    counts = count_optics(env)
    lo, hi = env.prob.theta_bounds.T
    counter = NS(refine_evals=0, stability_evals=0, stage_timings={"refine": 0.0, "stability": 0.0})
    stable = []
    info = dict(
        author_rev=REV,
        dl_rev=DLREV,
        source_files_HL=env.hl.used,
        source_files_DL=env.dl.used,
        torch=env.torch.__version__,
        np=np.__version__,
        device="cpu",
        mode=mode,
        stability=stable,
    )

    def snapshot():
        info.update(
            raw_counter=vars(counter),
            calls=dict(counts),
            cpu_s=time.process_time() - t0,
            wall_s=time.monotonic() - wall,
            maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            cuda_initialized=env.torch.cuda.is_initialized(),
        )
        Path("runs/" + tag + ".json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")

    if mode in ("both", "stability"):
        paths = sorted(ROOT.glob("figures/sixlet_top4_designs_json/design_*.json"))
        paths += sorted(ROOT.glob("fnum4_designs/sixlet_fnum4_*.json"))
        for path in paths[: int(limit)]:
            data = load(path)["design"]
            theta = np.array(data["theta"])
            a = prog["stability_basin"](
                cfg,
                theta,
                lo,
                hi,
                data["refined_fitness"],
                int(weights.refine_stability_samples),
                float(weights.refine_stability_perturbation),
                counter,
            )
            q = data["stability"]
            delta = {k: a[k] - q[k] for k in a}
            record = dict(source=path.name, observed=a, expected=q, difference=delta)
            print("stability", path.name, delta, flush=True)
            stable.append(record)
            snapshot()
    if mode in ("both", "lbfgs"):
        names = (
            "refine_efl_penalty_weight",
            "refine_invalid_penalty_weight",
            "refine_intersect_penalty_weight",
            "refine_fnum_penalty_weight",
            "refine_field_weights",
            "refine_lbfgs_lr",
            "refine_converge_tol",
        )
        kwargs = {k: getattr(weights, k) for k in names}
        # Exactly one disclosed small perturbed start. No published start for
        # the full refinement is implied, so compare self-consistency only.
        x = np.array(rows["sixlet_hl_0"]["theta"])
        x[24] = min(hi[24], x[24] + 0.1)
        start = prob.evaluate(x, with_grads=False)
        r = prog["lbfgs_refine_one"](
            cfg, x, lo, hi, **kwargs, refine_lbfgs_max_steps=int(steps), counter=counter
        )
        end = prob.evaluate(r["theta"], with_grads=False)
        r["theta"] = r["theta"].tolist()
        info["lbfgs"] = dict(
            start=x.tolist(),
            start_fitness=start.fitness,
            source_return=r,
            actual=end.fitness,
            delta_start=r["refined_fitness"] - start.fitness,
            delta_end=r["refined_fitness"] - end.fitness,
            start_rms_um=start.metrics["rms_spot"] * 1.0e3,
            rerated_rms_um=end.metrics["rms_spot"] * 1.0e3,
        )
        print("initial, returned, rerated", start.fitness, r["refined_fitness"], end.fitness)
        snapshot()
    assert not info["cuda_initialized"]


if __name__ == "__main__":
    main(*sys.argv[1:])
