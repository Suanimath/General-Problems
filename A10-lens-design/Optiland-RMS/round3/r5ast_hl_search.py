"""Serial, CPU-only source replay. Runs the original seeder, GridArchive, gradient
normalization, offspring, CMA-ES update and restart decisions. In-memory logging
replaces original render, checkpoint and multi-process I/O code.
"""

import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace as NS
from collections import Counter
import numpy as np
from r5ast_hl_audit import REV, DLREV, cases
from r5ast_hl_runtime import prepare_program


class Output:
    def __init__(self):
        self.history = []
        self.completed = 0

    def trajectory_logger(self):
        return self

    def log(self, **kw):
        self.history.append(kw)

    def config_hash(self, cfg):
        return "cpu_replay"

    def save_checkpoint(self, data):
        self.completed = data.completed_evaluations

    def save_archive_pickle(self, *args, **kw):
        pass

    save_archive_cells = save_archive_plot = save_archive_plot_filtered = save_archive_pickle


def engine(env):
    hl = env.hl
    prefix = "optical_rl.qd.lensmega."
    ckpt = hl.fresh("optical_rl.qd._checkpoint")
    ckpt.INSERT_NONE = 0
    ckpt.INSERT_REPLACED = 1
    ckpt.INSERT_NEW = 2
    for name in ("NONE", "REPLACED", "NEW"):
        assert f"INSERT_{name}: int = {getattr(ckpt, 'INSERT_' + name)}" in hl.source(
            "optical_rl/qd/_checkpoint.py"
        )
    hl.fresh(prefix + "archive", True)
    archive = hl.module(prefix + "archive.grid").GridArchive
    emitter = hl.module("optical_rl.qd._cma").GradientCoefficientCMA
    seed = hl.extract(
        "optical_rl/qd/lensmega/core/seeder.py",
        ("__init__", "_evaluate_many", "seed_archive"),
        dict(np=np),
        owner="Seeder",
    )
    seed = type("Seeder", (), seed)
    factory = hl.extract(
        "optical_rl/qd/lensmega/run.py",
        ("_build_archive", "_build_emitter"),
        dict(np=np, GridArchive=archive, GradientCoefficientCMA=emitter),
    )
    helpers = env.m["problem.tracing"]
    th = hl.extract(
        "optical_rl/qd/lensmega/core/lineage.py", ("theta_hash",), dict(np=np, hashlib=hashlib)
    )
    runner = hl.extract(
        "optical_rl/qd/lensmega/core/runner.py",
        ("__init__", "_normalized_gradients", "run"),
        dict(
            np=np,
            math=math,
            time=time,
            INSERT_NONE=0,
            INSERT_REPLACED=1,
            INSERT_NEW=2,
            now_iso=lambda: "cpu",
            CMAMEGACheckpoint=NS,
            theta_to_unit=helpers.theta_to_unit,
            unit_to_theta=helpers.unit_to_theta,
            **th,
        ),
        owner="CMAMEGARunner",
    )
    runner["_render_diverse_grid"] = lambda self: None
    return seed, type("CMAMEGARunner", (), runner), factory


def count_optics(env):
    ctr = Counter()
    old = env.GeoLens.trace

    def record(self, ray, *args, **kw):
        ctr["trace"] += 1
        count = ray.o.numel() // 3
        ctr["pupil_rays" if count == 32 else "objective_rays"] += count
        return old(self, ray, *args, **kw)

    env.GeoLens.trace = record
    return ctr


def main(tag="r5ast_hlSearch", seeds="-72", steps="5", seed="42"):
    assert tag.startswith("r5ast_hl") and tag.replace("_", "").isalnum()
    t0, wall = time.process_time(), time.monotonic()
    env = prepare_program(cases()["sixlet_hl_0"]["lens_geometry"])
    Seeder, Runner, factory = engine(env)
    prob = env.prob
    cfg = NS(**{k: NS(**v) for k, v in env.cfg.items()})
    cfg.io.elite_fitness_threshold = None
    cfg.io.log_gradients = False
    cfg.io.log_seed_accepts = False  # Suppress per-seed stdout only.
    cfg.io.checkpoint_every = 0
    cfg.io.device = "cpu"
    cfg.algorithm.cma_seed = int(seed)
    cfg.algorithm.iterations = int(steps) * cfg.algorithm.population_size
    n0 = cfg.algorithm.seed_count
    cfg.algorithm.seed_count = abs(int(seeds))
    rows = []
    ctr = count_optics(env)
    if int(seeds) < 0:
        assert abs(int(seeds)) <= n0
        sample = prob.sample_theta
        prob.sample_theta = lambda n, seed: sample(n0, seed=seed)[:n]

    def now():
        return dict(cpu_s=time.process_time() - t0, wall_s=time.monotonic() - wall, counts=dict(ctr))

    out = Output()
    original = prob.evaluate

    def counted(theta, with_grads=True):
        ctr["calls"] += 1
        if with_grads:
            ctr["parents"] += 1
        r = original(theta, with_grads=with_grads)
        if r.metrics.get("rejected", 0.0):
            ctr["rejected"] += 1
        row = dict(
            parent=with_grads,
            theta=r.theta.tolist(),
            fitness=r.fitness,
            measures=r.measures.tolist(),
            metrics=r.metrics,
        )
        if with_grads:
            row["grads"] = {k: v.tolist() for k, v in r.grads.items()}
        rows.append(row)
        if ctr["calls"] % 100 == 0:
            print("eval", ctr["calls"], now())
        return r

    prob.evaluate = counted
    archive = factory["_build_archive"](cfg)
    cma = factory["_build_emitter"](cfg, prob.descriptor.dim)
    seeder = Seeder(cfg.algorithm, cfg.archive, cfg.io)
    updates = []
    oldtell = cma.tell

    def tell(coeff, scores):
        oldtell(coeff, scores)
        updates.append(
            dict(
                coefficients=coeff.tolist(),
                scores=[float(q) if np.isfinite(q) else None for q in scores],
                mean=cma.mean.tolist(),
                cov=cma.C.tolist(),
                sigma=cma.sigma,
            )
        )

    cma.tell = tell
    runner = Runner(
        problem=prob,
        descriptor=prob.descriptor,
        archive=archive,
        emitter=cma,
        seeder=seeder,
        outputs=out,
        cfg=cfg,
    )
    setup = now()
    init = seeder.seed_archive(prob, archive)
    assert archive.cells
    seeded = now()
    before = archive.stats()
    summary = runner.run()
    finished = now()
    assert runner.completed == out.completed == cfg.algorithm.iterations
    assert (
        len(updates) == int(steps)
        and len(rows) == cfg.algorithm.seed_count + runner.completed + ctr["parents"]
    )
    best = max(archive.cells.values(), key=lambda r: r.fitness)
    print("setup", setup, "seed", seeded, init, "start", before)
    print("finished", finished, summary, "best", best.metrics)
    info = dict(
        author_rev=REV,
        dl_rev=DLREV,
        torch=env.torch.__version__,
        np=np.__version__,
        device="cpu",
        source_files_HL=env.hl.used,
        source_files_DL=env.dl.used,
        setup=setup,
        seeded=seeded,
        finished=finished,
        seed=int(seed),
        generation_count=int(steps),
        lhs_full_size=n0 if int(seeds) < 0 else int(seeds),
        lhs_evaluated=abs(int(seeds)),
        initial=init,
        best_initial=before,
        final=summary,
        best=best.theta.tolist(),
        history=out.history,
        cma=updates,
        rows=rows,
        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cuda_initialized=env.torch.cuda.is_initialized(),
    )
    assert not info["cuda_initialized"]
    Path("runs/" + tag + ".json").write_text(json.dumps(info, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
