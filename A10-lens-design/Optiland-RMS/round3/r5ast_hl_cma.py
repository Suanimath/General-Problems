"""Coefficient-space audit with a fixed-ranking test and optional author scores."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from r5ast_hl_audit import ROOT, REV
from r5ast_hl_runtime import Review
from r5_mega import Emitter


def test(legacy, kind, *, raw=None, ranks=None, seed=42):
    p = 24

    def new():
        return legacy(dim=3, seed=seed, sigma=0.5, population_size=p)

    orig, reflected = new(), new()
    source = orig.ask(p)
    other = reflected.ask(p)
    np.testing.assert_array_equal(source, other)
    if raw is not None:
        np.testing.assert_array_equal(source, np.asarray(raw))
    candidate = source.copy()
    candidate[:, 0] = np.abs(candidate[:, 0])
    local = Emitter(n=3, p=p)
    local.s = 0.5
    trace = local.sample(np.diag([-1.0, 1.0, 1.0]), np.random.default_rng(seed))
    np.testing.assert_allclose(trace, candidate, rtol=0.0, atol=1.0e-14)
    if ranks is None:
        ranks = np.full(p, -np.inf) if kind == "all_rejected" else -np.arange(p, dtype=float)
    order = np.argsort(-ranks, kind="stable")
    orig.tell(source, ranks)
    reflected.tell(candidate, ranks)
    local.select(order)

    def stats(alg):
        return dict(mean=alg.mean.tolist(), cov=alg.C.tolist(), sigma=alg.sigma)

    return dict(
        kind=kind,
        seed=seed,
        first_batch_max_abs_error=np.max(abs(trace - candidate)),
        source=stats(orig),
        folded=stats(reflected),
        local=dict(mean=local.a.tolist(), cov=local.C.tolist(), sigma=local.s),
        folded_local_delta_mean=float(np.max(abs(reflected.mean - local.a))),
        folded_local_delta_cov=float(np.max(abs(reflected.C - local.C))),
        source_local_delta_mean=float(np.max(abs(orig.mean - local.a))),
        source_local_delta_cov=float(np.max(abs(orig.C - local.C))),
        first_channel_negative=int((source[:, 0] < 0).sum()),
        elite_negative=int((source[order[: p // 2], 0] < 0).sum()),
    )


def main(tag="r5ast_hlCMA", replay=None):
    assert tag.startswith("r5ast_hl") and tag.replace("_", "").isalnum()
    hl = Review(ROOT, REV)
    for name in ("optical_rl", "optical_rl.qd"):
        hl.fresh(name, True)
    legacy = hl.module("optical_rl.qd._cma").GradientCoefficientCMA
    rows = [test(legacy, "all_rejected"), test(legacy, "fixed_order")]
    if replay:
        D = json.loads(Path("runs/" + replay + ".json").read_text())
        first = D["cma"][0]
        score = np.array([x if x is not None else -np.inf for x in first["scores"]])
        record = test(
            legacy, "actual_generation", raw=first["coefficients"], ranks=score, seed=D["seed"]
        )
        np.testing.assert_array_equal(record["source"]["mean"], first["mean"])
        rows.append(record)
    for row in rows:
        print(
            row["kind"],
            "n neg",
            row["elite_negative"],
            "source",
            row["source"]["mean"],
            "local",
            row["local"]["mean"],
            "cov delta",
            row["source_local_delta_cov"],
        )
    meta = dict(
        author_rev=REV,
        source=hl.used,
        local_sha256=hashlib.sha256(Path("r5_mega.py").read_bytes()).hexdigest(),
        rows=rows,
        replay=replay,
    )
    Path(f"runs/{tag}.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
