"""Re-evaluate independent raw arrays, with the first audit's pinned CPU JAX and FP64 primitives."""

from functools import lru_cache
import numpy as np

from contract import (BASES, GRIDS, HERE, METHODS, OLD, SEEDS, SOLVERS, digest, gate, identity,
                      name, nominal, prior, read, require, stages)


field = prior("fields")
require(field.SOLVERS == SOLVERS and field.HERE == HERE, "wrong field replay registry")


@lru_cache(maxsize=100)
def retained(m, n):
    """Spectral support of retained velocity, including the separately evolved mean."""
    require(m in METHODS and n in GRIDS, "unsupported grid")
    size = nominal(m, n)[1]
    i, j, layer, _ = field.frequencies(n)
    if m in OLD or METHODS[m]["rule"] == "grid":
        return (2*layer < n) & (3*layer < size)
    tenths = round(10*METHODS[m]["width"])
    return (2*layer < n) & (900*(i*i+j*j) < 2*(tenths*size)**2)


def support_diagnostic(x, label, seed, n, t, inputs, diagnostics):
    mean, _, energy, gradient = field.spectrum(x)
    rms = max(float(energy.sum())**.5, 1.e-30)
    start = inputs[n][seed]
    drift = field.norm(mean-np.asarray(start["mean"])*np.exp(-.1*t))/start["rms_speed"]
    values = dict(mean_gap=drift, longitudinal=float(gradient.sum())**.5/rms)
    if label in METHODS:
        outside = ~retained(label, n)
        values["outside_support"] = float(energy[outside].sum())**.5/rms
    row = diagnostics.setdefault(label, {}).setdefault(n, dict(finite_before_failure=0))
    row["finite_before_failure"] += 1
    for k, v in values.items():
        row[k] = max(row.get(k, 0.), v)


def check_budget():
    proof = read(HERE/"synthetic_budget.json")
    require(proof["synthetic"] and proof["jax"] == "0.10.0", "wrong synthetic traces")
    for n in GRIDS:
        rows = proof["traces"][str(n)]
        require(set(rows["upstream"]) == set(BASES) and set(rows["custom"]) == set(METHODS),
                ("trace inventory", n))
        for m, trace in rows["custom"].items():
            rhs, side, core, both = nominal(m, n)
            expected = [stages(m, i*(25*n//16)) for i in range(1, 5)]
            require(trace["cumulative_rhs"] == expected and expected[-1] == rhs
                    and (trace["quadrature"], trace["core"], trace["with_io"]) == (side, core, both),
                    ("incorrect synthetic FFT count", m, n))
    return proof


def reload(bundle, pins, header, files, outputs):
    gate(bundle)
    require(digest(bundle.reference) == bundle.expected_reference, "invalid upstream target SHA")
    proof = check_budget()
    api = field.Official(bundle.source, pins)
    targets, inputs, operators, support = {}, {}, {}, {}
    gaps = dict(initial_relative=0., coarse_relative=0., raw_to_fp64_error=0., packed_to_fp64_error=0.)
    with np.load(bundle.reference, allow_pickle=False) as src:
        require(np.array_equal(src["horizon_times"], np.arange(1, 5)), "horizons")
        for s in SEEDS:
            initial = src[f"initial_{s}"]
            y = targets[s] = src[f"truth_{s}"]
            field.check_array(initial, (128, 128, 1, 2), s)
            field.check_array(y, (4, 64, 64, 1, 2), s)
            require(np.isfinite(initial).all() and np.isfinite(y).all() and all(field.norm(q) for q in y),
                    "invalid reference")
            entry = header["ids"][str(s)]
            require(identity(initial) == entry["raw"] and set(entry["grids"]) == set(map(str, GRIDS)),
                    ("raw initial inventory", s))
            for n in GRIDS:
                path = bundle.cache/f"v0-{n}-{s}.npy"
                expected = entry["grids"][str(n)]
                require(digest(path) == expected["file"], ("initial file", s, n))
                x = np.load(path, allow_pickle=False)
                field.check_array(x, (n, n, 1, 2), (n, s))
                require(identity(x) == expected["array"] == identity(api.resample(initial, n)),
                        ("upstream initial mismatch", s, n))
                diff = field.discrepancy(x, field.project(initial, n))
                gaps["initial_relative"] = max(gaps["initial_relative"], diff)
                inputs.setdefault(n, {})[s] = field.initial_characteristics(x)
                inputs[n][s].pop("custom_projection")  # the old square cutoff does not apply here
                args = api.arguments(x)
                require(operators.setdefault(n, args) == args, "seed-dependent forcing")
                for m, t in proof["traces"][str(n)]["upstream"].items():
                    require(args["forcing_digest"] == t["force_sha256"] and
                            all(args[k] == t[k] for k in ("every", "steps")),
                            ("wrong upstream arguments", m, n))

    scores, alternate, failures = {}, {}, []
    for (m, n, s), (expected_sha, expected_finite) in sorted(outputs.items()):
        key = name(m, n, s)
        path = bundle.cache/key
        require(digest(path) == files[key], ("prediction file hash", key))
        raw = np.load(path, allow_pickle=False)
        field.check_array(raw, (4, n, n, 1, 2), key)
        require(identity(raw) == expected_sha and bool(np.isfinite(raw).all()) == expected_finite,
                ("raw prediction differs from timed output", key))
        coarse = np.stack([api.resample(v, 64) for v in raw])
        errors, high, failure = [], [], None
        for t, (v, w, truth) in enumerate(zip(raw, coarse, targets[s], strict=True), 1):
            if failure is None and not np.isfinite(v).all():
                failure = f"solver output is not finite at t = {t}"
                failures.append(dict(solver=m, grid=n, seed=s, first_bad=t))
            if failure:
                errors.append(2.)
                high.append(2.)
                continue
            support_diagnostic(v, m, s, n, t, inputs, support)
            alt = field.project(v, 64)
            delta = field.discrepancy(w, alt)
            error = api.error(w, truth)
            hi, packed = field.double_error(alt, truth), field.double_error(w, truth)
            gaps["coarse_relative"] = max(gaps["coarse_relative"], delta)
            gaps["raw_to_fp64_error"] = max(gaps["raw_to_fp64_error"], abs(hi-error))
            gaps["packed_to_fp64_error"] = max(gaps["packed_to_fp64_error"], abs(packed-error))
            errors.append(error)
            high.append(hi)
        scores[m, n, s] = dict(errors=errors, id=expected_sha, failure=failure, coarse=identity(coarse))
        alternate[m, n, s] = dict(errors=high, failure=failure)
    require(gaps["raw_to_fp64_error"] < 6.e-6, ("FP64 recheck", gaps))
    checks = dict(failures=failures, max_difference=gaps, official_jax=api.version,
                  arguments=operators, inputs=inputs, output_characteristics=support)
    return scores, alternate, targets, checks, api
