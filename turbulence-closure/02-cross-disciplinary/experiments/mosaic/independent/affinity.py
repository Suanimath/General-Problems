"""Report single-core JAX resampling differences after exact verification in the scoring environment."""

import argparse
import json
import os
from pathlib import Path

from verify import sensitivity
from aggregate import additional_ratios, statistics
from contract import (Bundle, GRIDS, HERE, SEEDS, SOLVERS, digest, gate, identity,
                      metadata, name, read, require, verify_sources)
from fields import Official, np, norm


def difference(actual, original):
    require(actual.shape == original.shape and actual.dtype == original.dtype == np.float32,
            "array shape or dtype")
    if identity(actual) == identity(original):
        return None
    ok = np.isfinite(original)
    require(np.array_equal(np.isfinite(actual), ok) and
            np.array_equal(actual[~ok], original[~ok], equal_nan=True), "nonfinite pattern changed")
    d = actual[ok].astype(float)-original[ok]
    different_bits = actual.view(np.uint32) != original.view(np.uint32)
    return dict(changed_elements=int(np.count_nonzero(d)), max_abs=float(abs(d).max(initial=0.)),
                nan_bits=int(np.count_nonzero(np.isnan(original) & different_bits)),
                signed_zeros=int(np.count_nonzero((actual == 0) & (original == 0) & different_bits)),
                relative=norm(d)/max(1.e-30, norm(original[ok])))


def compare(bundle):
    hashes = gate(bundle)
    exact = read(HERE/"verification.json")
    require(exact["verified"] and exact["final_hashes"] == hashes, "strict verification missing or stale")
    require(len(os.sched_getaffinity(0)) == 1 and len(exact["cpu_affinity"]) > 1,
            "rerun verify.py on original affinity, affinity.py on one core")
    pins = verify_sources(bundle)
    h, _, files, clocks, outputs, _ = metadata(bundle, pins)
    require(digest(bundle.reference) == bundle.expected_reference, "changed reference")
    assessment = read(bundle.out/"assessment.json")
    packed = bundle.out/"scored_fields.npz"
    require(assessment["fields"] == digest(packed) and assessment["forecast"] == hashes["complete.json"],
            "changed score pack")
    api = Official(bundle.source, pins)
    targets = {}
    changes = {"initial": {}, "frame": {}, "error": {}, "error_given_original_projection": {}}
    with np.load(bundle.reference, allow_pickle=False) as src:
        for s in SEEDS:
            raw = src[f"initial_{s}"]
            require(identity(raw) == h["ids"][str(s)]["raw"], "raw input hash")
            targets[s] = src[f"truth_{s}"]
            for n in GRIDS:
                path = bundle.cache/f"v0-{n}-{s}.npy"
                entry = h["ids"][str(s)]["grids"][str(n)]
                orig = np.load(path, allow_pickle=False)
                require(identity(orig) == entry["array"] and digest(path) == entry["file"], "input hashes")
                delta = difference(api.resample(raw, n), orig)
                if delta:
                    changes["initial"][path.name] = delta

    original, alternative = {}, {}
    invalid = 0
    with np.load(packed, allow_pickle=False) as data:
        for m in SOLVERS:
            for n in GRIDS:
                for s in SEEDS:
                    file = name(m, n, s)
                    path = bundle.cache/file
                    raw = np.load(path, allow_pickle=False)
                    obs = assessment["scores"][file]
                    coarse = data[file[:-4]]
                    require(digest(path) == files[file] and identity(raw) == obs["id"]
                            == outputs[m, n, s][0] and obs["coarse"] == identity(coarse),
                            ("raw or coarse SHA", file))
                    errors = []
                    failure = None
                    for i, (v, t, a) in enumerate(zip(raw, targets[s], coarse, strict=True), 1):
                        field = api.resample(v, 64)
                        delta = difference(field, a)
                        tag = f"{file[:-4]}/t{i}"
                        if delta:
                            changes["frame"][tag] = delta
                        if failure is None and not np.isfinite(v).all():
                            failure = f"solver output is not finite at t = {i}"
                        if failure is not None:
                            invalid += 1
                        e = api.error(field, t) if failure is None else 2.
                        same_field = api.error(a, t) if failure is None else 2.
                        old = obs["errors"][i-1]
                        if e != old:
                            changes["error"][tag] = e-old
                        if same_field != old:
                            changes["error_given_original_projection"][tag] = same_field-old
                        errors.append(e)
                    require(failure == obs["failure"], ("failure changed", file))
                    original[m, n, s] = obs
                    alternative[m, n, s] = dict(errors=errors, failure=failure)
    old = statistics(original, clocks)
    new = statistics(alternative, clocks)
    effects = sensitivity(old, new)
    effects["per_seed_t4_rank_flips"] = [v for v in effects["decisions_changed"] if "seed_t4" in v]
    effects["secondary_ratio_same_reached_pairs"] = (
        {(m, ref) for m, q in additional_ratios(old[3], old[2]).items() for ref in q} ==
        {(m, ref) for m, q in additional_ratios(new[3], new[2]).items() for ref in q})
    summary = dict()
    for group, rows in changes.items():
        item = dict(count=len(rows))
        if group in ("initial", "frame"):
            for k in ("max_abs", "relative"):
                item[k] = max((x[k] for x in rows.values()), default=0.)
            for k in ("changed_elements", "nan_bits", "signed_zeros"):
                item[k+"_records"] = sum(row[k] != 0 for row in rows.values())
        else:
            item["max_abs"] = max(map(abs, rows.values()), default=0.)
        summary[group] = item
    require(gate(bundle) == hashes, "result changed during audit")
    return dict(strict_affinity=exact["cpu_affinity"], alternate_affinity=sorted(os.sched_getaffinity(0)),
                hashes=hashes, jax=api.version, initial_count=12, frame_count=576,
                failure_penalty_frames=invalid, summary=summary, effects=effects, changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--save", action="store_true")
    options = parser.parse_args()
    report = compare(Bundle.production(options.work))
    if options.save:
        destination = HERE/"affinity.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        temporary.replace(destination)
    print(json.dumps({k: v for k, v in report.items() if k != "changes"}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
