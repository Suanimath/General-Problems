"""Offline CPU audit, using only the third-round registration and finalized archives."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="false",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
from bridge import previous, reuse
from contract import (BASES, CALLS, GRIDS, HERE, METHODS, PRIMARY, RUNS, SOLVERS, TRIALS, digest,
                      name, metadata, require)

second = previous("verify")
save = second.save
check_public = reuse(second.compare_main, {2304: CALLS})
counts = {24: len(SOLVERS), 96: len(SOLVERS)*len(GRIDS), 288: RUNS, 2304: CALLS,
          428: (len(METHODS)*(len(BASES)+3)-3)*len(GRIDS), 192: len(SOLVERS)*len(TRIALS)}


def run(bundle):
    proof = {}

    def evidence(bundle, pins):
        records = metadata(bundle, pins)
        inputs, _, files, clocks, outputs, _ = records
        for (m, n, s), (h, _) in outputs.items():
            proof[m, n, s] = dict(input_sha256=inputs["ids"][str(s)]["grids"][str(n)]["array"],
                                  field_sha256=h, file_sha256=files[name(m, n, s)],
                                  identical_calls=len(clocks[m, n, s]))
        return records

    compute = reuse(second.run, counts, compare_main=check_public, metadata=evidence)
    report, extra = compute(bundle)
    report["designated_reference"] = ref = "fourier"
    main = report["main_results"][ref]
    cost, grid = main["cost"], main["grid64"]
    require((report["primary"], cost["base"], grid["base"]) == (PRIMARY, ref, ref) and
            (grid["candidate_with_io"], grid["reference_allowance"],
             grid["reference_peer_with_io"]) == (3322, 4000, 4035), "registered contrast")
    passed = cost["candidate_gate"] and cost["reference_gate"]
    main["registered"] = dict(both_forward_checks=passed, cost_if_candidate_checked=cost["registered_conditions"],
        grid64_if_candidate_checked=grid["simultaneous_and_gate"],
        cost_with_both_checks=cost["both_checks_and_lower"], grid64_with_both_checks=passed and grid["simultaneous"],
        both_questions_with_both_checks=cost["both_checks_and_lower"] and grid["simultaneous"])
    for m, model in report["solvers"].items():
        for n, grid in model["grids"].items():
            for row in grid["seeds"]:
                row.update(proof[m, n, row["seed"]])
    report["evidence_sha256"].update({p.name: digest(p) for p in sorted(HERE.glob("*.py"))})
    return report, extra


if __name__ == "__main__":
    raise SystemExit(reuse(second.main, run=run, __doc__=__doc__)())
