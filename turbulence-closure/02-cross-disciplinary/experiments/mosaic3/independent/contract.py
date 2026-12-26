"""An unopened bundle until final third-round metrics and audit are both present."""
from bridge import HERE, reuse
from registry import second, RANDOM, OLD, TWIN, PRIMARY, METHODS, stages, nominal

FIRST, base, prior = second.FIRST, second.base, second.prior
require, Invalid, digest = second.require, second.Invalid, second.digest
name, identity, read, csv_rows = second.name, second.identity, second.read, second.csv_rows
REFERENCE, PROBLEM, BASES = second.REFERENCE, second.PROBLEM, second.BASES
SEEDS, GRIDS, TRIALS = second.SEEDS, second.GRIDS, second.TRIALS
SOLVERS = (*BASES, *METHODS)
RUNS = len(GRIDS)*len(SEEDS)*len(SOLVERS)
CALLS = RUNS*len(TRIALS)
SUBMISSION = "f8a9f2a8604dfcbe29b94cf519653607e4d36be1"
FIXED = read(HERE/"pins.json") if (HERE/"pins.json").is_file() else {}
if FIXED:
    require(FIXED["submission"] == SUBMISSION and digest(HERE/"pins.json") ==
            "f1191cd5c16bbd2321fd610cffa05986b24a988277f2fc274d8e4b4549b83442",
            "different registration or source index")
require(set(BASES).isdisjoint(METHODS) and PRIMARY in METHODS, "method labels")


class Bundle(second.Bundle):
    @classmethod
    def production(cls, work):
        prior = second.Bundle.production(work)
        return cls(HERE.parent/"results", work/"mosaic"/"predictions3", prior.source,
                   prior.package, prior.reference, prior.prior_inputs)


def configuration():
    return dict(second.configuration(), primary=PRIMARY, ordering=RANDOM, approaches=list(METHODS.values()))


finished = reuse(second.gate, {2304: CALLS}, HERE=HERE, SOLVERS=SOLVERS)


def gate(bundle):
    marks = finished(bundle)
    for item in ("assessment.json", "runs.csv", "grids.csv", "solver.csv", "matches.csv",
                 "timing_repeats.csv"):
        path = bundle.out/item
        require(path.is_file(), ("closed: missing table", item))
        marks[item] = digest(path)
    require((bundle.out/"scored_fields.npz").is_file(), "closed: missing assessment archive")
    return marks


metadata = reuse(second.metadata,
                 {576: CALLS//len(GRIDS), 288: RUNS, 88: len(METHODS)*len(GRIDS)},
                 gate=gate, SOLVERS=SOLVERS, RANDOM=RANDOM, configuration=configuration)


def verify_sources(bundle):
    """The earlier source manifests include the scoring helpers and the original adapter."""
    pins = second.verify_sources(bundle)
    require(FIXED.get("prior_inputs_blob") == second.FIXED["prior_inputs_blob"], "unregistered inputs")
    require(FIXED.get("synthetic_sha256") == digest(HERE/"synthetic_budget.json"),
            "changed CPU tracing evidence")
    for path, expected in FIXED["local"].items():
        require(digest(HERE.parent/path) == expected, ("modified submission", path))
    return dict(pins, local=FIXED["local"], submission=FIXED["submission"])
