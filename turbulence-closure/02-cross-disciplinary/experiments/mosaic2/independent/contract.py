"""Frozen Mosaic 2 registry and independent bundle gate. No solver imports or field access."""

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
FIRST = HERE.parents[1]/"mosaic"/"independent"
FIXED = json.loads((HERE/"pins.json").read_bytes())
if FIXED["submission"] != "09ed90a75ea6b943102544ff762828c35f7781b0":
    raise RuntimeError("incorrect submission")
for rel, expected_sha in FIXED["prior"].items():
    if hashlib.sha256((FIRST/rel).read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError(f"modified first-round audit dependency: {rel}")


def prior(stem):
    """Load an exact earlier verifier component, without copying or changing it."""
    label = f"_mosaic1_independent_{stem}"
    path = FIRST/(stem+".py")
    if path.name not in FIXED["prior"]:
        raise ValueError(stem)
    if label not in sys.modules:
        spec = importlib.util.spec_from_file_location(label, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[label] = module
        spec.loader.exec_module(module)
    return sys.modules[label]


base = prior("contract")
require, Invalid = base.require, base.Invalid
digest, identity, name, read, csv_rows = base.digest, base.identity, base.name, base.read, base.csv_rows
GRIDS, SEEDS, TRIALS = base.GRIDS, base.SEEDS, base.TRIALS
REFERENCE, PROBLEM, BASES = base.REFERENCE, base.PROBLEM, base.BASES
RANDOM = 202612262
PRIMARY = "diagonal"
OLD = ("compact", "rk4", "etd2", "etd2_wide")
TWIN = ("advance", "timed", "center")
CHANGES = {
    "diagonal": {}, "limit": dict(cap=.135), "narrow": dict(width=.9),
    "outer": dict(side=16), "smaller": dict(side=14), "tail": dict(loss=2.),
    "biased": dict(rule="biased"), "symmetric": dict(cap=.135, mapping="symmetric"),
    "precise": dict(rule="exact"), "wide": dict(scheme="wide"),
    "wide_grid": dict(scheme="wide", rule="grid", side=20, halves=1, cap=.14),
    "old_grid": dict(scheme="old", rule="grid", side=20, halves=1, cap=.14),
    "grid": dict(rule="grid"), "duo_advance": dict(scheme="advance", halves=1),
    "duo_timed": dict(scheme="timed", halves=1), "duo_center": dict(scheme="center", halves=1),
    "duo_grid": dict(scheme="advance", halves=1, side=20, rule="grid"),
    "duo_exact": dict(scheme="advance", halves=1, rule="exact"),
}
DEFAULT = dict(side=15, scheme="cancel", rule="interlace", mapping="clock", cap=0.,
               loss=0., halves=2, width=1.)
OLD_SETTINGS = {v["label"]: v for v in base.configuration()["approaches"]}
METHODS = {m: OLD_SETTINGS[m] for m in OLD}
METHODS.update({m: dict(label=m, **(DEFAULT | extras)) for m, extras in CHANGES.items()})
SOLVERS = (*BASES, *METHODS)
require(len(SOLVERS) == 24, "method count")
# The pinned fields and aggregation modules resolve their protocol symbols from this file.
sys.path.insert(1, str(FIRST))


def configuration():
    return dict(reference=REFERENCE, grids=list(GRIDS), seeds=list(SEEDS), score=64,
                primary=PRIMARY, standard=list(BASES), repeats=7, times=[1, 2, 3, 4],
                ordering=RANDOM, approaches=list(METHODS.values()))


def stages(m, public_steps):
    """Number of complete advections up to a sampling boundary, startups included."""
    if m == "jax-cfd":
        return None
    if m == "exponax":
        return 2*public_steps
    if m in OLD:
        return {"compact": public_steps+3*min(3, public_steps), "rk4": 4*public_steps,
                "etd2": 2*public_steps, "etd2_wide": 2*public_steps}[m]
    a = METHODS[m]
    substeps = a["halves"]*public_steps
    boot = min(4, substeps)
    startup = 4*boot*(1 if a["rule"] == "grid" else 2)
    steady = (substeps-boot)*(2 if a["scheme"] in TWIN else 1)
    return startup+steady*(2 if a["rule"] == "exact" else 1)


def nominal(m, n):
    if m == "jax-cfd":
        return (None,)*4
    s = 25*n//4
    count = stages(m, s)
    if m == "exponax":
        return count, n, float(12*s), None
    p = METHODS[m]
    side = n*p["factor"]//4 if m in OLD else n*p["side"]//16
    core = 5*count*side*side*math.log2(side)/(n*n*math.log2(n))
    return count, side, core, core+10.


@dataclass(frozen=True)
class Bundle:
    out: Path
    cache: Path
    source: Path
    package: Path
    reference: Path
    prior_inputs: Path
    expected_reference: str = REFERENCE

    @classmethod
    def production(cls, work):
        root = work/"mosaic"
        upstream = root/"upstream"
        return cls(HERE.parent/"results", root/"predictions2", upstream, root/"vendor_tmp/exponax",
                   upstream/PROBLEM/"references/forward_kolmogorov.npz",
                   FIRST.parent/"results/inputs.json")


def gate(bundle):
    """Never read a forecast, reference, or initial state before final results."""
    out = bundle.out
    if bundle.expected_reference != REFERENCE:
        for item in (out, bundle.cache, bundle.reference, bundle.prior_inputs):
            require(item.resolve().is_relative_to(HERE), "fixture outside test folder")
    require((out/"metrics.json").is_file(), "closed: final metrics.json absent")
    require((out/"audit.json").is_file(), "closed: final audit.json absent")
    final = read(out/"metrics.json")
    require(set(final) == set(SOLVERS), "closed: incomplete metrics")
    for label in SOLVERS:
        runs = final[label].get("runs", [])
        require([v["grid"] for v in runs] == list(GRIDS) and
                all([t["seed"] for t in v["per_seed"]] == list(SEEDS) for v in runs),
                "closed: incomplete grid or seed")
    require(read(out/"audit.json")["calls"] == 2304, "closed: incomplete campaign")
    return {f: digest(out/f) for f in ("audit.json", "metrics.json", "complete.json")}


def verify_sources(bundle):
    """Only source files. Safe on a synthetic bundle before any release."""
    pins = read(FIRST/"pins.json")
    require(pins["submission"] == FIXED["prior_submission"], "old submission")
    require(digest(HERE.parent/"DESIGN.md") == FIXED["design"], "modified design")
    pins.update(submission=FIXED["submission"], local=FIXED["local"])
    for key, root in (("local", HERE.parent), ("upstream", bundle.source), ("exponax", bundle.package),
                      ("jax_cfd", bundle.package.parent/"jax_cfd")):
        for path, expected in pins[key].items():
            require(digest(root/path) == expected, ("source changed", key, path))
    return pins


def initial_identity(bundle, header):
    record = bundle.prior_inputs
    if bundle.expected_reference == REFERENCE:
        file = record.read_bytes()
        oid = hashlib.sha1(f"blob {len(file)}\0".encode()+file).hexdigest()
        require(oid == FIXED["prior_inputs_blob"], "different first-round input index")
    previous = read(record)
    require(previous["ids"] == header["ids"], "inputs differ from round one")
    require(previous["config"] == base.configuration(), "incorrect first-round protocol")
    require(previous["code"] == read(FIRST/"pins.json")["local"], "incorrect prior source")
    require(header["jax"] == previous["jax"] == "0.12.1", "input JAX dependency")
    require(set(header["ids"]) == set(map(str, SEEDS)), "missing initial seed")


def metadata(bundle, pins):
    gate(bundle)
    out = bundle.out
    cert = read(out/"complete.json")
    require(set(cert) == {"inputs.json", "hardware.json", *(f"seal-{n}.json" for n in GRIDS)},
            "missing grid seal")
    for path, expected in cert.items():
        require(digest(out/path) == expected, ("bad seal", path))
    header, info = read(out/"inputs.json"), read(out/"hardware.json")
    require(header["config"] == configuration() and header["code"] == pins["local"],
            "wrong registered methods or sources")
    initial_identity(bundle, header)
    base.hardware(info, cert["inputs.json"], bundle.expected_reference != REFERENCE)
    clocks, outputs, plans, files = {}, {}, {}, {}
    for n in GRIDS:
        seal, path = read(out/f"seal-{n}.json"), out/f"times-{n}.csv"
        require(seal["times"] == digest(path), ("corrupted times", n))
        rows = csv_rows(path)
        require(len(rows) == seal["calls"] == 576, ("calls per grid", n))
        expected = {name(m, n, s) for m in SOLVERS for s in SEEDS}
        require(set(seal["files"]) == expected, "missing predictions or non-identical repeats")
        files.update(seal["files"])
        for index, row in enumerate(rows):
            block, slot = divmod(index, len(SOLVERS))
            trial, j = divmod(block, 3)
            seed = SEEDS[j]
            if not slot:
                rng = np.random.Generator(np.random.PCG64(RANDOM+n*1000+trial*10+seed))
                order = rng.permutation(len(SOLVERS))
            m = SOLVERS[order[slot]]
            key = m, n, seed
            require([row[x] for x in ("grid", "repeat", "seed", "slot", "solver")] ==
                    list(map(str, (n, trial, seed, slot, m))), ("call order", key, trial))
            require(row["input"] == header["ids"][str(seed)]["grids"][str(n)]["array"],
                    ("wrong input", key, trial))
            wall = float(row["wall_s"])
            require(0 < wall < 1200, ("bad timing", key))
            if m in BASES:
                require(not row["plan_s"], "unexpected API setup charge")
            else:
                cold = seed == 5 and trial == 0
                plan = float(row["plan_s"])
                require(0 <= plan <= wall and (plan > 0) == cold, ("setup accounting", key, trial))
                if cold:
                    plans[m, n] = plan
            require(re.fullmatch("[0-9a-f]{64}", row["output"]) and
                    row["finite"] in ("True", "False"), ("bad output metadata", key))
            state = row["output"], row["finite"] == "True"
            require(row["identical"] == "True" and outputs.setdefault(key, state) == state,
                    ("non-identical repetition, cannot pool", key, trial))
            clocks.setdefault(key, []).append(wall)
    require(len(files) == len(clocks) == 288 and len(plans) == 88 and
            all(len(v) == 8 for v in clocks.values()), "incomplete timing matrix")
    return header, info, files, clocks, outputs, plans
