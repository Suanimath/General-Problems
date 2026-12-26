"""Fail closed on unfinished Mosaic bundles. Do not import the registered runner."""

import csv
import json
import math
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REFERENCE = "73f5bf71dfa511cc3f7daf75c71c73c91a0a5e1447b26b231063f396e265c5ee"
UPSTREAM = "230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d"
PROBLEM = "mosaic/benchmarks/problems/navier_stokes_grid"
GRIDS = (32, 64, 128, 256)
SEEDS = (5, 6, 7)
TRIALS = tuple(range(8))
RANDOM = 26122641
BASES = ("exponax", "jax-cfd")
# quadrature ratio (quarters), stages after startup, cap, drain, compensated sum
METHODS = {
    "compact": (5, "if4", .24, 1., True),
    "full": (6, "if4", .24, 1., True),
    "thin": (4, "if4", .24, 1., True),
    "strong": (5, "if4", .24, 6., True),
    "nocap": (5, "if4", 0., 1., True),
    "nodrain": (5, "if4", .24, 0., True),
    "plain": (5, "if4", 0., 0., False),
    "rk4": (5, "rk4", 0., 0., True),
    "etd2": (4, "etd2", 0., 0., True),
    "etd2_wide": (5, "etd2", 0., 0., True),
}
SOLVERS = (*BASES, *METHODS)


class Invalid(ValueError):
    pass


def require(ok, label):
    if not ok:
        raise Invalid(str(label))


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"duplicate JSON key: {path.name}")
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def csv_rows(path):
    with path.open(newline="") as file:
        r = csv.DictReader(file)
        require(len(set(r.fieldnames)) == len(r.fieldnames), f"duplicate CSV header: {path}")
        return list(r)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(512*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(a):
    return sha256(a.tobytes(order="C")).hexdigest()


def name(m, n, seed):
    return f"{m}-{n}-{seed}.npy"


@dataclass(frozen=True)
class Bundle:
    out: Path
    cache: Path
    source: Path
    package: Path
    reference: Path
    expected_reference: str = REFERENCE

    @classmethod
    def production(cls, work):
        mo = work / "mosaic"
        upstream = mo / "upstream"
        return cls(HERE.parent/"results", mo/"predictions", upstream, mo/"vendor_tmp/exponax",
                   upstream/PROBLEM/"references/forward_kolmogorov.npz")


def gate(bundle):
    """No path in a real result or reference tree is touched before this gate."""
    out = bundle.out
    require((out/"metrics.json").is_file(), "closed: final metrics.json absent")
    require((out/"audit.json").is_file(), "closed: final audit.json absent")
    final = read(out/"metrics.json")
    require(set(final) == set(SOLVERS), "closed: incomplete metrics")
    for solver in SOLVERS:
        runs = final[solver].get("runs", [])
        require([q["grid"] for q in runs] == list(GRIDS)
                and all([a["seed"] for a in q["per_seed"]] == list(SEEDS) for q in runs),
                "closed: incomplete grid/seed inventory")
    # Test-only references must live in a disposable fixture below this directory.
    if bundle.expected_reference != REFERENCE:
        for item in (bundle.reference, bundle.cache, bundle.out):
            require(item.resolve().is_relative_to(HERE), "non-official reference outside fixture")
    return {p.name: digest(p) for p in (out/"metrics.json", out/"audit.json", out/"complete.json")}


def configuration():
    return dict(reference=REFERENCE, grids=list(GRIDS), seeds=list(SEEDS), score=64,
                primary="compact", standard=list(BASES), repeats=7, times=[1, 2, 3, 4],
                ordering=RANDOM, approaches=[
                    dict(label=m, factor=f, stepper=k, cap=c, loss=b, compensation=a)
                    for m, (f, k, c, b, a) in METHODS.items()])


def verify_sources(bundle):
    pins = read(HERE/"pins.json")
    for key, root in (("local", HERE.parent), ("upstream", bundle.source),
                      ("exponax", bundle.package), ("jax_cfd", bundle.package.parent/"jax_cfd")):
        for path, expected in pins[key].items():
            require(digest(root/path) == expected, (key, "unexpected source revision", path))
    return pins


def hardware(device, first_hash, synthetic):
    require(device["inputs"] == first_hash, "hardware input chain")
    require(device["upstream"] == UPSTREAM and device["shared"] is True, "upstream/hardware")
    for k, v in (("jax", "0.10.0"), ("jaxlib", "0.10.0"), ("jax-cfd", "0.2.1"),
                 ("exponax", "0.2.0"), ("equinox", "0.13.8")):
        require(device["versions"][k] == v, ("device version", k))
    require(device["cuda"]//1000 == 13, "CUDA 13 expected")
    require(device["precision"] == "FP32 fields, complex64 spectra", "device precision")
    require(device["transport"] == "in-process, synchronized to host", "timing interface")
    require(all("4500" in device[k] for k in ("device", "jax_device")), "unexpected GPU metadata")
    require(bool(device.get("synthetic", False)) == synthetic, "fixture/hardware mismatch")


def metadata(bundle, pins):
    """Verify the hash DAG and the deterministic 1,152-call schedule."""
    gate(bundle)
    out = bundle.out
    inventory = read(out/"complete.json")
    expected = {"inputs.json", "hardware.json"} | {f"seal-{n}.json" for n in GRIDS}
    require(set(inventory) == expected, "incomplete inventory")
    for key in expected:
        require(digest(out/key) == inventory[key], ("broken link", key))
    header = read(out/"inputs.json")
    require(header["config"] == configuration() and header["code"] == pins["local"],
            "registered protocol mismatch")
    require(header["jax"] == "0.12.1", "input JAX version")
    require(set(header["ids"]) == set(map(str, SEEDS)), "input seed labels")
    info = read(out/"hardware.json")
    hardware(info, inventory["inputs.json"], bundle.expected_reference != REFERENCE)
    clocks, outputs, plans, files = {}, {}, {}, {}
    for n in GRIDS:
        seal = read(out/f"seal-{n}.json")
        timing = out/f"times-{n}.csv"
        require(digest(timing) == seal["times"], f"corrupt clock {n}")
        rows = csv_rows(timing)
        require(len(rows) == seal["calls"] == 288, ("clock row count", n))
        expected_files = {name(m, n, s) for m in SOLVERS for s in SEEDS}
        require(set(seal["files"]) == expected_files,
                "sealed extra or missing forecast; separately score changed repeats")
        files.update(seal["files"])
        for i, row in enumerate(rows):
            group, slot = divmod(i, len(SOLVERS))
            repeat, seed_index = divmod(group, len(SEEDS))
            seed = SEEDS[seed_index]
            if slot == 0:
                rng = np.random.Generator(np.random.PCG64(RANDOM+1000*n+10*repeat+seed))
                permutation = rng.permutation(len(SOLVERS))
            m = SOLVERS[permutation[slot]]
            k = (m, n, seed)
            require(tuple(row[j] for j in ("grid", "repeat", "seed", "slot", "solver")) ==
                    tuple(map(str, (n, repeat, seed, slot, m))), ("call order", n, i))
            require(row["input"] == header["ids"][str(seed)]["grids"][str(n)]["array"],
                    ("wrong solver input", k, repeat))
            duration = float(row["wall_s"])
            require(0 < duration < 1200, ("clock", k, repeat))
            if m in BASES:
                require(row["plan_s"] == "", ("unexpected setup column", k))
            else:
                plan = float(row["plan_s"])
                cold = repeat == 0 and seed == 5
                require(0 <= plan <= duration and (plan > 0) == cold, ("plan accounting", k))
                if cold:
                    plans[m, n] = plan
            require(re.fullmatch("[0-9a-f]{64}", row["output"]) is not None, ("digest", k))
            require(row["finite"] in ("True", "False"), ("finite flag", k))
            obs = (row["output"], row["finite"] == "True")
            require(row["identical"] == "True" and outputs.setdefault(k, obs) == obs,
                    ("nonidentical repetition, cannot pool", k, repeat))
            clocks.setdefault(k, []).append(duration)
    require(len(clocks) == 144 and all(len(a) == 8 for a in clocks.values()), "missing call")
    require(len(plans) == 40 and len(files) == 144, "plans or forecast count")
    return header, info, files, clocks, outputs, plans


def nominal(m, n):
    """Transform equivalents, including the three full RK4 starts."""
    steps = 25*n//4  # 4 / (0.64 / n)
    if m == "jax-cfd":
        return (None,)*4
    if m == "exponax":
        return (steps*2, n, float(steps*12), None)
    ratio, algo = METHODS[m][:2]
    pad = ratio*(n//4)
    count = {"if4": 4*3+(steps-3), "rk4": 4*steps, "etd2": 2*steps}[algo]
    units = 5*count*(pad*pad*math.log2(pad))/(n*n*math.log2(n))
    return count, pad, units, units+10
