"""Reconstruct the locked KF256 run ledger without loading campaign or solver code."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = 570*math.pi/1792
COUNT = 30
SEED = 26001226
BOOT = 251226
REPS = 50000
FROZEN = {
    "../PLAN.md": "d1e20b7aeb95b54f081d5b15050943253fa161e44f257bf1cc49fcc82a15c70c",
    "../protocol.py": "ec3379bf8b5c36ff26c4d09a33626954fb9c5f121fae881bc169dd7f2c71b50d",
    "campaign.py": "f08adf9c3db9ddad244d8442c14ebadc85716a9e3732c8ec59bad926f848c53c",
}


@dataclass(frozen=True)
class Window:
    name: str
    n: int
    cells: int
    origin: int
    horizon: int
    burn: int
    block: int
    steps: int


WINDOWS = {c.name: c for c in (
    Window("steady64", 64, 2, 25, 200, 40, 5, 128),
    Window("steady32", 32, 2, 25, 200, 40, 5, 64),
    Window("wide64", 64, 3, 25, 200, 40, 5, 128),
    Window("wide32", 32, 3, 25, 200, 40, 5, 64),
    Window("stress64", 64, 2, 0, 60, 10, 3, 32),
    Window("stress32", 32, 2, 0, 60, 10, 3, 16),
    Window("margin64", 64, 2, 0, 60, 10, 3, 48),
)}


@dataclass(frozen=True)
class Entry:
    tag: str
    model: str
    k: int
    mode: str = "cn"
    tail: float = .5
    extra: int = 0


def roster(w):
    base = "ngm6 ngm4 visible band jh dynamic sdmm2 ngmr fast"
    if w.name.startswith("steady"):
        base += " bare leith exponential line balance stage ring"
    if w.origin == 0:
        base += " exponential balance"
    table = {tag: Entry(tag, tag, w.steps) for tag in base.split()}

    def add(tag, model, steps=w.steps, **options):
        table[tag] = Entry(tag, model, steps, **options)

    if w.origin:
        add("quick", "fast", {64: 64, 32: 24}[w.n])
        add("strong_tail", "fast", tail=.75)
        add("sdmm2_econ", "sdmm2", w.steps//2)
        add("ngmr_econ", "ngmr", w.steps*3//4)
        if w.name == "steady64":
            add("larger", "visible", extra=32)
            add("larger_fast", "fast", extra=32)
    else:
        add("plain", "fast", mode="plain")
        add("jh_guard", "jh", mode="radial")
        add("ngm6_guard", "ngm6", mode="radial")
        for tag, spatial in (("wave", "fast"), ("wave_line", "line"),
                             ("wave_jh", "jh"), ("wave_ngm6", "ngm6")):
            add(tag, spatial, 5*w.steps, mode="wave")
        if w.name == "stress64":
            add("jh40", "jh", 40)
            add("wave128", "fast", 128, mode="wave")
            add("wave_line128", "line", 128, mode="wave")
    return table


def work_per_interval(w, j):
    # Equivalent cost of an m x m transform in units of the common 3N/2 grid.
    baseline = 3*w.n//2
    use_large = j.model in {"fast", "ring", "stage", "band"}
    side = (w.n+j.extra)*(25 if use_large else 24)//16
    multiplier = side*side*math.log2(side)/(baseline*baseline*math.log2(baseline))
    if j.mode == "wave":
        calls = {"fast": 6, "line": 6, "jh": 5, "ngm6": 19}[j.model]
    elif j.model in {"bare", "visible", "leith", "jh", "exponential", "balance"}:
        calls = 5*5
    else:
        calls = {"ngm4": 5*15, "ngm6": 5*19, "ngmr": 5*24, "sdmm2": 5*36,
                 "dynamic": 5*14, "band": 5*11, "stage": 5*9,
                 "fast": 29, "ring": 29, "line": 29}[j.model]
    return j.k*calls*multiplier


def check(ok, why):
    if not ok:
        raise ValueError(why)


def same(a, b):
    return math.isclose(float(a), float(b), rel_tol=2e-13, abs_tol=1e-15)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def read(path):
    return json.loads(path.read_text())


def verify_seal(w, folder, cache):
    """Check the entire sealed forecast set before opening an observation file."""
    jobs = roster(w)
    seal = read(folder/"complete.json")
    for name in ("setup.csv", "tracks.csv", "run.json", "times.csv"):
        check(sha(folder/name) == seal["data"][name], "Ledger mismatch: "+name)
    run = read(folder/"run.json")
    check(run["condition"] == asdict(w) and run["seed"] == SEED
          and same(run["interval"], H) and run["file"] == "v_vort_test.npy",
          "Wrong group or time convention")
    check(run["jobs"] == [asdict(j) for j in jobs.values()], "Changed method roster")
    for name, expected in FROZEN.items():
        check(run["code"].get(name) == expected, "Protocol hash changed: "+name)
    for name, expected in run["code"].items():
        source = (HERE.parent/"cuda"/name).resolve()
        check(source.is_relative_to(HERE.parents[1]) and source.suffix in {".py", ".cu", ".md"},
              "Unexpected code provenance")
        check(sha(source) == expected, f"Source mismatch: {name}")
    check(set(seal["hashes"]) == set(jobs), "Model list does not match the seal")
    for tag in jobs:
        check(sha(cache/(tag+".npy")) == seal["hashes"][tag], "Prediction mismatch: "+tag)
    return run, seal


def extract_tracks(w, ledger, count=COUNT):
    jobs = roster(w)
    tracks = {tag: {} for tag in jobs}
    for row in ledger:
        tag, i = row["tag"], int(row["trajectory"])
        check(0 <= i < count and i not in tracks[tag], "Invalid trajectory key")
        step, done = int(row["failed_step"]), int(row["steps_done"])
        last = jobs[tag].k*w.horizon
        check(0 <= step <= last and done == (step or last), "Wrong failure bookkeeping")
        check(0 <= int(row["rescales"]) <= done and int(row["capped_stages"]) >= 0,
              "Invalid monitor count")
        check(all(math.isfinite(float(row[key])) for key in ("peak", "min_factor", "gap")),
              "Non-finite monitor value")
        tracks[tag][i] = row
    check(all(len(table) == count for table in tracks.values()), "Missing trajectories")
    for i in range(count):
        starts = {(t[i]["input"], t[i]["raw"]) for t in tracks.values()}
        check(len(starts) == 1, "Different starting states")
    return {tag: [t[i] for i in range(count)] for tag, t in tracks.items()}


def verify_costs(w, setup, times, tracks, restarts=(), count=COUNT):
    jobs = roster(w)
    plans = {r["tag"]: r for r in setup}
    check(len(setup) == len(jobs) and set(plans) == set(jobs), "Missing setup")
    blocks = w.horizon//w.block
    check(len(times) == blocks*len(jobs), "Missing or extra blocks")
    totals = {tag: [] for tag in jobs}
    keys = list(jobs)
    for b in range(blocks):
        seed = SEED + 1000*list(WINDOWS).index(w.name)+b
        slots = np.random.Generator(np.random.PCG64(seed)).permutation(len(jobs))
        for slot, pos in enumerate(slots):
            row = times[b*len(jobs)+slot]
            tag = keys[pos]
            j = jobs[tag]
            check(int(row["block"]) == b and int(row["slot"]) == slot and row["tag"] == tag,
                  f"Order mismatch at block {b} slot {slot}")
            check(int(row["batch"]) == count and int(row["k"]) == j.k
                  and same(row["dt"], H/j.k), "Wrong batch or time step")
            check(same(row["fft_units"], count*w.block*work_per_interval(w, j)),
                  "Wrong transform count")
            end = (b+1)*w.block*j.k
            failed = sum(0 < int(t["failed_step"]) <= end for t in tracks[tag])
            check(failed == int(row["failed"]), "Failure and timing logs disagree")
            checks = [float(row[k]) for k in ("wall_s", "device_s", "conversion_s")]
            check(all(math.isfinite(v) and v >= 0 for v in checks)
                  and checks[0] >= checks[2] and min(checks[:2]) > 0, "Invalid cost")
            check(j.extra or checks[2] == 0, "Unexpected resizing charge")
            if totals[tag]:
                check(int(row["projects"]) >= int(totals[tag][-1]["projects"]),
                      "Nonmonotone guard count")
            totals[tag].append(row)
    results = {}
    for tag, j in jobs.items():
        p, seq = plans[tag], totals[tag]
        for k, v in asdict(j).items():
            check((p[k] == v if isinstance(v, str) else same(p[k], v)), "Changed setup")
        check(same(p["fft_units"], work_per_interval(w, j)) and int(p["native"]) == w.n+j.extra,
              "Wrong setup accounting")
        check(int(seq[-1]["projects"]) == sum(int(r["rescales"]) for r in tracks[tag]),
              "Guard and timing logs disagree")
        def total(key):
            return math.fsum(float(row[key]) for row in seq)
        wall, device = total("wall_s"), total("device_s")
        plan = float(p["setup_s"])
        resume = math.fsum(float(r["setup_s"]) for r in restarts if r["tag"] == tag)
        check(min(plan, resume) >= 0 and math.isfinite(plan+resume), "Invalid planning cost")
        check(same(total("fft_units"), count*w.horizon*work_per_interval(w, j)),
              "Incomplete transform charge")
        results[tag] = dict(steps_per_H=j.k, native=w.n+j.extra, wall_s=wall,
                            device_s=device, fft_units=total("fft_units"), setup_s=plan,
                            planned_s=wall+plan, resume_setup_s=resume,
                            inclusive_s=wall+plan+resume, conversion_s=total("conversion_s"),
                            buffer_bytes=int(p["buffer_bytes"]))
    return results
