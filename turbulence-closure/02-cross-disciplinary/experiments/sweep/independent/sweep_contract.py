"""Offline checks of sealed schedules, clocks, monitor records, and cost units."""
from __future__ import annotations
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
H = 570*math.pi/1792
DRAWS = 50000
LOCKS = {"pressure": "d458c43f2006424aa0bc67652d0392decad982f6e90323c86c2756e2cdf9b592",
         "late": "4166c07c9ec680f84390d5d7e51af3a88dd3fd9478aef4591ba062b4b6224db1"}


def ensure(valid, reason):
    if not valid:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def array_id(x):
    return sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def match(a, b):
    return math.isclose(float(a), float(b), rel_tol=3.e-13, abs_tol=1.e-15)


@dataclass(frozen=True)
class Window:
    name: str
    split: str
    first: int
    count: int
    origin: int
    horizon: int
    burn: int
    n: int
    cells: int

    def members(self):
        return range(self.first, self.first+self.count)

    def chunks(self):
        change = 39 if self.name == "late" else self.horizon
        starts = [*range(0, change, 3), *range(change, self.horizon, 5), self.horizon]
        return [(a, b-a) for a, b in zip(starts, starts[1:])]


def registration(key):
    path = PROJECT/"locked"/(key+".json")
    ensure(sha(path) == LOCKS[key], "Registration digest mismatch")
    cfg = load(path)
    expected = (Window("late","test",0,30,300,199,39,64,2) if key == "late" else
                Window("pressure","validate",1,39,0,60,10,64,2))
    ensure(Window(**cfg["window"]) == expected and cfg["seed"] == 26122617,
           "Window changed")
    jobs = {row["tag"]: row for row in cfg["jobs"]}
    ensure(len(jobs) == len(cfg["jobs"]), "Duplicate job")
    return expected, jobs, cfg


def rates(w, job):
    return job["k"]*(1+(np.arange(w.horizon) < job["pulse"]).astype(np.int64))


def until(w, job):
    return np.r_[0, rates(w, job).cumsum()]


def failure_time(w, job, step):
    if not step:
        return None
    boundaries = until(w, job)
    ensure(0 < step <= boundaries[-1], "Invalid failure time")
    i = int(np.searchsorted(boundaries, step)-1)
    return H*(i+(step-boundaries[i])/(boundaries[i+1]-boundaries[i]))


def units(w, job):
    """Independent counts of real transforms, normalized to the 3N/2 grid."""
    spatial = job["model"]
    two = job["family"] in ("wave", "sweep")
    if two:
        calls = dict(fast=6, line=6, balance=5, visible=5, jh=5, leith=5,
                     ngm4=15, ngm6=19)[spatial]
    else:
        calls = dict(fast=29, line=29, band=55, balance=25, ngm4=75, ngm6=95,
                     visible=25, jh=25, ngmr=120, dynamic=70, sdmm2=180, smag=45,
                     leith=25)[spatial]
    if spatial in ("fast", "band"):
        return calls*(25/24)**2*math.log2(25*w.n/16)/math.log2(3*w.n/2)
    return float(calls)


def seal(out, cfg):
    mark = load(out/"complete.json")
    must = {"run.json","tracks.csv","times.csv","setup.csv"}
    ensure(must <= mark["data"].keys(), "Incomplete seal")
    for name, digest in mark["data"].items():
        ensure(name in must or re.fullmatch(r"resume-\d+\.csv", name), "Unexpected seal path")
        ensure(sha(out/name) == digest, "Bad ledger checksum: "+name)
    run = load(out/"run.json")
    ensure(run["config"] == cfg and run["seed"] == cfg["seed"] and match(run["step_duration"], H),
           "Wrong schedule or step duration")
    required = {"DATA.md", "LOCK.md", "schedule.py", "competition.py", "predict.py",
                "assess_sweep.py", "locked/"+cfg["window"]["name"]+".json"}
    ensure(required <= run["code"].keys(), "Missing source digest")
    for name, digest in run["code"].items():
        path = (PROJECT/name).resolve()
        ensure(path.is_relative_to(PROJECT.parent)
               and (path.suffix in (".md", ".cu", ".py") or name in required),
               "Unexpected program path")
        ensure(sha(path) == digest, "Program changed: "+name)
    return run, mark


def check_summary(w, job, records, identities):
    last = until(w, job)[-1]
    ensure(len(records) == w.count == len(identities), "Missing trajectory")
    for i, row, identity in zip(w.members(), records, identities, strict=True):
        f = int(row["failed_step"])
        ensure(i == int(row["trajectory"]) == identity["trajectory"]
               and all(identity[k] == row[k] for k in ("raw","input")),
               "Initial conditions disagree")
        ensure(0 <= f <= last and int(row["steps_done"]) == (f or last),
               f"Wrong last step {job['tag']} {i}")
        ensure(match(row["failed_time"], failure_time(w, job, f)) if f else not row["failed_time"],
               "Failure time ignores rate change")


def check_monitor(w, job, records, observed, right, row):
    """Cross-check every block against final failures using the integrated clock."""
    mark = until(w, job)[right]
    ensure(observed.ndim == 2 and observed.shape[0] == w.count and observed.shape[1] >= 21,
           "Missing monitor")
    ensure(np.isfinite(observed[:, :11]).all(), "Nonfinite monitor")
    failed = np.asarray([int(r["failed_step"]) for r in records])
    entered = np.where(failed <= mark, failed, 0)
    ensure(np.array_equal(observed[:, 5], entered) and
           np.array_equal(observed[:, 4], np.where(entered, entered, mark)),
           "Monitor failed step mismatch")
    ensure((observed[:, 7] >= 0).all() and (observed[:, 7] <= observed[:, 4]).all()
           and (observed[:, 8] > 0).all() and (observed[:, 8] <= 1).all()
           and int(row["projects"]) == observed[:, 7].sum(), "Invalid radial guard tally")
    columns = {4:"steps_done",5:"failed_step",6:"peak",7:"rescales",8:"min_factor",
               9:"capped",10:"gap"}
    if job["family"] == "sweep":
        ensure(((observed[:, 7] <= observed[:, 19]) &
                (observed[:, 19] <= observed[:, 4])).all()
               and ((observed[:, 20] >= 0) & (observed[:, 20] <= 1)).all(),
               "Invalid attempted interventions")
        columns.update({19:"attempts",20:"largest_excess"})
    if right == w.horizon:
        for j, name in columns.items():
            expected = np.array([float(r[name]) for r in records])
            ensure(np.array_equal(expected, observed[:, j]), f"Wrong final {name}")


def ledger(w, jobs, run, out, cache):
    logs = rows(out/"times.csv")
    setup = rows(out/"setup.csv")
    tracks = defaultdict(list)
    for row in rows(out/"tracks.csv"):
        tracks[row["tag"]].append(row)
    ensure([x["tag"] for x in setup] == list(jobs) and set(tracks) == set(jobs),
           "Missing method")
    chunks = w.chunks()
    ensure(len(logs) == len(jobs)*len(chunks), "Incomplete block count")
    data = defaultdict(list)
    for t, job in jobs.items():
        check_summary(w, job, tracks[t], run["ids"])
    for b, (start, nf) in enumerate(chunks):
        seed = 26122617+1000*int(w.name == "late")+b
        order = np.random.Generator(np.random.PCG64(seed)).permutation(len(jobs))
        for slot, idx in enumerate(order):
            t = list(jobs)[idx]
            job = jobs[t]
            r = logs[b*len(jobs)+slot]
            context = f"{t} block {b}"
            clock = until(w, job)
            k = int(clock[start+1]-clock[start])
            work = w.count*(clock[start+nf]-clock[start])*units(w, job)
            dead = sum(0 < int(rec["failed_step"]) <= clock[start+nf] for rec in tracks[t])
            expected = dict(tag=t, block=b, slot=slot, start=start, frames=nf,
                            batch=w.count, k=k, steps_done=clock[start+nf], failed=dead)
            ensure(all(str(v) == r[key] for key,v in expected.items())
                   and match(H/k, r["dt"]) and match(work, r["fft_units"]),
                   "Invalid order, failure or work in "+context)
            ensure(all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("first","last","forecast")),
                   "Bad frame fingerprint in "+context)
            if b:
                prev = data[t][-1]
                ensure(r["first"] == prev["last"] and int(r["projects"]) >= int(prev["projects"]),
                       "Discontinuous handoff in "+context)
            handoff = start == job["pulse"] and start > 0
            for key, extra in (("wall_s","transfer_s"),("device_s","transfer_device_s")):
                dur, change = float(r[key]), float(r[extra])
                ensure(0 < dur < 1e6 and 0 <= change <= dur and (handoff or change == 0)
                       and (not handoff or key == "device_s" or change > 0), "Timer error "+context)
            ensure(sha(cache/f"{t}-{b:03d}.npz") == r["reduced"], "Bad archive "+context)
            data[t].append(r)
    cost = {}
    for p in setup:
        t = p["tag"]
        job = jobs[t]
        steps = int(until(w, job)[-1])
        expected = steps*units(w, job)*w.count
        ensure(int(p["steps"]) == steps and int(p["k"]) == job["k"]
               and int(p["pulse"]) == job["pulse"] and match(p["fft_units"], expected),
               "Wrong plan "+t)
        sums = {k: math.fsum(float(x[k]) for x in data[t]) for k in
                ("wall_s","device_s","transfer_s","transfer_device_s","fft_units")}
        ensure(match(sums["fft_units"], expected) and float(p["setup_s"]) >= 0,
               "Wrong total work for "+t)
        cost[t] = dict(steps=steps, setup_s=float(p["setup_s"]),
                       buffers_MiB=int(p["buffer_bytes"])/2**20, **sums,
                       job_s=sums["wall_s"]+float(p["setup_s"]),
                       member_wall_ms_per_time=1000*sums["wall_s"]/(w.horizon*w.count*H))
    return tracks, data, cost
