"""Offline reconstruction of the frozen schedule, failure clocks and work.
Uses only Python's standard library and NumPy. No production code imports.
"""
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import numpy as np

SEED = 2026122611


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def rows(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


@dataclass(frozen=True)
class Group:
    name: str
    src: str
    split: str
    n: int
    first: int
    count: int
    horizon: int
    burn: int
    cells: int = 2
    origin: int = 0

    @property
    def interval(self):
        return .25 if self.src == "case1" else 570*math.pi/1792

    @property
    def ids(self):
        return list(range(self.first, self.first+self.count))

    def blocks(self):
        t = 0
        while t < self.horizon:
            length = 3 if self.src == "kf" and t < 6 else 5
            yield t, min(length, self.horizon-t)
            t += length


GROUPS = {c.name: c for c in (
    Group("extended", "kf", "validate", 64, 1, 39, 241, 61),
    Group("whole", "kf", "test", 64, 0, 30, 499, 99),
    Group("viscous", "case1", "test", 128, 0, 20, 200, 100),
)}


def clock(job):
    main, start, old = job["main"], job["early"], job["baseline"]
    if old is not None:
        check(main is None and start is None and old["tag"] == job["tag"],
              "ambiguous legacy method")
        k, pulse = old["k"], old["pulse"]
    else:
        k = main["k"]
        pulse = 6 if start is not None else 0
        check(k % 4 == 0 and main["scheme"] in {"if4", "wide4", "rk4"}, "method")
        if pulse:
            check(start == dict(main, k=2*k, cap=start["cap"]), "prefix configuration")
    check(k > 0 and pulse in (0, 6) and (not pulse or job["src"] == "kf"), "clock")
    return k, pulse


def workload(job, n, start, frames):
    """Per-member cost of this block. Count the three extra RK stages in each
    of the three startup steps, once per constant-step segment.
    """
    k, pulse = clock(job)
    old = job["baseline"]
    steps = k*frames*(2 if start < pulse else 1)
    pad = 3*n//2
    outer = 25*n//16
    large = (outer/pad)**2 * math.log(outer)/math.log(pad)
    if old is not None:
        m = old["model"]
        if old["family"] in ("sweep", "wave"):
            # A gate is shared by four two-level calls.
            unit = {"line": 6., "fast": 6.*large, "ngm4": 15., "ngm6": 19.,
                    "balance": 5., "visible": 5., "leith": 5., "jh": 5.}[m]
        else:
            unit = {"line": 29., "fast": 29.*large, "ring": 29.*large,
                    "stage": 45.*large, "band": 55.*large, "visible": 25.,
                    "bare": 25., "balance": 25., "jh": 25., "leith": 25.,
                    "exponential": 25., "ngm4": 75., "ngm6": 95., "sdmm2": 180.,
                    "ngmr": 120., "smag": 45., "dynamic": 70.}[m]
        return (steps*unit,)*2

    p = job["early" if start < pulse else "main"]
    m = p["method"]
    # Three RK4 starters, then one true RHS per step. The first four steps
    # refresh every time. Subsequent calls are grouped in blocks of four.
    rk = steps if p["scheme"] == "rk4" else 3 if start in (0, pulse) else 0
    calls = steps + 3*rk
    ordinary = calls*{"ngm4": 15, "ngm6": 19}.get(m, 5)
    if m not in ("line", "ring"):
        return (ordinary,)*2
    fresh = steps if rk == steps else 4 if rk else 0
    gates = fresh+3*rk+(steps-fresh)//p["every"]
    scale = large if m == "ring" else 1.
    gate_units = 2.+4./pad if p["folded"] else 4.
    return ((ordinary+gates*gate_units)*scale, (ordinary+4*gates)*scale)


def sealed(folder, lock, case):
    """Check the available archival hashes without reading any forecast cache."""
    mark = json.loads((folder/"complete.json").read_text())
    required = ("run.json", "setup.csv", "times.csv", "tracks.csv")
    for f in required:
        check(mark["data"][f] == digest(folder/f), f"broken seal {f}")
    spec = json.loads((folder/"run.json").read_text())
    config = json.loads(lock.read_text())
    check(config == spec["config"] and config["group"] == asdict(case)
          and config["seed"] == spec["seed"] == SEED, "lock/config mismatch")
    check(spec["code"]["locked/"+case.name+".json"] == digest(lock), "lock digest")
    check(math.isclose(spec["step_duration"], case.interval, rel_tol=1.e-15), "interval")
    check([i["trajectory"] for i in spec["ids"]] == case.ids, "input ids")
    jobs = {j["tag"]: j for j in config["jobs"]}
    check(len(jobs) == len(config["jobs"]) and not {"public", "dns"}.intersection(jobs)
          and all(j["src"] == case.src for j in jobs.values()), "roster")
    check(config["primary"] in jobs and set(config["comparators"]) <= jobs.keys()
          and config["comparators"][:2] == ["ngm6", "jh"], "contrasts")
    if case.name == "extended":
        for b in ("ngm6", "jh"):
            old = jobs[b]["baseline"]
            check(old["model"] == b and old["family"] == "cn" and old["k"] == 48
                  and old["pulse"] == 0 and old["jh_gain"] == 1., "registered baseline")
    stats = digest(folder/"statistics.npz")
    check(stats == (folder/"statistics.sha256").read_text().split()[0], "statistics digest")
    return config, jobs, spec["ids"], dict(lock=digest(lock), seal=digest(folder/"complete.json"),
                                           statistics=stats)


def ledger(folder, case, jobs, ids):
    health = rows(folder/"tracks.csv")
    setup = rows(folder/"setup.csv")
    times = rows(folder/"times.csv")
    check(len(health) == len(jobs)*case.count and [v["tag"] for v in setup] == list(jobs),
          "wrong setup or track count")
    blocks = list(case.blocks())
    check(len(times) == len(blocks)*len(jobs), "block count")
    index = list(GROUPS).index(case.name)
    ordered = {m: [] for m in jobs}
    for b in range(len(blocks)):
        plan = np.random.default_rng(SEED+1000*index+b).permutation(len(jobs))
        for slot, which in enumerate(plan):
            m = list(jobs)[which]
            v = times[b*len(jobs)+slot]
            check((v["tag"], int(v["slot"]), int(v["block"])) == (m, slot, b), "time order")
            ordered[m].append(v)

    cost, failed = {}, {}
    for conf in setup:
        tag = conf["tag"]
        job = jobs[tag]
        k, pulse = clock(job)
        prefix = 2*k*pulse
        total = (case.horizon+pulse)*k
        members = [r for r in health if r["tag"] == tag]
        first = np.array([int(r["failed_step"]) for r in members])
        failed[tag] = first != 0
        for member, ident, f in zip(members, ids, first, strict=True):
            check(all(str(v) == member[key] for key, v in ident.items()), "input pairing")
            event = int(member["rescales"])
            check(0 <= f <= total and int(member["steps_done"]) == (f or total)
                  and 0 <= event <= (f or total) and 0 < float(member["min_factor"]) <= 1.,
                  "step monitor")
            if f:
                when = (f/(2*k) if f <= prefix else pulse+(f-prefix)/k)*case.interval
                check(math.isclose(float(member["failed_time"]), when, rel_tol=1.e-13), "failure clock")
            else:
                check(not member["failed_time"] and 0 < float(member["peak"]) <= 1.e4, "peak")
            if job["main"]:
                req = int(member["requests"])
                check(event <= req <= (f or total) and event == req*job["main"]["guard"]
                      and 0. <= float(member["max_correction"]) <= 1., "projection state")

        previous = None
        cumulative = projects = 0
        normal = conservative = 0.
        for (start, length), v in zip(blocks, ordered[tag], strict=True):
            rate = k*(2 if start < pulse else 1)
            cumulative += rate*length
            expected = (start, length, case.count, rate, cumulative,
                        int(((first>0) & (first<=cumulative)).sum()))
            actual = tuple(int(v[x]) for x in ("start", "frames", "batch", "k", "steps_done", "failed"))
            check(expected == actual and math.isclose(float(v["dt"])*rate, case.interval,
                                                        rel_tol=1.e-14), "block clock or censoring")
            check((previous is None or previous == v["first"]) and v["last"], "discontinuous block")
            previous = v["last"]
            check(projects <= int(v["projects"]), "decreasing projection count")
            projects = int(v["projects"])
            for key, part in (("wall_s", "transfer_s"), ("device_s", "transfer_device_s")):
                seconds, transfer = float(v[key]), float(v[part])
                change = pulse > 0 and start == pulse
                check(0 < seconds < 1.e6 and 0 <= transfer <= seconds and
                      (not transfer or change) and (not change or key == "device_s" or transfer>0),
                      "transfer timing")
            ops, full = workload(job, case.n, start, length)
            for key, value in (("fft_units", ops), ("full_charge", full)):
                check(math.isclose(float(v[key]), case.count*value, rel_tol=2.e-12),
                      (tag, start, key))
            normal += ops*case.count
            conservative += full*case.count
        check(projects == sum(int(r["rescales"]) for r in members), "final projection count")
        check(tuple(int(conf[x]) for x in ("k", "pulse", "steps")) == (k, pulse, total)
              and math.isclose(float(conf["fft_units"]), normal, rel_tol=2.e-12)
              and 0 < float(conf["setup_s"]) < 1.e4 and int(conf["buffer_bytes"]) > 0,
              "invalid setup")
        keys = ("wall_s", "device_s", "fft_units", "full_charge", "transfer_s", "transfer_device_s")
        v = {key: sum(float(r[key]) for r in ordered[tag]) for key in keys}
        check(math.isclose(v["full_charge"], conservative, rel_tol=2.e-12), "full charge")
        request_count = (sum(int(r["requests"]) for r in members) if job["main"] else None)
        cost[tag] = dict(**v, steps=total, setup_s=float(conf["setup_s"]),
                         job_s=v["wall_s"]+float(conf["setup_s"]), k=k, pulse=pulse,
                         failed=int(failed[tag].sum()), projects=projects,
                         failed_ids=np.asarray(case.ids)[failed[tag]].tolist(),
                         first_failure=min((float(r["failed_time"]) for r in members
                                            if r["failed_time"]), default=None),
                         projected=sum(int(r["rescales"]) > 0 for r in members),
                         requested=request_count,
                         min_factor=min(float(r["min_factor"]) for r in members))
    return cost, failed

