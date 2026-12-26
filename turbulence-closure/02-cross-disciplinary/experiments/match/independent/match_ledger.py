"""Independent reconstruction of the sealed match schedule and cost ledger."""
from __future__ import annotations

import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from dataclasses import asdict, dataclass
from pathlib import Path
import math
import re
import sys

HERE = Path(__file__).resolve().parent
MATCH = HERE.parent
ROOT = MATCH.parent
sys.path.insert(0, str(ROOT/"reserve"/"independent"))
from reserve_checks import Window, array_id, check, clock, digest, hash_text, load, np, rows
from audit_ledger import workload

SEED = 2026122650
LI_SHA = "eb65937929691a35f9394de91eeb7969bd1f9e8f05f1d43f50942d6a9f376c6c"
LI_DT = 0.007012483601762931
MAC = 9*sum(i*j for i, j in [(2, 64)]+[(64, 64)]*5+[(64, 120)])*64**2
PRICE = (64/96)**2*math.log(64, 96)
ROSTER = ("li", "small", "micro", "micro_free", "lean", "jh", "ngm6", "band",
          "strip", "two_head", "tuned_clock_jh", "tuned_guard_jh")
DETAIL = ["micro", "lean", "li", "small", "micro_free"]
COMPARATORS = ["li", "jh", "ngm6", "lean", "small"]


@dataclass(frozen=True)
class Case(Window):
    bits: int = 32

    def blocks(self):
        start = 0
        while start < self.horizon:
            width = min(6 if start == 0 else 10, self.horizon-start)
            yield start, width
            start += width

    def even(self):
        return np.arange(2*((self.burn+1)//2), self.horizon+1, 2)


CASES = {c.name: c for bits in (32, 64) for c in (
    Case("stationary"+("64" if bits == 64 else ""), "kf", "test", 64, 0, 30, 200, 40,
         origin=25, bits=bits),
    Case("reserve"+("64" if bits == 64 else ""), "kf", "train", 64, 0, 30, 499, 99, bits=bits))}


def schedule(job):
    if job["tag"] == "li":
        return 142.5, 0
    return clock(job)


def advances(job, t):
    """Support both scalar and array-valued relative output indices."""
    if job["tag"] == "li":
        return 285*(t//2)+143*(t % 2)
    rate, prefix = schedule(job)
    return rate*(t+np.minimum(prefix, t))


def charge(job, n, t, length):
    if job["tag"] != "li":
        return workload(job, n, t, length)
    steps = advances(job, t+length)-advances(job, t)
    count = 6*steps+2*length+(2 if t == 0 else 0)
    return (count*PRICE,)*2


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=2.e-12, abs_tol=1.e-15)


def tuning(root, jobs):
    """Recalculate the two eight-window development rankings from unaggregated rows."""
    folder = root/"tuning"
    receipt = load(folder/"choice.json")
    batch, details, picked = [rows(folder/(name+".csv"))
                              for name in ("batches", "windows", "selection")]
    expected = [f"micro{x}_{y}" for x in (145, 165, 185) for y in (50, 100, 150, 200)]
    expected += [f"small{x}_{y}" for x in (145, 180) for y in (112, 135, 150, 163, 200, 250)]
    expected = list(np.random.default_rng(SEED+1).permutation(expected))
    plan = load(folder/"plan.json")
    design = {p["tag"]: p for p in plan["jobs"]}
    files = [root/"tune.py", root/"rules.py", root.parent/"reserve"/"panel.py", root/"TUNE.md"]
    check(len(plan["jobs"]) == len(expected) and list(design) == expected
          and hash_text(plan["input"])
          and plan["code"] == {f.name: digest(f) for f in files}, "development plan identity")
    check([r["tag"] for r in batch] == expected == [r["tag"] for r in picked]
          and all(r["tag"] in expected for r in details), "candidate panel")
    origins = [0, 40, 90, 140, 190, 240, 300, 355]
    ranks = {"micro": [], "small": []}
    for r, selection in zip(batch, picked, strict=True):
        tag = r["tag"]
        family = "micro" if tag.startswith("micro") else "small"
        micro = family == "micro"
        cap, factor = [int(q) for q in tag[len(family):].split("_")]
        p = dict(method="line" if micro else "jh", k=56 if micro else 64, cap=cap/1000,
                 guard=True, rate=factor/100 if micro else 1., A=2. if micro else factor/100,
                 every=4 if micro else 1, mapping="clock", scheme="wide4", angular=False,
                 folded=micro)
        check(design[tag] == dict(tag=tag, src="kf", main=p, early=dict(p, k=2*p["k"],cap=.088),
                                  baseline=None), (tag, "development parameters"))
        units = sum(workload(design[tag], 64, t, n)[0] for t, n in ((0,6), (6,138)))
        check(close(r["units"], 8*units) and close(selection["units"], 8*units),
              (tag, "development work"))
        series = [q for q in details if q["tag"] == tag]
        times = [int(q["origin"]) for q in series]
        available = int(r["failed"]) == 0
        check(len(times)+int(r["failed"]) == 8 and times == sorted(set(times))
              and set(times) <= set(origins), (tag, "development windows"))
        check(selection["complete"] == str(available)
              and int(r["requests"]) == int(selection["triggers"]) >= 0,
              (tag, "development exclusions"))
        if not available:
            check(not selection["criterion"], "score on failed panel")
            continue
        loss = []
        for i, q in enumerate(series):
            omitted = [x for j, x in enumerate(series) if i != j]
            value = .3*float(q["drop_pool"]) + math.fsum(
                scale*math.fsum(float(x[k]) for x in omitted)/7
                for k, scale in (("log_E", .5), ("d_E", .1), ("d_Z", .1)))
            loss.append(value)
        check(min(loss) >= 0 and close(max(loss), selection["criterion"]), (tag, "loss"))
        ranks[family].append((int(r["requests"]) > 0, max(loss), tag))

    for k in ("wall_s", "device_s", "setup_s", "units"):
        check(close(receipt["budget"][k], math.fsum(float(r[k]) for r in batch)), k)
    winners = {k: min(r)[-1] if r else None for k, r in ranks.items()}
    check(winners == receipt["winners"], "wrong development winner")
    for key, default in (("micro", "micro145_100"), ("small", "small145_200")):
        tag = winners[key] or default
        check(jobs[key] == dict(design[tag], tag=key), (key, "choice differs from locked model"))
    micro = jobs["micro"]
    check(jobs["micro_free"] == dict(micro, tag="micro_free", **{
        k: dict(micro[k], guard=False) for k in ("main", "early")}), "guard ablation")
    old = {q["tag"]: q for q in load(root.parent/"reserve"/"locked"/"reserve.json")["jobs"]}
    check(all(jobs[t] == old[t] for t in ROSTER[4:]), "fixed comparators")
    return winners


def inspect(case, folder, lock, pinned=None):
    seal = load(folder/"complete.json")
    data = seal["data"]
    basic = {"run.json", "setup.csv", "times.csv", "tracks.csv"}
    check(basic <= set(data), "missing sealed file")
    resumes = {}
    for file, sha in data.items():
        check(file in basic or re.fullmatch(r"resume-\d+\.csv", file), "unexpected ledger file")
        check(digest(folder/file) == sha, (file, "sealed digest"))
        if file.startswith("resume-"):
            restart = rows(folder/file)
            check([q["tag"] for q in restart] == list(ROSTER) and
                  all(0 < float(q["setup_s"]) < 1.e5 for q in restart), "restart setup")
            resumes[file] = sum(float(q["setup_s"]) for q in restart)

    root = lock.parent.parent
    header, cfg = load(folder/"run.json"), load(lock)
    check(pinned is None or pinned == digest(lock), "pinned lock mismatch")
    check(header["config"] == cfg and cfg["group"] == asdict(case)
          and header["seed"] == cfg["seed"] == SEED and header["ids"]
          and close(case.interval, header["step_duration"]) and close(case.interval, 142.5*LI_DT),
          "group or schedule")
    files = set()
    for name, sha in header["code"].items():
        path = (root/name).resolve()
        check(path.is_relative_to(root.parent.resolve()) and digest(path) == sha,
              (name, "code hash"))
        files.add(path)
    must = {"competition_set.py", "grade.py", "rules.py", "records.py", "run.py", "bridge.py",
            "tune.py", "backend.py", "REGISTER.md", "TUNE.md", "tuning/plan.json", "tuning/batches.csv",
            "tuning/selection.csv", "tuning/windows.csv", "tuning/choice.json",
            "../learned/checkpoint.py", "../learned/li.py", "../learned/tensors.json",
            "../reserve/locked/reserve.json", "../transport/fit/calibration_cost.csv"}
    check({(root/r).resolve() for r in must} | {lock.resolve()} <= files, "unpinned contract")
    check([q["trajectory"] for q in header["ids"]] == case.ids
          and all(hash_text(q[k]) for q in header["ids"] for k in ("input", "raw"))
          and all(hash_text(header[k]) for k in ("input", "source")), "input identity")
    jobs = {j["tag"]: j for j in cfg["jobs"]}
    check(tuple(jobs) == ROSTER and len(jobs) == len(cfg["jobs"]) and
          all(j["src"] == "kf" for j in jobs.values()) and cfg["primary"] == "micro"
          and cfg["reference"] == "li" and cfg["comparators"] == COMPARATORS
          and cfg["detail"] == DETAIL, "roster")
    li, gpu = jobs["li"], header["li"]
    check(li == dict(tag="li", pulse=0, k=142.5, src="kf", family="interpolation", main=None),
          "LI specification")
    count = advances(li, case.horizon)
    check(header["li_sha256"] == cfg["learned_file"] == LI_SHA
          and cfg["learned_step"] == LI_DT and cfg["learned_steps"] == count
          and cfg["mac_total"] == count*case.count*MAC and cfg["nominal_mac"] == MAC
          and case.bits == cfg["precision"] == gpu["bits"]
          and header["hardware"]["precision"] ==
          dict(li=f"float{case.bits}", spectral="float64"), "learning configuration")
    check((gpu["conv"], gpu["fft"], gpu["ifft"], gpu["graph_mac"], gpu["precision"],
           gpu["backend"], gpu["jax"]) == (7, 3, 3, MAC, "highest", "gpu", "0.10.0")
          and hash_text(gpu["lowered"]) and hash_text(gpu["compiled"])
          and header["weights"] == load(root.parent/"learned"/"tensors.json"),
          "learned graph or parameters")
    winners = tuning(root, jobs)
    calibration, = [r for r in rows(root.parent/"transport"/"fit"/"calibration_cost.csv")
                    if r["src"] == "kf" and int(r["n"]) == case.n]
    fit = dict(seconds=float(calibration["total_s"]), units=float(calibration["units"]))
    check(all(0 < x < math.inf for x in fit.values()), "calibration cost")
    provenance = dict(lock=digest(lock), seal=digest(folder/"complete.json"), resumed=seal["resumed"],
                      restart_setup_s=resumes, elapsed_s=seal["elapsed_s"], source=header["source"],
                      input=header["input"], prepare_s=header["prepare_s"], code_count=len(files),
                      spectral_compile_s=header["spectral_compile_s"], development_choices=winners,
                      shared_fit=fit, development_search=load(root/"tuning"/"choice.json")["budget"])
    return header, cfg, jobs, provenance


def health(case, job, track, ids):
    tag = job["tag"]
    k, pulse = schedule(job)
    total = advances(job, case.horizon)
    failures = []
    for r, d in zip(track, ids, strict=True):
        check(all(r[key] == str(v) for key, v in d.items()), (tag, "initial hashes"))
        f = int(r["failed_step"])
        failures.append(f)
        calls = int(r["rescales"])
        check(0 <= f <= total and int(r["steps_done"]) == (f or total)
              and 0 < float(r["min_factor"]) <= 1. and 0 <= calls <= (f or total)
              and r["peak_is_bound"] == str(tag == "li"), (tag, "monitor summary"))
        if f:
            time = f*LI_DT if tag == "li" else case.interval*(
                min(2*k*pulse, f)/(2*k) + max(f-2*k*pulse, 0)/k)
            check(close(time, r["failed_time"]), (tag, "failure clock"))
        else:
            check(not r["failed_time"] and 0 < float(r["peak"]) <= 1.e4, (tag, "healthy peak"))
        if tag == "li":
            speed2 = float(r["max_speed_squared"])
            check(not calls and float(r["min_factor"]) == 1. and 0 <= float(r["roundoff"]) <= 5e-5
                  and ((f and speed2 > 1e8) or
                       (not f and 0 < speed2 <= 1e8 and
                        close(float(r["peak"]), 14*math.sqrt(speed2)))), "LI certificate")
        else:
            check(not r["max_speed_squared"] and not r["roundoff"], "unexpected LI fields")
        if job["main"]:
            req = int(r["requests"])
            check(0 <= req <= (f or total) and calls == job["main"]["guard"]*req
                  and 0 <= float(r["max_correction"]) <= 1., "guard request ledger")
    return np.asarray(failures, dtype=int)


def ledger(case, folder, header, jobs):
    setup, times, tracks = [rows(folder/(k+".csv")) for k in ("setup", "times", "tracks")]
    blocks = case.chunks()
    check([r["tag"] for r in setup] == list(jobs) and len(tracks) == case.count*len(jobs)
          and len(times) == len(blocks)*len(jobs), "setup or ledger size")
    clocks = {m: [] for m in jobs}
    members = {m: [r for r in tracks if r["tag"] == m] for m in jobs}
    first = {t: health(case, j, members[t], header["ids"]) for t, j in jobs.items()}
    for b, (left, n) in enumerate(blocks):
        rng = np.random.default_rng(SEED+1000*list(CASES).index(case.name)+b)
        for slot, index in enumerate(rng.permutation(len(jobs))):
            row = times[len(jobs)*b+slot]
            tag = list(jobs)[index]
            j = jobs[tag]
            k, pulse = schedule(j)
            rate = k*(1+(left < pulse))
            done = advances(j, left+n)
            failed = int(((first[tag] > 0) & (first[tag] <= done)).sum())
            expected = (tag, b, slot, left, n, case.count, done, failed)
            actual = (row["tag"], *[int(row[key]) for key in
                      ("block", "slot", "start", "frames", "batch", "steps_done", "failed")])
            check(actual == expected and float(row["k"]) == rate
                  and close(float(row["dt"])*rate, case.interval), (tag, b, "time grid"))
            prior = clocks[tag][-1] if b else None
            check(all(hash_text(row[p]) for p in ("first", "last", "forecast", "reduced"))
                  and (not b or prior["last"] == row["first"])
                  and int(row["projects"]) >= (int(prior["projects"]) if b else 0)
                  and 0 <= int(row["exceedances"]) <= n*case.count, (tag, b, "continuation"))
            for total, part in (("device_s", "transfer_device_s"), ("wall_s", "transfer_s")):
                secs, switch = float(row[total]), float(row[part])
                handoff = left == pulse > 0
                check(0 < secs < 1.e6 and 0 <= switch <= secs and (handoff or not switch)
                      and (total != "wall_s" or not handoff or switch > 0), (tag, b, part))
            normal, full = charge(j, case.n, left, n)
            check(close(row["fft_units"], normal*case.count)
                  and close(row["full_charge"], full*case.count)
                  and 0 < normal <= full, (tag, b, "transform accounting"))
            clocks[tag].append(row)

    prices = {}
    for entry in setup:
        tag = entry["tag"]
        j, parts = jobs[tag], clocks[tag]
        k, pulse = schedule(j)
        totals = {name: sum(float(r[name]) for r in parts) for name in
                  ("wall_s", "device_s", "transfer_s", "transfer_device_s", "fft_units", "full_charge")}
        count = int(advances(j, case.horizon))
        seconds = float(entry["setup_s"])
        check(float(entry["k"]) == k and int(entry["pulse"]) == pulse
              and int(entry["steps"]) == count and 0 < seconds < 1.e5
              and close(entry["fft_units"], totals["fft_units"])
              and int(parts[-1]["projects"]) == sum(int(r["rescales"]) for r in members[tag]),
              (tag, "setup or totals"))
        if tag == "li":
            check(0 < float(entry["compile_s"]) <= seconds
                  and close(totals["fft_units"], PRICE*case.count*(6*count+2*case.horizon+2)),
                  "LI compile or aggregate accounting")
        else:
            check(int(entry["buffer_bytes"]) > 0, (tag, "spectral buffers"))
        prices[tag] = dict(tag=tag, steps=count, setup_s=seconds, **totals,
                           job_s=totals["wall_s"]+seconds,
                           member_wall_ms_per_time=1000*totals["wall_s"]/
                           (case.interval*case.count*case.horizon))
    return members, clocks, first, prices
