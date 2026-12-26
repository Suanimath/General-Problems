"""CPU-only independent schedule for the 50-member LI panel, including all RK restarts."""
from __future__ import annotations

from hashlib import sha256
import math
import os
from pathlib import Path
import sys

for variable in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
                 "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT, EXP = HERE.parent, HERE.parents[1]


def pinned(name):
    return {k: h for h,k in (r.split() for r in (HERE/name).read_text().splitlines())}


TOOLS = pinned("tools.sha256")
for path, h in TOOLS.items():
    if sha256((EXP/path).read_bytes()).hexdigest() != h:
        raise ImportError("changed independent tool "+path)

sys.path[:0] = [str(EXP/j/"independent") for j in ("cascade", "match")]
import audit_tail as tail
import clocking as counter
import certify
import audit_match as paired
import match_fields
import match_ledger as native
import orders
from clocking import check, load, digest, rows, hash_text, np, old
from match_ledger import array_id, close, MAC, LI_SHA, LI_DT, PRICE
from audit_sweep import ATOL, RTOL

bind = old.bind
CASE = native.Case("next50", "kf", "train", 64, 0, 50, 499, 99, bits=32)
FIRST = 2026126650
TAGS = ("li", "ladder", "low_line", "micro", "low_jh", "low_ngm6", "ladder_free",
        "twin_jh163", "twin_ngm6", "flux", "vector", "band")
LI = dict(tag="li", pulse=0, k=142.5, src="kf", family="interpolation", main=None)
check(CASE.chunks() == [(0, 6)] + [(6+10*i, 10) for i in range(49)] + [(496, 3)]
      and CASE.even().tolist() == list(range(100, 500, 2)) and native.SEED+4000 == FIRST,
      "registered calendars")


def schedule(job):
    return native.schedule(job) if job["tag"] == "li" else counter.clock(job)


def steps(job, t):
    return native.advances(job, t) if job["tag"] == "li" else counter.count(job, t)


def charge(job, n, start, size):
    f = native.charge if job["tag"] == "li" else counter.workload
    return f(job, n, start, size)


def frequency(job, t):
    k, pulse = schedule(job)
    return k*(job.get("multiple", 2) if t < pulse else 1)


def instant(case, job, native_step):
    if job["tag"] == "li":
        return native_step*LI_DT
    k, pulse = schedule(job)
    first = frequency(job, 0)
    return case.interval*(min(native_step, pulse*first)/first + max(0, native_step-pulse*first)/k)


def health(case, job, records, ids):
    """The prefix multiplier is per job. A native failure is counted before envelope censoring."""
    tag = job["tag"]
    total = int(steps(job, case.horizon))
    failed = []
    for r, ident in zip(records, ids, strict=True):
        check(all(r[k] == str(v) for k, v in ident.items()), (tag, "input identity"))
        f = int(r["failed_step"])
        failed.append(f)
        done = f or total
        actual = int(r["rescales"])
        check(0 <= f <= total and int(r["steps_done"]) == done and 0 <= actual <= done
              and 0 < float(r["min_factor"]) <= 1. and r["peak_is_bound"] == str(tag == "li")
              and 0 <= int(r["capped"]) and math.isfinite(float(r["gap"])), (tag, "status"))
        if f:
            check(close(instant(case, job, f), r["failed_time"]), (tag, "failure time"))
        else:
            check(not r["failed_time"] and 0. < float(r["peak"]) <= 1.e4, (tag, "peak"))
        if tag == "li":
            v = float(r["max_speed_squared"])
            check(float(r["min_factor"]) == 1. and not actual and 0 <= float(r["roundoff"]) <= 5.e-5
                  and ((f and v > 1.e8) or (not f and v > 0 and close(14*math.sqrt(v), r["peak"]))),
                  (tag, "LI speed bound"))
        else:
            check(not r["max_speed_squared"] and not r["roundoff"], (tag, "unexpected LI status"))
        if job["main"]:
            req = int(r["requests"])
            check(0 <= req <= done and actual == req*job["main"]["guard"]
                  and 0 <= float(r["max_correction"]) <= 1., (tag, "guard counts"))
        else:
            check(not r["requests"] and not r["max_correction"], (tag, "spurious guard count"))
        check(not r["attempts"] and not r["largest_excess"], (tag, "unexpected sweep counters"))
    return np.asarray(failed, dtype=int)


def ledger(case, folder, run, jobs):
    members = rows(folder/"tracks.csv")
    ticks = rows(folder/"times.csv")
    check(len(members) == len(jobs)*case.count and len(ticks) == len(jobs)*len(case.chunks()),
          "truncated or duplicate time ledger")
    grouped = {t: [r for r in members if r["tag"] == t] for t in jobs}
    failed = {t: health(case, j, grouped[t], run["ids"]) for t,j in jobs.items()}
    clocks = {t: [] for t in jobs}
    for b, (left, size) in enumerate(case.blocks()):
        order = np.random.default_rng(FIRST+b).permutation(list(jobs))
        for slot, tag in enumerate(order.tolist()):
            j = jobs[tag]
            r = ticks[b*len(jobs)+slot]
            k, pulse = schedule(j)
            rate = frequency(j, left)
            end = int(steps(j, left+size))
            lost = int(((failed[tag] > 0) & (failed[tag] <= end)).sum())
            actual = [int(r[q]) for q in ("block","slot","start","frames","batch","steps_done","failed")]
            check(r["tag"] == tag and actual == [b,slot,left,size,case.count,end,lost]
                  and float(r["k"]) == rate and close(r["dt"], case.interval/rate),
                  (tag, b, "time, sequence, or seed"))
            check(all(hash_text(r[q]) for q in ("first","last","forecast","reduced"))
                  and (not b or r["first"] == clocks[tag][-1]["last"])
                  and 0 <= int(r["exceedances"]) <= size*case.count
                  and int(r["projects"]) >= (int(clocks[tag][-1]["projects"]) if b else 0),
                  (tag, b, "snapshot continuity"))
            for key, shift in (("wall_s","transfer_s"), ("device_s","transfer_device_s")):
                total, move = float(r[key]), float(r[shift])
                handoff = left == pulse > 0
                check(0 < total < 1.e6 and 0 <= move <= total and (handoff or not move) and
                      (not handoff or key != "wall_s" or move > 0.), (tag, b, key))
            standard, full = charge(j, case.n, left, size)
            check(close(r["fft_units"], standard*case.count) and 0 < standard <= full
                  and close(r["full_charge"], full*case.count), (tag, b, "transform cost"))
            clocks[tag].append(r)
    price = {}
    setup = rows(folder/"setup.csv")
    check([q["tag"] for q in setup] == list(jobs), "solver setup sequence")
    for r in setup:
        tag = r["tag"]
        j, c = jobs[tag], clocks[tag]
        k, pulse = schedule(j)
        n = int(steps(j, case.horizon))
        valued = {q: sum(float(v[q]) for v in c) for q in
                  ("wall_s","device_s","transfer_s","transfer_device_s","fft_units","full_charge")}
        elapsed = float(r["setup_s"])
        check(0 < elapsed < 1.e5 and float(r["k"]) == k and int(r["steps"]) == n
              and int(r["pulse"]) == pulse and close(r["fft_units"], valued["fft_units"])
              and int(c[-1]["projects"]) == sum(int(v["rescales"]) for v in grouped[tag]),
              (tag, "aggregate expense"))
        if tag == "li":
            check(0 < float(r["compile_s"]) <= elapsed and not r["buffer_bytes"]
                  and close(valued["fft_units"], case.count*PRICE*(6*n+2*case.horizon+2)),
                  "LI setup")
        else:
            check(int(r["buffer_bytes"]) > 0 and not r["compile_s"], (tag, "buffers"))
        price[tag] = dict(tag=tag, steps=n, setup_s=elapsed, **valued, job_s=elapsed+valued["wall_s"],
            member_wall_ms_per_time=1000*valued["wall_s"]/(case.count*case.horizon*case.interval))
    return grouped, clocks, failed, price


def graph_totals(case, jobs, costs):
    spectral = {tag: j for tag,j in jobs.items() if tag != "li"}
    plans = counter.verify_plans(case, spectral)
    totals = counter.totals(case, spectral)
    for tag, j in spectral.items():
        v = totals[tag]
        if v["compressed"]:
            n = v["width"]
            shape_cost = (n/96)**2*math.log(n, 96)
            normal = v["forward_2d"] + v["inverse_2d"]
            for key, denom in (("fft_units", n), ("full_charge", 2)):
                price = case.count*(normal+v["complex_1d"]/denom)*shape_cost
                check(close(price,costs[tag][key]), (tag, key, "graph total"))
            starts = 1+int(bool(schedule(j)[1]))
            check(v["calls"] == int(steps(j,case.horizon))+9*starts, (tag, "RK starts"))
            v["rk4_starter_steps"] = 3*starts
    n = int(steps(LI, case.horizon))
    totals["li"] = dict(native_steps=n, lower_steps=285*(case.horizon//2)+142*(case.horizon%2),
                        transforms_per_member=6*n+2*(case.horizon+1), forward_2d=3*n+2*case.horizon,
                        inverse_2d=3*n+2, mac_per_step=MAC, mac_batch=n*case.count*MAC,
                        odd_observations=(case.horizon+1)//2, even_observations=case.horizon//2)
    return dict(traced_shapes=plans, totals=totals, cost_by_prefix=tail.li_limits(case,spectral,costs))


def starts_equivalent(jobs, clocks, w):
    """Rebuild the first GPU sample including the possible deconvolution round-trip."""
    g = filter_grid(len(w[0]))
    same, roundtrip = array_id(w), array_id(times_real(times_real(w, 1/g), g))
    changed = []
    for tag,j in jobs.items():
        expected = roundtrip if is_raw(j) else same
        check(clocks[tag][0]["first"] == expected, (tag, "coarse input at t=0"))
        if expected != same:
            changed.append(tag)
    return changed


def is_raw(job):
    return job["tag"] != "li" and (job["main"] or {}).get("method") not in ("ngm4", "ngm6")


def filter_grid(n):
    q = np.add.outer(np.minimum(np.arange(n), n-np.arange(n))**2, np.arange(n//2+1)**2)
    return np.exp(-q.astype(float)*(4*math.pi/n)**2/24)


def times_real(w, scale):
    out = np.empty_like(w)
    out.real = w.real*scale
    out.imag = w.imag*scale
    return out

