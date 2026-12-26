"""Offline verification of the sealed 36-method Halo contest, without running a solver."""
import argparse
import ast
import json
import math
from pathlib import Path

from registry import (HERE, ROOT, EXP, PREV, CASE, PINS, old, host, check, digest, load,
                      rows, clock, pin_static, registration)
import audit_color as alt
import audit_deviator as base
from audit_stats import BUDGET, paired


def packed(job):
    # These two bookkeeping fields are only for the earlier channel counter.
    return job if "compressed" in job else dict(job, compressed=True, channels=4)


def workload(job, n, start, frames):
    result = old.workload(packed(job), n, start, frames)
    if "compressed" not in job:
        k, pulse = clock(job)
        calls = frames*k*(1+(start < pulse))+9*(start in (0, pulse))
        check(pulse == 6 and result == (4*calls,)*2, ("packed FFT ledger", job["tag"]))
    return result


def totals(case, jobs):
    data = old.totals(case, {t: packed(j) for t, j in jobs.items()})
    for tag, job in jobs.items():
        if "compressed" in job:
            continue
        p, d = job["main"], data[tag]
        check(d["calls"] == (case.horizon+6)*p["k"]+18 and d["width"] == 3*case.n//2
              and d["inverse_2d"] == d["forward_2d"] == 2*d["calls"], "packed total")
        d.update(subset=p["subset"], hidden_real=0 if p["subset"] == "bare" else 2*case.n)
    return data


def verify_plans(case, jobs):
    controls = {t: j for t, j in jobs.items() if "compressed" in j}
    active = {t: packed(j) for t, j in jobs.items() if "compressed" not in j}
    # Only the trusted local plan override and earlier host loops. No actual FFT or CUDA.
    class Parent(host.recorder("transport")):
        make_fft = host.Recorder.make_fft
    tree = ast.parse("class Probe(Parent): pass")
    tree.body[0].body = [host.definition(ROOT/"padded.py", "make_fft", "Packed")]
    env = dict(Parent=Parent)
    exec(compile(tree, "packed_host", "exec"), env)
    trace = old.bind(host.trace, recorder=lambda _: env["Probe"])
    return host.verify_plans(case, controls)+old.bind(host.verify_plans, trace=trace)(case, active)


def input_lock(case, spec, cfg, jobs, lock, folder, starts):
    check(digest(EXP/PREV) == PINS[PREV], "wrong control lock")
    prior = load(EXP/PREV)
    legacy = {j["tag"]: j for j in prior["jobs"]}
    info = registration(spec, cfg, legacy)
    info.update(base.input_lock(case, spec, prior, legacy, EXP/PREV, folder, starts))
    return info


def amortized(case, spec, cfg, jobs, costs, root):
    entries = []
    def read_cost(name):
        path = root/"transport"/name
        check(spec["code"][name] == digest(path), "calibration digest")
        [c] = [v for v in rows(path) if v["src"] == case.src and int(v["n"]) == case.n]
        values = float(c["total_s"]), float(c["units"])
        check(all(0 < v < math.inf for v in values), "calibration cost")
        return values
    legacy = read_cost("fit/calibration_cost.csv")
    new = read_cost("../halo/fit/calibration.csv")
    for tag in cfg["detail"]:
        job, v = jobs[tag], costs[tag]
        method = (job["main"] or {}).get("method")
        seconds, units = (new if "compressed" not in job and method in ("joint", "flux")
                          else legacy if method in ("joint", "flux", "jh", "line", "positive", "ring")
                          else (0., 0.))
        fixed = seconds+v["setup_s"]
        for other, b in costs.items():
            if other == tag:
                continue
            first, end = base.threshold(fixed-b["setup_s"], b["wall_s"]-v["wall_s"])
            i, j = base.threshold(units, b["fft_units"]-v["fft_units"])
            cold = fixed+v["wall_s"]
            entries.append(dict(tag=tag, base=other, offline_s=seconds, solver_s=v["wall_s"],
                job_s=v["job_s"], with_fit_s=cold, base_job_s=b["job_s"], cold_ratio=cold/b["job_s"],
                with_fit_fft=v["fft_units"]+units, base_fft=b["fft_units"], first_wall=first,
                last_wall=end, batches_wall=first if end is None else None, first_fft=i,
                last_fft=j, batches_fft=i if j is None else None))
    return entries


archive = old.bind(old.reserve.archive, ledger=old.bind(old.reserve.ledger, workload=workload))
receipt = old.bind(base.receipt, archive=archive, verify_plans=verify_plans, input_lock=input_lock,
                   amortized=amortized)


def memory(pair, count, cheaper):
    valid = int(pair["common"]) == count
    lo, hi = (float(pair[k]) for k in ("low95", "high95")) if valid else (None, None)
    check(not valid or -math.inf < lo <= hi < math.inf, "invalid 95% interval")
    return dict(tag="halo", base="vector", all_scored=valid, strictly_lower_cost=cheaper,
                low95=lo, high95=hi, within_tolerance=valid and cheaper and lo > -.01,
                improved=valid and cheaper and lo > 0.)


def memory_table(report, folder, count):
    path = folder/"memory.csv"
    data = rows(path)
    review = base.Checks()
    compare = old.bind(base.Checks.table, KEYS=dict(base.KEYS, memory=("tag", "base")))
    compare(review, "memory", [report["vector"]], data)
    # Re-evaluate the published endpoints exactly too. An allclose comparison
    # must never turn an equality into a strict inequality or conceal a sign flip.
    [line] = [v for v in rows(folder/"decision.csv") if v["base"] == "vector"]
    check(line["tag"] == "halo", "primary decision key")
    own = memory(line, count, all(float(line[k+"_ratio"]) < 1. for k in BUDGET))
    if len(data) == 1:
        for key, x in own.items():
            if data[0].get(key) != ("" if x is None else str(x)):
                review.mismatch("memory", "decision/"+key, x, data[0].get(key))
    report["sections"].update(review.stats)
    report["mismatches"] += review.count()
    report["examples"].extend(review.examples[:max(0, 20-len(report["examples"]))])
    report["checked_hashes"]["memory.csv"] = digest(path)
    report["checked_rows"]["memory"] = len(data)


def finish(args, provenance, deployment, stream, metadata, side=256):
    case, folder, _, _, _, jobs, costs, failed, tracks, times = args
    repeats = alt.repeated(jobs, times, tracks, costs)
    orders = base.Orders(jobs)
    run = old.bind(base.finish, Orders=lambda _: orders, totals=totals)
    report = run(args, provenance, deployment, stream, metadata, side)
    report["identical_runs"] = repeats
    strict = {k: costs["halo"][k] < costs["vector"][k] for k in BUDGET}
    report["strict_savings"] = strict
    report["vector"] = memory(report["primary_vs"]["vector"], case.count, all(strict.values()))
    memory_table(report, folder, case.count)
    keep = ~(failed["halo"] | failed["vector"])
    physical = paired(orders.physical["halo"]["log_E"], orders.physical["vector"]["log_E"], keep, 0)
    second = memory(physical, case.count, all(strict.values()))
    changed = any(second[k] != report["vector"][k] for k in ("improved", "within_tolerance"))
    report["reduction_order"].update(full_vector=second, vector_changed=changed)
    report["status"] = ("mismatch" if report["mismatches"] else
                        "sensitive" if changed else report["status"])
    cold = {r["tag"]: r for r in deployment if {r["tag"], r["base"]} == {"halo", "vector"}}
    report["cold_halo_over_vector"] = {k: cold["halo"][k]/cold["vector"][k]
                                        for k in ("with_fit_s", "with_fit_fft")}
    files = [HERE/f for f in ("registry.py", "calibration.py", "audit_memory.py", "PLAN.md",
                               "sources.sha256")]
    files += [EXP/"alternating"/"independent"/f for f in
              ("selection.py", "audit_color.py", "counts.py", "sources.sha256")]
    report["independent_sha256"].update({str(p.relative_to(EXP)): digest(p) for p in files})
    return report


def audit(work, spool, folder, lock, cache, pinned, starts):
    check(lock.resolve() == ROOT/"locked/reserve.json" and digest(lock) == pinned, "Halo roster lock")
    check(all((folder/f).is_file() for f in ("complete.json", "scores.csv", "decision.csv",
          "memory.csv", "verified.json")) and digest(folder/"statistics.npz") ==
          (folder/"statistics.sha256").read_text().split()[0], "sealed scoring required")
    pin_static()
    args, info, deployment = receipt(CASE, folder, lock, cache, pinned, starts)
    stream, metadata = base.prior.opened(work, spool)
    return finish(args, info, deployment, stream, metadata)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "spool", "cache", "starts"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--pinned", required=True, help="previously reviewed SHA-256 of Halo lock")
    p.add_argument("--folder", type=Path, default=ROOT/"results/reserve")
    p.add_argument("--lock", type=Path, default=ROOT/"locked/reserve.json")
    p.add_argument("--out", type=Path)
    args = vars(p.parse_args())
    target = args.pop("out")
    report = audit(**args)
    result = json.dumps(report, allow_nan=False, default=lambda x: x.item(), indent=2)+"\n"
    if target is None:
        print(result, end="")
    else:
        tmp = target.with_suffix(".tmp")
        tmp.write_text(result)
        tmp.replace(target)
        print(report["status"], report["blocks"], report["mismatches"], "both_controls",
              report["both_registered_pass"], "vector", report["vector"])
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
