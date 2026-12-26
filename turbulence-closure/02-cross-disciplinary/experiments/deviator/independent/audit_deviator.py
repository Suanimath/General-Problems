"""Offline audit of the sealed compressed-stress KF reserve contest. No solver imports."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from recount import HERE, EXPERIMENTS, archive, bind, totals, reserve
from reserve_checks import CASE, check, digest, np, rows, array_id, load
import reserve_audit as prior
from orders import Orders
from host_trace import verify_plans
from audit_sweep import Checks, KEYS

ROOT = HERE.parent
UNCHANGED = {"lean": "lean", "old_ngm6": "ngm6", "old_jh": "jh", "band": "band"}
ALIASES = {**UNCHANGED, "vector": "lean", "vector_free": "lean_free",
           "vector_every": "lean_every", "ngm4_mixed": "ngm4", "ngm6_mixed": "ngm6"}
ROSTER = ("ngm6 jh ngm4 fast vector vector_free vector_every ngm6_guard jh_guard "
          "ngm6_safe jh_safe jh135_head tuned_guard_jh tuned_clock_jh jh_tuned_twin_clock "
          "clock_ngm6 strip drift ngm4_mixed ngm6_mixed lean old_ngm6 old_jh band").split()
DETAIL = "vector lean ngm6 jh ngm6_mixed strip drift tuned_clock_jh".split()


def matching(job, old):
    """Restore a legacy alias and verify all physical and numerical settings."""
    j = {k: v for k, v in job.items() if k not in ("compressed", "channels")}
    j["tag"] = old["tag"]
    if j["baseline"]:
        j["baseline"] = dict(j["baseline"], tag=old["tag"])
    check(j == old, ("different reference parameters", job["tag"]))


def input_lock(case, spec, cfg, jobs, lock, folder, starts):
    parent = lock.resolve().parents[2]
    source_plan = parent/"reserve"/"locked"/"reserve.json"
    h = digest(source_plan)
    check(cfg["input_plan"] == h == spec["code"]["../reserve/locked/reserve.json"]
          and cfg["primary"] == "vector", "wrong input lock or primary")
    old = load(source_plan)
    check(old["group"] == cfg["group"] and old["seed"] == cfg["seed"]
          and old["primary"] == "lean", "inconsistent input plan")
    reference = {j["tag"]: j for j in old["jobs"]}
    check(len(reference) == len(old["jobs"]), "duplicate prior tag")
    check(list(jobs) == ROSTER and cfg["detail"] == DETAIL
          and cfg["comparators"] == [m for m in ROSTER if m != "vector"], "registered roster")
    check({m for m, j in jobs.items() if not j["compressed"]} == set(UNCHANGED),
          "uncompressed controls")
    for tag, job in jobs.items():
        matching(job, reference[ALIASES.get(tag, tag)])
        if job["compressed"]:
            name = job["main"]["method"] if job["main"] else job["baseline"]["model"]
            width = {"ngm6": 10, "ngm4": 8}.get(name, 4)
            width = {"ngm6_mixed": 13, "ngm4_mixed": 10}.get(tag, width)
            check(job["channels"] == width, ("replacement width", tag))
    starts = starts or folder
    record = load(starts/"starts.json")
    check(record["plan"] == h and all(record[k] == spec[k] for k in ("source", "input", "ids")),
          "starts.json must identify the prior plan and same inputs")
    if starts != folder and (folder/"starts.json").is_file():
        check(record == load(folder/"starts.json"), "changed copy of starts.json")
    info = dict(input_plan=h, starts=digest(starts/"starts.json"),
                duplicates=record.get("duplicates", []), explicit_inputs=False)
    path = starts/"input.npy"
    if starts != folder or path.is_file():
        a = np.load(path, allow_pickle=False)
        check(a.shape == (case.count, case.n, case.n//2+1) and a.dtype == "<c16"
              and np.isfinite(a).all() and array_id(a) == spec["input"] and
              [array_id(v) for v in a] == [d["input"] for d in spec["ids"]], "submitted input.npy")
        info.update(explicit_inputs=True, initial_file=digest(path))
    return info


def threshold(fixed, saving):
    """Integer batches n >= 1 obeying fixed <= n*saving."""
    if saving > 0:
        return max(1, math.ceil(fixed/saving)), None
    if fixed > saving:
        return None, None
    return 1, None if saving == 0 else math.floor(fixed/saving)


def amortized(case, spec, cfg, jobs, costs, root):
    name = "fit/calibration_cost.csv"
    path = root/"transport"/name
    check(digest(path) == spec["code"][name], "unstamped calibration inputs")
    [cal] = [r for r in rows(path) if r["src"] == case.src and int(r["n"]) == case.n]
    seconds, units = float(cal["total_s"]), float(cal["units"])
    check(0 <= seconds < math.inf and 0 <= units < math.inf, "invalid calibration")
    result = []
    for name in cfg["detail"]:
        item = costs[name]
        model = jobs[name]["main"]
        learned = bool(model and model["method"] in {"joint", "line", "flux", "positive", "ring", "jh"})
        fixed = item["setup_s"] + learned*seconds
        for other, ref in costs.items():
            if other == name:
                continue
            start, end = threshold(fixed-ref["setup_s"], ref["wall_s"]-item["wall_s"])
            first, last = threshold(learned*units, ref["fft_units"]-item["fft_units"])
            result.append(dict(tag=name, base=other, offline_s=seconds*learned,
                solver_s=item["wall_s"], job_s=item["job_s"], with_fit_s=fixed+item["wall_s"],
                base_job_s=ref["job_s"], cold_ratio=(fixed+item["wall_s"])/ref["job_s"],
                with_fit_fft=item["fft_units"]+learned*units, base_fft=ref["fft_units"],
                first_wall=start, last_wall=end, batches_wall=start if end is None else None,
                first_fft=first, last_fft=last, batches_fft=first if last is None else None))
    return result


def compare(folder, case, expected, tables, deployment):
    result = prior.compare(folder, case, expected, tables)
    review = Checks()
    inspect = bind(Checks.table, KEYS=dict(KEYS, amortized=("tag", "base")))
    path = folder/"amortized.csv"
    inspect(review, "amortized", deployment, rows(path))
    result["sections"].update(review.stats)
    result["mismatches"] += review.count()
    result["examples"].extend(review.examples[:max(0, 20-len(result["examples"]))])
    result["checked_hashes"][path.name] = digest(path)
    result["checked_rows"]["amortized"] = len(deployment)
    return result


def receipt(case, folder, lock, cache, pinned=None, starts=None):
    spec, cfg, jobs, costs, failed, track, times, provenance = archive(folder, lock, case, pinned)
    if case == CASE:
        for name in ("propagate.py", "../deviator/engine.py", "../deviator/generate.py",
                     "../climate/cuda/batch.py", "../climate/cuda/envelope.py"):
            check(digest(EXPERIMENTS/"transport"/name) == spec["code"][name],
                  ("unstamped graph", name))
    provenance["host_traces"] = verify_plans(case, jobs)
    for f in ("statistics.npz", "statistics.sha256", "scores.csv", "decision.csv", "verified.json",
              "starts.json", "cost.csv", "frontier.csv", "amortized.csv"):
        check((folder/f).is_file(), ("official scoring not finished", f))
    check(digest(folder/"statistics.npz") == (folder/"statistics.sha256").read_text().split()[0],
          "statistics seal before reading any fields")
    provenance.update(input_lock(case, spec, cfg, jobs, lock, folder, starts))
    deployment = amortized(case, spec, cfg, jobs, costs, lock.resolve().parents[2])
    return (case, folder, cache, spec, cfg, jobs, costs, failed, track, times), provenance, deployment


def finish(args, provenance, deployment, stream, metadata, side):
    case, folder, _, _, _, jobs = args[:6]
    report, tables, data = Orders(jobs).compute(args, stream, metadata, side)
    report["channels_per_member"] = totals(case, jobs)
    # Only after our own computations, consult the published floats and comparisons.
    report.update(compare(folder, case, data, tables, deployment))
    if (folder/"verified.json").is_file():
        check(load(folder/"verified.json") == metadata, "published source seal differs")
    report["status"] = ("mismatch" if report["mismatches"] else
                        "sensitive" if report["reduction_order"]["primary_changed"] else "ok")
    report["provenance"] = provenance
    code = ([HERE/f for f in ("audit_deviator.py", "recount.py", "host_trace.py", "orders.py", "PLAN.md")]
            + [reserve.HERE/f for f in ("reserve_audit.py", "reserve_checks.py", "reserve_fields.py")]
            + [reserve.TRANSPORT/f for f in ("audit_ledger.py", "audit_stats.py")]
            + [reserve.SWEEP/f for f in ("sweep_scores.py", "sweep_fields.py", "sweep_contract.py",
                                       "audit_sweep.py")])
    report["independent_sha256"] = {str(f.relative_to(EXPERIMENTS)): digest(f) for f in code}
    return report


def audit(work, spool, folder, lock, cache, pinned=None, starts=None):
    args, provenance, deployment = receipt(CASE, folder, lock, cache, pinned, starts)
    stream, metadata = prior.opened(work, spool)
    return finish(args, provenance, deployment, stream, metadata, 256)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--spool", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True, help="directory with tag-NNN.npz")
    p.add_argument("--starts", type=Path, help="prior prepare directory with starts.json and input.npy")
    p.add_argument("--folder", type=Path, default=ROOT/"results"/"reserve")
    p.add_argument("--lock", type=Path, default=ROOT/"locked"/"reserve.json")
    p.add_argument("--pinned", help="check SHA-256 of deviator lock")
    p.add_argument("--out", type=Path)
    params = vars(p.parse_args())
    out = params.pop("out")
    report = audit(**params)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2,
                      default=lambda a: a.item())+"\n"
    if out is None:
        print(text, end="")
    else:
        out.parent.mkdir(exist_ok=True, parents=True)
        temp = out.with_suffix(".tmp")
        temp.write_text(text)
        temp.replace(out)
        print(report["status"], "blocks", report["blocks"], "mismatches", report["mismatches"],
              "both_registered_pass", report["both_registered_pass"],
              "rounding_sensitive_pairs", report["reduction_order"]["changed_pairs"])
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
