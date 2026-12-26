"""Offline audit of the locked alternating-quadrature contest. Never launches a solver."""
import argparse
import json
from pathlib import Path

from counts import HERE, EXP, ROOT, CASE, archive, totals, verify_plans, check, old, digest, load
from selection import PREV, registration, canonical, sources
import audit_deviator as base
from audit_stats import BUDGET, paired


def input_lock(case, spec, cfg, jobs, lock, folder, starts):
    previous = load(EXP/PREV)
    legacy = {j["tag"]: j for j in previous["jobs"]}
    info = registration(spec, cfg, legacy)
    info.update(base.input_lock(case, spec, previous, legacy, EXP/PREV, folder, starts))
    return info


receipt = old.bind(base.receipt, archive=archive, verify_plans=verify_plans, input_lock=input_lock)


def repeated(jobs, times, tracks, costs):
    """A global winner and its within-rule counterpart need not be identical."""
    ignore = {"tag", "slot", "wall_s", "device_s", "transfer_s", "transfer_device_s"}
    def clean(rows):
        return [{k: x for k, x in v.items() if k not in ignore} for v in rows]
    first = {}
    duplicates = []
    for tag, job in jobs.items():
        if "compressed" in job:
            continue
        key = canonical(dict(job, tag=""))
        anchor = first.setdefault(key, tag)
        if tag == anchor:
            continue
        for label, records in (("block", times), ("track", tracks)):
            a, b = clean(records[tag]), clean(records[anchor])
            check(len(a) == len(b), ("incomplete repeat", tag, label))
            for i, (x, y) in enumerate(zip(a, b)):
                check(x == y, ("repeat differs", anchor, tag, label, i,
                               [k for k in x if x[k] != y.get(k)]))
        duplicates.append(dict(first=anchor, repeat=tag, identical_blocks=len(times[tag]),
            identical_tracks=len(tracks[tag]), **{k+"_ratio": costs[tag][k]/costs[anchor][k]
            for k in ("device_s", "wall_s", "job_s")}))
    return duplicates


def vector_decision(costs, pair):
    strict = {k: costs["color"][k] < costs["vector"][k] for k in BUDGET}
    lower = all(strict.values())
    better = bool(pair["all_paired"] and pair["low95"] > 0.)
    return dict(strict=strict, lower_cost=lower, higher_accuracy=better, both=better and lower,
                common=pair["common"], gained=pair["gained"], low95=pair["low95"], high95=pair["high95"],
                no_requests=costs["color"]["requested"] == 0,
                no_failures=costs["color"]["failed"] == 0)


def finish(args, provenance, deployment, stream, metadata, side=256):
    _, _, _, _, _, jobs, costs, failed, tracks, times = args
    repeats = repeated(jobs, times, tracks, costs)
    orders = base.Orders(jobs)
    compute = old.bind(base.finish, Orders=lambda _: orders, totals=totals)
    report = compute(args, provenance, deployment, stream, metadata, side)
    report["identical_runs"] = repeats
    report["vector"] = vector_decision(costs, report["primary_vs"]["vector"])
    keep = ~(failed["color"] | failed["vector"])
    physical = paired(orders.physical["color"]["log_E"], orders.physical["vector"]["log_E"], keep, 0)
    second = vector_decision(costs, dict(physical, all_paired=bool(keep.all())))
    reduction = report["reduction_order"]
    reduction.update(full_vector=second, vector_changed=second["higher_accuracy"] !=
                     report["vector"]["higher_accuracy"])
    if reduction["vector_changed"] and report["status"] == "ok":
        report["status"] = "sensitive"
    # Charge each side its recorded calibration in a separate sensitivity.
    cold = {r["tag"]: r for r in deployment if (r["tag"], r["base"]) in
            (("color", "vector"), ("vector", "color"))}
    report["cold_color_over_vector"] = {k: cold["color"][k]/cold["vector"][k]
                                        for k in ("with_fit_s", "with_fit_fft")}
    files = ("selection.py", "counts.py", "audit_color.py", "PLAN.md", "sources.sha256")
    report["independent_sha256"].update({str((HERE/f).relative_to(EXP)): digest(HERE/f) for f in files})
    return report


def audit(work, spool, folder, lock, cache, pinned, starts):
    check(lock.resolve() == ROOT/"locked/reserve.json", "wrong alternating lock path")
    # Seal and score checks precede any trajectory, input array, or block access.
    check(digest(lock) == pinned and (folder/"complete.json").is_file(), "lock or seal not ready")
    check(digest(folder/"statistics.npz") == (folder/"statistics.sha256").read_text().split()[0]
          and all((folder/f).is_file() for f in ("scores.csv", "decision.csv", "verified.json")),
          "score not ready")
    sources(None)
    args, provenance, deployment = receipt(CASE, folder, lock, cache, pinned, starts)
    stream, metadata = base.prior.opened(work, spool)
    return finish(args, provenance, deployment, stream, metadata)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "spool", "cache", "starts"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--folder", type=Path, default=ROOT/"results/reserve")
    p.add_argument("--lock", type=Path, default=ROOT/"locked/reserve.json")
    p.add_argument("--pinned", required=True, help="reviewed SHA-256 of the alternating roster")
    p.add_argument("--out", type=Path)
    kwargs = vars(p.parse_args())
    target = kwargs.pop("out")
    report = audit(**kwargs)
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
