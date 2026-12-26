"""Offline audit of 50 sealed trajectories, including partial success, budgets and selection."""
from argparse import ArgumentParser
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

from clocking import (CASE, HERE, ROOT, EXP, PINS, TOOLS, pin_static, base, old, prev, archive,
                      Orders, specialize, totals, verify_plans, check, load, digest, hash_text, rows,
                      np, clock, workload)
from certify import HISTORY, registration, training
from audit_color import repeated
from audit_stats import BUDGET, exact
from sweep_scores import draws

PRIMARY = "ladder"
PRICE = specialize(base.amortized,
                   {'name = "fit/calibration_cost.csv"': 'name = "../cascade/fit/cost.csv"'})


def amortized(case, spec, cfg, jobs, costs, root):
    tables = []
    for new, routine in ((True, PRICE), (False, base.amortized)):
        tags = [t for t in cfg["detail"] if ("profile" in (jobs[t]["main"] or {})) == new]
        tables.extend(routine(case, spec, dict(detail=tags), jobs, costs, root))
    return tables


def duplicate_records(ids, reference):
    overlaps = []
    for i, item in enumerate(ids):
        for field in ("input", "raw"):
            for name, history in [*reference.items(), (CASE.name, ids[:i])]:
                for v in history:
                    if item[field] == v[field]:
                        overlaps.append(dict(trajectory=i, field=field, other=name, index=int(v["trajectory"])))
    return overlaps


def starts_check(folder, starts, prior, spec, pin, first):
    record = load(starts/"starts.json")
    check(record == load(folder/"starts.json") and record["plan"] == pin
          and all(record[k] == spec[k] for k in ("source", "ids", "input"))
          and record["groups_compared"] == {"test": 30, "validate": 40, "reserve": 30}
          and hash_text(record["previous_inputs"]), "start receipts")
    x = np.load(starts/"input.npy", allow_pickle=False)
    check(x.dtype.str == "<c16" and x.shape == (50, 64, 33) and np.isfinite(x).all()
          and old.reserve.array_id(x) == record["input"] and not (x[:, 32].any() or x[:, :, 32].any()
          or x[:, 0, 0].any()) and [old.reserve.array_id(v) for v in x] == [r["input"] for r in spec["ids"]],
          "submitted coarse starts")
    test = [r for r in rows(EXP/HISTORY[0]) if (r["n"], r["steps"], r["origin"], r["model"]) ==
            ("64", "190", "0", "bare")]
    groups = dict(test=test, validate=[first, *load(EXP/HISTORY[1])["ids"]])
    if prior is None:
        default = EXP/"reserve/results/reserve/starts.json"
        if default.is_file():
            prior = default
    if prior is not None:
        path = prior/"starts.json" if prior.is_dir() else prior
        check(digest(path) == record["previous_inputs"], "wrong previous reserve inputs")
        earlier = load(path)
        check(earlier["plan"] == PINS[prev.START], "reserve identity")
        groups["reserve"] = earlier["ids"]
    for name, group in groups.items():
        check([int(v["trajectory"]) for v in group] == list(range(record["groups_compared"][name]))
              and all(hash_text(v[k]) for v in group for k in ("raw", "input")), "prior inputs")
    dups = record["duplicates"]
    check(all(d["other"] in (*record["groups_compared"], CASE.name) and 0 <= d["trajectory"] < 50
              and 0 <= d["index"] < record["groups_compared"].get(d["other"], d["trajectory"])
              and d["field"] in ("input", "raw") for d in dups), "duplicate records")
    known = [d for d in dups if d["other"] in groups or d["other"] == CASE.name]
    check(known == duplicate_records(spec["ids"], groups), "duplicate accounting")
    return dict(explicit_inputs=True, initial_file=digest(starts/"input.npy"), starts=digest(starts/"starts.json"),
                previous_inputs=record["previous_inputs"], duplicate_groups_checked=[*groups, CASE.name],
                duplicates=dups, all_previous_checked="reserve" in groups)


def receipt(work, folder, lock, cache, pinned, starts, prior):
    def validate(case, spec, cfg, jobs, lock, folder, starts):
        train = training(work/"kf/dev-first")
        info = registration(spec, cfg, train)
        info.update(starts_check(folder, starts, prior, spec, pinned, train["first"]))
        return info
    call = old.bind(base.receipt, archive=archive, verify_plans=verify_plans, input_lock=validate,
                    amortized=amortized)
    return call(CASE, folder, lock, cache, pinned, starts)


def opened(work, spool):
    sys.path.insert(0, str(EXP))
    try:
        from cascade import blind
    finally:
        sys.path.pop(0)
    check(Path(blind.__file__).resolve().parent == ROOT/"blind", "incorrect reader")
    info = blind.verified_info(work, spool)
    check(info["shape"] == [50, 500, 256, 256] and info["dtype"] == "<f4" and info["crc32"] == "70db525e"
          and info["fortran_order"] is False and info["uncompressed_bytes"] == 6553600128,
          "unexpected registered member")
    return blind.iter_trajectories(work, spool), info


def li_limits(case, jobs, costs):
    # Prefix diagnostics use a fresh launch from t=0, including the mandatory RK starters.
    # The registered selector uses the full horizon only.
    times = np.arange(1, case.horizon+1)
    li = (6*((285*times+1)//2)+2*times+2)*(64/96)**2*np.log(64.)/np.log(96.)
    result = {}
    for tag, j in jobs.items():
        pulse = clock(j)[1]
        prefix = np.array(workload(j, case.n, 0, pulse)) if pulse else np.zeros(2)
        work = np.array([workload(j, case.n, 0, t) if t <= pulse else
                         prefix+workload(j, case.n, pulse, t-pulse) for t in map(int, times)])
        rec = {}
        for k, curve in zip(("fft_units", "full_charge"), work.T, strict=True):
            check(math.isclose(curve[-1]*case.count, costs[tag][k], rel_tol=2.e-12), "LI cost identity")
            bad = times[curve > li]
            rec[k] = dict(ratio=float(curve[-1]/li[-1]), over_frames=len(bad),
                          last_over=int(bad[-1]) if len(bad) else None, peak_ratio=float((curve/li).max()))
        result[tag] = rec
    return result


def reliability(errors, failures, costs):
    """Use every member in the denominator, including failures. Compare only fixed thresholds."""
    n = len(errors[PRIMARY])
    weights = draws(n, 50000)
    output = {}
    for threshold in (.10, .15, .20):
        hit = {t: (~failures[t] & (x <= threshold)) for t, x in errors.items()}
        good = hit[PRIMARY]
        details = {}
        for t, match in hit.items():
            only, other = int(sum(good & ~match)), int(sum(match & ~good))
            margin = good.astype(float)-match
            low, high = np.quantile(weights@margin, [.025, .975])
            details[t] = dict(hits=int(match.sum()), fraction=float(match.mean()), primary_only=only,
                              other_only=other, exact=exact(only, other), gain=float(margin.mean()),
                              low95=float(low), high95=float(high),
                              primary_within=all(costs[PRIMARY][k] <= costs[t][k] for k in BUDGET))
        output[f"{threshold:.2f}"] = details
    return output


def sensitivity(case, duplicates, scores, failures, costs):
    excluded = sorted({v["trajectory"] for v in duplicates})
    if not excluded:
        return None
    keep = ~np.isin(case.ids, excluded)
    sub = replace(case, count=int(keep.sum()))
    if not sub.count:
        return dict(excluded=excluded, count=0)
    bad = {k: v[keep] for k, v in failures.items()}
    errors = {t: v["log_E"][keep] for t, v in scores.items() if t in failures}
    contrasts = base.prior.contrasts(sub, PRIMARY, {t: dict(log_E=x) for t, x in errors.items()},
                                    bad, costs, np.ones(sub.count, bool))
    passed = base.prior.registration(contrasts)
    return dict(excluded=excluded, count=sub.count, primary_vs=contrasts, both_controls=passed,
                reliability=reliability(errors, bad, costs))


def repeats(jobs, times, tracks, costs):
    # The earlier comparator skips legacy tags. Here compare all equal effective configurations.
    regular = {}
    for tag, job in jobs.items():
        data = dict(job)
        data["spin_enabled"] = data.pop("compressed")
        if data["baseline"] is not None:
            data["baseline"] = dict(data["baseline"], tag="")
        if data.get("multiple") == 2:
            del data["multiple"]
        regular[tag] = data
    return repeated(regular, times, tracks, costs)


def finish(args, info, deployment, stream, meta, side=256):
    case, _, _, _, _, jobs, costs, failed, tracks, times = args
    matched = repeats(jobs, times, tracks, costs)
    limits = li_limits(case, jobs, costs)
    orders = Orders(jobs)
    run = old.bind(base.finish, Orders=lambda _: orders, totals=totals)
    report = run(args, info, deployment, stream, meta, side)
    check(report["primary"] == PRIMARY, "wrong primary")
    errors = {t: orders.native[t]["log_E"] for t in jobs}
    report.update(identical_runs=matched, li_by_horizon=limits, reliability=reliability(errors, failed, costs),
                  deduplicated=sensitivity(case, info["duplicates"], orders.native, failed, costs))
    check({t for t, r in report["primary_vs"].items() if r["registered"]} == {"jh", "ngm6"},
          "registered controls")
    originals = [(p, x) for p, x in TOOLS.items() if p not in report["independent_sha256"]]
    report["independent_sha256"].update(originals)
    for f in ("audit_tail.py", "clocking.py", "design.py", "certify.py", "PLAN.md",
              "sources.sha256", "independent.sha256"):
        report["independent_sha256"]["cascade/independent/"+f] = digest(HERE/f)
    return report


def audit(work, spool, folder, lock, cache, pinned, starts, reserve=None):
    check(lock.resolve() == ROOT/"locked/next50.json" and digest(lock) == pinned, "unexpected plan")
    check(all((folder/f).is_file() for f in ("complete.json", "scores.csv", "decision.csv", "verified.json",
              "starts.json", "amortized.csv", "frontier.csv"))
          and digest(folder/"statistics.npz") == (folder/"statistics.sha256").read_text().split()[0],
          "sealed forecasts and completed scoring required")
    pin_static()
    args, info, deployment = receipt(work, folder, lock, cache/CASE.name, pinned, starts, reserve)
    stream, meta = opened(work, spool)
    return finish(args, info, deployment, stream, meta)


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("work", "spool", "cache", "starts"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--reserve", type=Path, help="prior 30-member starts directory or starts.json")
    p.add_argument("--pinned", required=True, help="previously recorded SHA-256 of locked/next50.json")
    p.add_argument("--folder", type=Path, default=ROOT/"results/next50")
    p.add_argument("--lock", type=Path, default=ROOT/"locked/next50.json")
    p.add_argument("--out", type=Path)
    params = vars(p.parse_args())
    target = params.pop("out")
    report = audit(**params)
    text = json.dumps(report, allow_nan=False, default=lambda x: x.item(), indent=2)+"\n"
    if target is None:
        print(text, end="")
    else:
        path = target.with_suffix(".tmp")
        path.write_text(text)
        path.replace(target)
        print(report["status"], report["blocks"], "mismatches", report["mismatches"], "both_controls",
              report["both_registered_pass"], "all_previous_checked", report["provenance"]["all_previous_checked"])
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

