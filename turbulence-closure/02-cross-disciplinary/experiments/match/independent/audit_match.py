"""Offline match audit. No forecasts, accelerator libraries, or raw KF files."""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from match_ledger import (CASES, HERE, MATCH, ROOT, MAC, advances, check, digest, inspect,
                          ledger, np, rows, schedule)
from match_fields import Physical, historical, public, recover
from reserve_audit import frontier
from audit_stats import contrasts, summary
from audit_sweep import ATOL, RTOL, Checks, KEYS
from sweep_contract import DRAWS
from sweep_fields import METRICS, distance
from sweep_scores import draws, marginal, pairs

KEYS.update(even=("tag", "trajectory"), even_pairs=("tag", "base", "metric"),
            effective=("tag", "trajectory"), decision=("tag", "base"), frontier=("tag",))


def effective(case, job, tracks, over):
    result = []
    for record, limit in zip(tracks, over, strict=True):
        native = int(record["failed_step"])
        d = dict(record, native_step=native, first_over=int(limit))
        if limit:
            index = int(advances(job, int(limit)))
            check(not native or index < native, "non-live envelope trigger")
            d.update(failed_step=index, failed_time=int(limit)*case.interval)
        result.append(d)
    return result


def even_scores(case, data, masks, reps):
    reference = data["public"]["even"]
    values = {t: distance(a["even"], reference, case.n//2) for t, a in data.items()}
    individual, change = [], []
    pending = defaultdict(list)
    for left, a in values.items():
        ok = ~masks[left]
        for j, member in enumerate(case.ids):
            individual.append(dict(tag=left, trajectory=member, success=bool(ok[j]),
                                   **{k: v[j] if ok[j] else None for k, v in a.items()}))
        if left == "public":
            continue
        for right, b in values.items():
            if right in (left, "public"):
                continue
            good = ok & ~masks[right]
            n = int(good.sum())
            for key in METRICS:
                d = dict(tag=left, base=right, metric=key, n_pairs=n)
                change.append(d)
                if not n:
                    d.update(dict.fromkeys(("candidate", "reference", "gain", "reduction_pct",
                                             "wins", "losses", "ties", "minimum", "maximum",
                                             "low", "high")))
                    continue
                x, y = a[key][good], b[key][good]
                delta = y-x
                d.update(candidate=x.mean(), reference=y.mean(), gain=delta.mean(),
                         reduction_pct=100*delta.mean()/y.mean() if y.mean() > 0 else None,
                         wins=int((x < y).sum()), losses=int((x > y).sum()),
                         ties=int((x == y).sum()), minimum=delta.min(), maximum=delta.max())
                pending[n].append((d, delta))
    for n, group in pending.items():
        resample = draws(n, reps)
        for start in range(0, len(group), 32):
            part = group[start:start+32]
            y = resample @ np.stack([r for _, r in part], axis=-1)
            bands = np.quantile(y, [.025, .975], axis=0).T
            for (d, _), interval in zip(part, bands, strict=True):
                d.update(low=interval[0], high=interval[1])
    return dict(even=individual, even_pairs=change)


def comparisons(case, jobs, cfg, data, masks, entries, costs, clocks, reps=DRAWS):
    scores, tables = marginal(case, data, masks, entries)
    pulses = {t: dict(pulse=schedule(j)[1]) for t, j in jobs.items()}
    tables.update(pairs(case, pulses, cfg, scores, masks, costs, clocks, reps=reps))
    tables.update(even_scores(case, data, masks, reps))
    active = {tag: scores[tag] for tag in jobs}
    charged = {tag: dict(c, failed=int(masks[tag].sum())) for tag, c in costs.items()}
    available = np.ones(case.count, bool)
    measures = summary(case, active, masks, charged, available)
    contrasts_table = contrasts(case, cfg["primary"], active, masks, costs, available)
    for base, r in contrasts_table.items():
        registered = base == "li" and case.bits == 32
        paired_benefit = r["common"] > 0 and r["low975"] > 0
        stability = (not r["candidate_failed"] and r["base_failed"] > 0
                     and r["exact_two_sided"] < .025)
        r.update(registered=registered,
                 under_wall_and_device=r["wall_s_ratio"] <= 1 and r["device_s_ratio"] <= 1,
                 meets_joint=bool(registered and r["within"] and stability and paired_benefit))
    tables.update(effective=[q for tag in jobs for q in entries[tag]], cost=list(costs.values()),
                  decision=[dict(tag=cfg["primary"], base=t, **r) for t, r in contrasts_table.items()],
                  frontier=frontier(measures))
    return measures, tables


def inspect_results(folder, data, tables, delta):
    """Open the newly evaluated statistics only after every score is reconstructed."""
    verify = Checks()
    path = folder/"statistics.npz"
    stats_sha = digest(path)
    check(stats_sha == (folder/"statistics.sha256").read_text().split()[0],
          "published statistics checksum")
    expected = {tag+"_"+k: a for tag, values in data.items() for k, a in values.items()}
    expected["worst_roundoff"] = np.asarray(delta)
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == set(expected), "statistics fields")
        for k, a in expected.items():
            value = z[k]
            check(a.dtype == value.dtype, ("statistics dtype", k))
            if k.endswith("_first_over") or k == "worst_roundoff":
                check(np.array_equal(a, value), ("exact metadata", k))
            verify.array(k, a, value)
    hashes = {path.name: stats_sha}
    for name, table in tables.items():
        f = folder/(name+".csv")
        verify.table(name, table, rows(f))
        hashes[f.name] = digest(f)
    return dict(mismatches=verify.count(), sections=dict(verify.stats), examples=verify.examples,
                checked_files=hashes, checked_rows={k: len(t) for k, t in tables.items()})


def recompute(case, folder, cache, header, cfg, jobs, previous=None, defer_history=False, reps=DRAWS):
    tracks, clocks, native, costs = ledger(case, folder, header, jobs)
    grid = Physical(case.n, case.cells)
    reference, inputs = public(case, grid, header, folder, cache)
    archive = None if defer_history else historical(case, header, folder, reference, previous)
    data = {"public": reference}
    masks = {"public": np.zeros(case.count, bool)}
    effective_rows, diagnostics = {}, {}
    for tag, job in jobs.items():
        try:
            result, diags = recover(case, grid, job, cache, tracks[tag], clocks[tag],
                                    native[tag], inputs)
            diagnostics[tag] = diags
            data[tag] = result
            masked = effective(case, job, tracks[tag], result["first_over"])
            masks[tag] = np.array([int(r["failed_step"]) != 0 for r in masked])
            effective_rows[tag] = masked
            check(np.array_equal(masks[tag], np.isnan(result["first"][:, 0])), "failure masks")
        except (ValueError, OSError, KeyError) as exc:
            raise ValueError(f"{case.name}/{tag}: {exc}") from exc

    measures, tables = comparisons(case, jobs, cfg, data, masks, effective_rows, costs, clocks, reps)
    indices = case.even()
    count = int(advances(jobs["li"], case.horizon))
    units = {"base_step_transforms": 6*count, "observation_transforms": 2*case.horizon,
             "initial_transforms": 2, "nominal_mac_per_step": MAC,
             "mac_total": case.count*count*MAC}
    main = cfg["primary"]
    decision = next(r for r in tables["decision"] if r["base"] == "li")
    both = [r for r in tables["even_pairs"] if r["tag"] == main and r["base"] == "li"]
    events = [dict(trajectory=int(r["trajectory"]), step=int(r["failed_step"]),
                   time=float(r["failed_time"]), nonfinite=not np.isfinite(float(r["max_speed_squared"])),
                   first_over=int(data["li"]["first_over"][i]))
              for i, r in enumerate(tracks["li"]) if int(r["failed_step"])]
    duplicate = [[i, j] for i, a in enumerate(header["ids"]) for j in range(i)
                 if a["input"] == header["ids"][j]["input"]]
    report = dict(group=case.name, primary=main, count=case.count, blocks=len(case.chunks()),
                  origin=case.origin, horizon=case.horizon, full=[case.burn, case.horizon],
                  even=[int(indices[0]), int(indices[-1]), len(indices)], precision=case.bits,
                  historical=archive, native_and_effective=diagnostics, li_units=units,
                  input_matches=sum(q[0]["first"] == header["input"] for q in clocks.values()),
                  full_vs_li=decision, even_vs_li=both, methods=measures, draws=reps,
                  li_native_events=events, duplicate_start_pairs=duplicate,
                  worst_imaginary=grid.reality, direct_vs_fourier=grid.worst.tolist(),
                  first_errors_direct_vs_fourier=grid.cross.tolist(), rtol=RTOL, atol=ATOL)
    return report, data, tables


def audit(case, folder, cache, lock, pinned, previous, defer_history):
    header, cfg, jobs, provenance = inspect(case, folder, lock, pinned)
    report, data, tables = recompute(case, folder, cache, header, cfg, jobs, previous, defer_history)
    report.update(inspect_results(folder, data, tables,
                                  report["native_and_effective"]["li"]["worst_roundoff"]))
    report["status"] = ("mismatch" if report["mismatches"] else
                        "history_pending" if defer_history else "ok")
    report["provenance"] = dict(**provenance, reference=digest(cache/"reference_inputs.npz"))
    main, li = [report["methods"][name] for name in (cfg["primary"], "li")]
    fit = provenance["shared_fit"]
    cold = main["job_s"] + fit["seconds"] + provenance["spectral_compile_s"]
    report["cold_primary"] = dict(seconds=cold, ratio_vs_li_job=cold/li["job_s"],
                                  ratio_with_fit_fft=(main["fft_units"]+fit["units"])/li["fft_units"])
    code = {"match": ("audit_match.py", "match_ledger.py", "match_fields.py", "PLAN.md"),
            "reserve": ("reserve_audit.py", "reserve_checks.py", "reserve_fields.py"),
            "sweep": ("audit_sweep.py", "sweep_scores.py", "sweep_contract.py", "sweep_fields.py"),
            "transport": ("audit_ledger.py", "audit_stats.py")}
    report["independent_sha256"] = {f"{k}/{f}": digest(ROOT/k/"independent"/f)
                                    for k, files in code.items() for f in files}
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("--cache", type=Path, required=True, help="parent directory of case caches")
    p.add_argument("--results", type=Path, default=MATCH/"results", help="parent of case results")
    p.add_argument("--lock", type=Path, help="group JSON, default ../locked/CASE.json")
    p.add_argument("--pinned", help="optional predeclared group JSON SHA-256")
    hist = p.add_mutually_exclusive_group()
    hist.add_argument("--previous", type=Path, help="override the old steady64/reserve results folder")
    hist.add_argument("--defer-history", action="store_true",
                      help="report history_pending when the previous archive is not ready")
    p.add_argument("--out", type=Path, help="optional summary JSON, default stdout")
    a = p.parse_args()
    report = audit(CASES[a.case], a.results/a.case, a.cache/a.case,
                   a.lock or MATCH/"locked"/(a.case+".json"), a.pinned, a.previous, a.defer_history)
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2,
                      default=lambda x: x.item())+"\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        temp = a.out.with_suffix(".tmp")
        temp.write_text(text)
        temp.replace(a.out)
        print(report["status"], a.case, "rows", sum(report["checked_rows"].values()),
              "mismatches", report["mismatches"], "joint", report["full_vs_li"]["meets_joint"])
    else:
        print(text, end="")
    if report["mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
