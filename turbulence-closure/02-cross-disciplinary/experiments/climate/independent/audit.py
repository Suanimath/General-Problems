"""CPU-only sealed-window audit. A group must be explicitly released before use."""
from __future__ import annotations

import os
for key in ("BLIS_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from functools import lru_cache
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from ledger import (BOOT, COUNT, HERE, H, REPS, WINDOWS, array_sha, check,
                    extract_tracks, roster, rows, sha, verify_costs, verify_seal)
from spectra import NAMES, Grid, spectrum_error, spectrum_row

METRICS = ("log_E", "rel_E", "rel_Z")
ORDER = ("wave", "wave128", "wave_line128", "wave_line", "fast", "quick", "line",
         "band", "plain", "jh_guard", "ngm6_guard", "wave_jh", "wave_ngm6",
         "ngmr_econ", "sdmm2_econ", "ngm6", "jh", "ngmr", "sdmm2")


def save_csv(path, values):
    names = dict.fromkeys(k for row in values for k in row)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)


def binomial(left, right):
    n = left + right
    return min(1., 2*sum(math.comb(n, k) for k in range(min(left, right)+1))/2**n)


@lru_cache(maxsize=1)
def weights(n):
    """Reuse common paired draws only within the same eligible sample size."""
    rng = np.random.Generator(np.random.PCG64(BOOT))
    draws = rng.integers(0, n, size=(REPS, n))
    matrix = np.zeros((REPS, n), float)
    np.add.at(matrix, (np.arange(REPS)[:, None], draws), 1.)
    return matrix/n


def contrasts(w, outcomes, costs):
    tags = list(dict.fromkeys(t for t in (*ORDER, *outcomes) if t in outcomes))
    pairs = []
    todo = {}
    primary = "fast" if w.origin else "wave"
    for a, b in combinations(tags, 2):
        scores_a, scores_b = outcomes[a], outcomes[b]
        native = costs[a]["native"] == costs[b]["native"] == w.n
        common, i_only, j_only = [], 0, 0
        for i, (irow, jrow) in enumerate(zip(scores_a, scores_b, strict=True)):
            if irow is not None and jrow is not None:
                common.append(i)
            i_only += irow is None and jrow is not None
            j_only += irow is not None and jrow is None
        n, all_tracks = len(common), len(scores_a)
        ratios = {k+"_ratio": costs[a][k]/costs[b][k] for k in
                  ("wall_s", "device_s", "fft_units", "planned_s", "inclusive_s")}
        within = all(ratios[k] <= 1 for k in ("wall_s_ratio", "device_s_ratio", "fft_units_ratio"))
        row = dict(candidate=a, comparator=b, primary=int(a == primary and b == "ngm6"
                   and w.name in ("steady64", "stress64")), common=n,
                   complete_pair=int(n == all_tracks), same_grid=int(native),
                   only_candidate_failed=i_only, only_comparator_failed=j_only,
                   both_failed=all_tracks-n-i_only-j_only,
                   absolute_failure_reduction=(j_only-i_only)/all_tracks,
                   exact_p=binomial(i_only, j_only), within_budget=int(within), **ratios)
        pairs.append(row)
        if not common:
            continue
        for key in METRICS:
            ca = np.array([scores_a[i][key] for i in common])
            cb = np.array([scores_b[i][key] for i in common])
            change = cb-ca
            row[key+"_candidate"] = ca.mean()
            row[key+"_comparator"] = cb.mean()
            row[key+"_gain"] = change.mean()
            row[key+"_relative"] = change.mean()/cb.mean() if cb.mean() else ""
            if key == "log_E":
                row["wins"] = int(np.sum(change > 0))
                row["ties"] = int(np.sum(change == 0))
                row["losses"] = int(np.sum(change < 0))
                todo.setdefault(n, []).append((row, change))
    for n, batch in todo.items():
        for start in range(0, len(batch), 16):
            subset = batch[start:start+16]
            delta = np.column_stack([v for _, v in subset])
            q = np.percentile(weights(n) @ delta, [2.5, 97.5], axis=0)
            for j, (row, _) in enumerate(subset):
                row.update(low_log_E=q[0, j], high_log_E=q[1, j],
                           positive_common_ci=int(q[0, j] > 0),
                           positive_full_ci=int(q[0, j] > 0 and row["complete_pair"]))
    return pairs


def references(w, grid, raw, ids):
    refs, report, means = [], [], []
    for i, rec in enumerate(ids):
        # This is the sole observation slice. No unrelated frame enters a digest.
        segment = raw[i, w.origin:w.origin+w.horizon+1]
        check(len(segment) == w.horizon+1, "Truncated observation window")
        check(array_sha(segment[0]) == rec["raw"], "Wrong archived initial frame")
        r = grid.summarize(grid.reference(segment), w.burn)
        refs.append(r)
        means.append(spectrum_row("reference", i, r))
        report.append(dict(trajectory=i, raw=rec["raw"], source_window=array_sha(segment),
                           **dict(zip(NAMES, r.scalar)), max_vorticity=r.max_vort))
    return refs, report, means


def forecast(w, grid, job, stored, tracks, refs):
    n = len(refs)
    check(stored.shape == (w.horizon+1, n, w.n, w.n//2+1) and stored.dtype == np.complex128
          and stored.flags.c_contiguous, "Unexpected prediction array")
    outcomes, all_rows, means, successful, matched = [], [], [], [], []
    for i, (rec, ref) in enumerate(zip(tracks, refs, strict=True)):
        series = stored[:, i]
        check(rec["input"] == array_sha(series[0]), "Archived input does not match prediction")
        accepted, checks = grid.inspect(series, ref, rec, job.k)
        failed = int(rec["failed_step"])
        row = dict(tag=job.tag, trajectory=i, steps_done=int(rec["steps_done"]),
                   failed_step=failed, failure_H=failed/job.k if failed else "",
                   duration=H*int(rec["steps_done"])/job.k, peak=float(rec["peak"]),
                   rescales=int(rec["rescales"]), min_factor=float(rec["min_factor"]),
                   capped_stages=int(rec["capped_stages"]), gap=float(rec["gap"]), **checks)
        all_rows.append(row)
        if accepted is None:
            outcomes.append(None)
            continue
        stat = grid.summarize(accepted, w.burn)
        stats = grid.errors(stat, ref)
        row.update(stats)
        outcomes.append(stats)
        successful.append(stat.spectrum)
        matched.append(ref.spectrum)
        means.append(spectrum_row(job.tag, i, stat))
    valid = [v for v in outcomes if v is not None]
    fails = [float(row["failure_H"]) for row in all_rows if row["failed_step"]]
    summary = dict(tag=job.tag, alive=len(valid), failed=len(fails), failure_rate=len(fails)/n,
                   earliest_failure_H=min(fails, default=""), median_failure_H=np.median(fails) if fails else "",
                   rescales=sum(row["rescales"] for row in all_rows),
                   min_factor=min(row["min_factor"] for row in all_rows),
                   capped_stages=sum(row["capped_stages"] for row in all_rows),
                   gap=max(row["gap"] for row in all_rows),
                   monitor_only=sum(row["sampled_witness"] == "monitor_only" for row in all_rows),
                   masked_at_failure=sum(row["sampled_witness"] == "zero" for row in all_rows),
                   max_init_rel=max(row["init_rel"] for row in all_rows),
                   max_hermitian=max(row["hermitian"] for row in all_rows),
                   max_forbidden=max(row["forbidden"] for row in all_rows),
                   suffix_nonzero=sum(row["suffix_zero"] == 0 for row in all_rows))
    if valid:
        for name in valid[0]:
            values = [v[name] for v in valid if v[name] != ""]
            summary[name] = fmean(values) if values else ""
        pooled = spectrum_error(np.mean(successful, axis=0), np.mean(matched, axis=0))
        summary.update({"ensemble_"+k: v for k, v in pooled.items()})
    return outcomes, all_rows, means, summary


def open_source(source):
    raw = np.load(source, mmap_mode="r", allow_pickle=False)
    check(raw.shape == (COUNT, 500, 256, 256) and raw.dtype == np.float32, "Unexpected observations")
    return raw


def run(w, work):
    folder = HERE.parent/"results"/w.name
    cache = work/"long-kf-cache"/w.name
    source = work/"kf"/"v_vort_test.npy"
    history, seal = verify_seal(w, folder, cache)
    print(w.name, "verified sealed outputs", flush=True)
    tracks = extract_tracks(w, rows(folder/"tracks.csv"), count=COUNT)
    more = sorted(folder.glob("setup-resume*.csv"))
    check(bool(more) == bool(seal["resumed"]), "Restart metadata mismatch")
    restart_rows = [r for path in more for r in rows(path)]
    costs = verify_costs(w, rows(folder/"setup.csv"), rows(folder/"times.csv"), tracks, restart_rows,
                         count=COUNT)
    grid = Grid(w.n, w.cells)
    raw = open_source(source)
    refs, reference_rows, means = references(w, grid, raw, tracks["ngm6"])
    del raw
    print(w.name, "read authorized source window", w.origin, w.origin+w.horizon, flush=True)
    all_rows, model_rows, outcomes = [], [], {}
    for name, job in roster(w).items():
        stored = np.load(cache/(name+".npy"), mmap_mode="r", allow_pickle=False)
        values, reports, spectra, summary = forecast(w, grid, job, stored, tracks[name], refs)
        del stored
        all_rows.extend(reports)
        means.extend(spectra)
        outcomes[name] = values
        model_rows.append({**summary, **costs[name]})
        print(name, summary["alive"], summary.get("log_E", ""), flush=True)
    pairs = contrasts(w, outcomes, costs)
    out = HERE/"reports"/w.name
    out.mkdir(parents=True, exist_ok=True)
    payload = {"reference.csv": reference_rows, "tracks.csv": all_rows,
               "means.csv": means, "models.csv": model_rows, "paired.csv": pairs}
    for name, values in payload.items():
        save_csv(out/name, values)
    summary = dict(group=w.name, protocol="a0466a8", source_recorded_by_campaign=history["source"],
                   source_window=[w.origin, w.origin+w.horizon], statistical_window=[w.burn, w.horizon],
                   rows=COUNT, checks={name: sha(HERE/name) for name in
                   ("audit.py", "ledger.py", "spectra.py", "PLAN.md")},
                   machine=history["machine"], modules_s=history["modules_s"], prepare_s=seal["prepare_s"],
                   restart_setup={p.name: sha(p) for p in more},
                   sealed=sha(folder/"complete.json"), outputs={p: sha(out/p) for p in payload},
                   bootstrap=dict(repetitions=REPS, seed=BOOT), numpy=np.__version__)
    (out/"checks.json").write_text(json.dumps(summary, sort_keys=True, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--released-group", required=True, choices=tuple(WINDOWS))
    p.add_argument("--work", required=True, type=Path)
    args = p.parse_args()
    run(WINDOWS[args.released_group], args.work)


if __name__ == "__main__":
    main()
