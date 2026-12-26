"""Fourth-window contract. Dependencies are earlier independent CPU tools only."""
from __future__ import annotations

import os
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

from dataclasses import asdict
import math
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RESERVE = HERE.parent
EXPERIMENTS = RESERVE.parent
TRANSPORT = EXPERIMENTS/"transport"/"independent"
SWEEP = EXPERIMENTS/"sweep"/"independent"
sys.path[:0] = [str(TRANSPORT), str(SWEEP)]

from audit_ledger import GROUPS, Group, SEED, check, clock, digest, ledger, rows
from sweep_contract import array_id, load

CONTROLS = ("ngm6", "jh")


class Window(Group):
    """Bridge both offline toolkits without importing the production scheduler."""
    def chunks(self):
        return list(self.blocks())

    def members(self):
        return self.ids


CASE = Window("reserve", "kf", "train", 64, 0, 30, 499, 99)
# The old ledger permutes with SEED + 1000*ordinal + b. Add exactly one local
# entry to the imported in-memory table, leaving the earlier ordinals invariant.
GROUPS.setdefault("reserve", CASE)
check(list(GROUPS).index("reserve") == 3 and SEED == 2026122611, "unexpected calendar")


def hash_text(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def inspect_seal(folder, lock, case, pinned=None):
    """Verify the forecast before opening the source or the published scores."""
    mark = load(folder/"complete.json")
    files = mark["data"]
    expected = {"run.json", "setup.csv", "tracks.csv", "times.csv"}
    check(expected <= files.keys(), "incomplete forecasting seal")
    for name, sha in files.items():
        check(name in expected or re.fullmatch(r"resume-\d+\.csv", name), "unexpected ledger file")
        check(digest(folder/name) == sha, ("forecast checksum", name))
    spec, cfg = load(folder/"run.json"), load(lock)
    check((pinned is None or pinned == digest(lock)) and cfg == spec["config"]
          and cfg["group"] == asdict(case) and cfg["seed"] == spec["seed"] == SEED,
          "different locked schedule or seed")
    check(math.isclose(spec["step_duration"], case.interval, rel_tol=1.e-15),
          "wrong save interval")
    ids = spec["ids"]
    check([v["trajectory"] for v in ids] == case.ids and
          all(hash_text(v[k]) for v in ids for k in ("raw", "input"))
          and hash_text(spec["input"]) and hash_text(spec["source"]), "missing input identity")
    code = spec["code"]
    checked = []
    # All paths in a march.run seal are relative to the common transport code,
    # including the ../reserve/... path of this group's own lock.
    root = lock.resolve().parents[2]
    for rel, value in code.items():
        dest = (root/"transport"/rel).resolve()
        check(not Path(rel).is_absolute() and dest.is_relative_to(root) and dest.is_file()
              and digest(dest) == value, ("registered code differs", rel))
        checked.append(dest)
    check(lock.resolve() in checked, "missing schedule digest")
    jobs = {j["tag"]: j for j in cfg["jobs"]}
    check(len(jobs) == len(cfg["jobs"]) and all(
        tag.isascii() and tag.isidentifier() and tag not in ("public", "dns")
        and j["src"] == "kf" for tag, j in jobs.items()), "invalid entrant list")
    check(cfg["primary"] in cfg["detail"] and cfg["primary"] not in cfg["comparators"]
          and cfg["comparators"][:2] == list(CONTROLS)
          and set(cfg["detail"]+cfg["comparators"]) <= jobs.keys(), "registered contrasts")
    for tag in CONTROLS:
        control = jobs[tag]["baseline"]
        check(control and control["model"] == tag and control["family"] == "cn"
              and control["k"] == 48 and control["pulse"] == 0 and control["jh_gain"] == 1.,
              ("control differs from preregistration", tag))
    return spec, cfg, jobs, mark


def archive(folder, lock, case, pinned=None):
    spec, cfg, jobs, mark = inspect_seal(folder, lock, case, pinned)
    costs, failed = ledger(folder, case, jobs, spec["ids"])
    tracks, clocks = rows(folder/"tracks.csv"), rows(folder/"times.csv")
    track = {m: [v for v in tracks if v["tag"] == m] for m in jobs}
    timed = {m: [v for v in clocks if v["tag"] == m] for m in jobs}
    # Independent permutation on tag strings, in addition to the ordinal check.
    for b, _ in enumerate(case.blocks()):
        sequence = np.random.default_rng(2026122611+3000+b).permutation(list(jobs))
        for tag, row in zip(sequence, clocks[b*len(jobs):(b+1)*len(jobs)], strict=True):
            check(row["tag"] == tag and all(hash_text(row[k])
                  for k in ("first", "last", "forecast", "reduced")), ("block identity", b, tag))
    resumes = {}
    for name in mark["data"]:
        if name.startswith("resume-"):
            setup = rows(folder/name)
            check([s["tag"] for s in setup] == list(jobs) and all(
                0 < float(s["setup_s"]) < 1.e4 for s in setup), "restart plan")
            resumes[name] = math.fsum(float(s["setup_s"]) for s in setup)
    provenance = dict(lock=digest(lock), seal=digest(folder/"complete.json"),
                      restart_setup_s=resumes, source=spec["source"], input=spec["input"],
                      code_entries=len(spec["code"]), resumed=mark.get("resumed"),
                      starts_equal=sum(t[0]["first"] == spec["input"] for t in timed.values()),
                      prepare_s=spec.get("prepare_s"), compile_s=spec.get("compile_s"),
                      elapsed_s=mark.get("elapsed_s"))
    return spec, cfg, jobs, costs, failed, track, timed, provenance


def monitor(case, job, o, final, right, row, previous):
    """Cross-check failures, work clocks, counters and transfer continuity."""
    k, pulse = clock(job)
    total = k*(right+min(right, pulse))
    check(o.ndim == 2 and o.shape[0] == case.count and o.shape[1] >= 21
          and o.dtype == np.float64 and np.isfinite(o[:, :11]).all(), "monitor layout")
    reached = np.where(final <= total, final, 0)
    check(np.array_equal(o[:, 5], reached)
          and np.array_equal(o[:, 4], np.where(reached, reached, total)), "monitor failure step")
    check(np.all((o[:, 8] > 0) & (o[:, 8] <= 1))
          and np.all((o[:, 7] >= 0) & (o[:, 7] <= o[:, 4]))
          and np.all(o[:, 7] == np.floor(o[:, 7])) and int(row["projects"]) == o[:, 7].sum(),
          "projection count or minimum factor")
    check(np.all(o[reached == 0, 6] <= 1.e4), "uncensored peak violation")
    keys = {4: "steps_done", 5: "failed_step", 6: "peak", 7: "rescales", 8: "min_factor",
            9: "capped", 10: "gap"}
    main = job["main"]
    if main or job["baseline"]["family"] == "sweep":
        check(np.all((o[:, 19] >= o[:, 7]) & (o[:, 19] <= o[:, 4]))
              and np.all((o[:, 20] >= 0.) & (o[:, 20] <= 1.)), "requests or correction")
        if main:
            check(np.all(o[:, 7] == o[:, 19]*int(main["guard"])), "unapplied guard")
            keys.update({19: "requests", 20: "max_correction"})
        else:
            keys.update({19: "attempts", 20: "largest_excess"})
    if previous is not None:
        check(np.all(o[:, 7] >= previous[:, 7]) and np.all(o[:, 8] <= previous[:, 8]),
              "projection state reset")
        if 19 in keys:
            check(np.all(o[:, 19:21] >= previous[:, 19:21]), "request counter reset")
    return keys


def costs_csv(case, setup, costs):
    fields = ("steps", "setup_s", "wall_s", "device_s", "fft_units", "full_charge",
              "transfer_s", "transfer_device_s", "job_s")
    out = []
    for p in setup:
        tag = p["tag"]
        v = costs[tag]
        out.append(dict(tag=tag, **{k: v[k] for k in fields},
                        initial_buffers_MiB=int(p["buffer_bytes"])/2**20,
                        member_wall_ms_per_time=1000*v["wall_s"]/(case.count*case.horizon*case.interval)))
    return out
