"""Standalone, read-only audit of one sealed and scored KF256 second-round window."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from sweep_contract import (DRAWS, HERE, LOCKS, PROJECT, ensure, ledger, registration, rows,
                            seal, sha)
from sweep_fields import Harmonics, members, raw_stats, recover, summarize
from sweep_scores import marginal, pairs

KEYS = dict(scores=("tag","trajectory"), means=("tag",), cost=("tag",),
            pooled=("tag","shell"), bands=("tag","band"),
            survival=("tag","base"), pairs=("tag","base","metric"), reference=("trajectory",))
RTOL, ATOL = 5e-11, 1e-12


class Checks:
    def __init__(self):
        self.stats = defaultdict(lambda: dict(values=0, mismatched=0, max_abs=0., where=""))
        self.examples = []

    def mismatch(self, stage, where, expected, actual, count=1):
        self.stats[stage]["mismatched"] += int(count)
        if len(self.examples) < 20:
            self.examples.append(dict(stage=stage,key=where,independent=str(expected)[:160],
                                      main=str(actual)[:160]))

    def delta(self, stage, where, diff):
        if diff > self.stats[stage]["max_abs"]:
            self.stats[stage].update(max_abs=float(diff),where=where)

    def scalar(self, stage, where, expected, actual):
        self.stats[stage]["values"] += 1
        if isinstance(expected,(float,np.floating)):
            try:
                value = float(actual)
            except (TypeError, ValueError):
                value = math.nan
            self.delta(stage, where, abs(value-expected))
            if math.isfinite(value) and math.isclose(value,expected,rel_tol=RTOL,abs_tol=ATOL):
                return
        elif actual == ("" if expected is None else str(expected)):
            return
        self.mismatch(stage,where,expected,actual)

    def array(self, where, expected, actual):
        stage = "statistics"
        self.stats[stage]["values"] += int(expected.size)
        if actual.shape != expected.shape:
            self.mismatch(stage, where, expected.shape, actual.shape)
            return
        good = np.isclose(expected,actual,rtol=RTOL,atol=ATOL,equal_nan=True)
        numeric = np.isfinite(expected) & np.isfinite(actual)
        if numeric.any():
            self.delta(stage, where, np.max(abs(expected[numeric]-actual[numeric])))
        if not good.all():
            index = tuple(int(i) for i in np.unravel_index(np.argmin(good), good.shape))
            self.mismatch(stage,where+str(index),expected[index],actual[index],np.sum(~good))

    def table(self, name, expected, archive):
        def key(r):
            return tuple(str(r[k]) for k in KEYS[name])
        indexed = {key(r):r for r in archive}
        ensure(len(indexed) == len(archive), "Duplicate table key in "+name)
        for row in expected:
            k = key(row)
            actual = indexed.pop(k,None)
            label = "/".join(k)
            if actual is None:
                self.mismatch(name,label,"row","missing")
                continue
            if name != "reference" and set(row) != set(actual):
                self.mismatch(name,label+"/columns",sorted(row.keys()-actual.keys()),
                              sorted(actual.keys()-row.keys()))
            for field,value in row.items():
                self.scalar(name,label+"/"+field,value,actual.get(field))
        for k in indexed:
            self.mismatch(name,"/".join(k),"no row","extra row")

    def count(self):
        return sum(r["mismatched"] for r in self.stats.values())


def crosscheck(out, data, tables):
    checks = Checks()
    packed = out/"statistics.npz"
    ensure(sha(packed) == (out/"statistics.sha256").read_text().split()[0],
           "Main statistics digest mismatch")
    with np.load(packed,allow_pickle=False) as z:
        fields = {name+"_"+k:a for name,d in data.items() for k,a in d.items()}
        ensure(set(z.files) == set(fields), "Incomplete archive of window means")
        for k,arr in fields.items():
            checks.array(k,arr,z[k])
    for name,expected in tables.items():
        checks.table(name,expected,rows(out/(name+".csv")))
    return checks


def run(key, work, results):
    w, jobs, cfg = registration(key)
    out, cache = results/key, work/"sweep-cache"/key
    header, marker = seal(out, cfg)
    tracks, timings, costs = ledger(w,jobs,header,out,cache)
    print(key, "verified", len(jobs)*len(w.chunks()), "sealed blocks", flush=True)
    grid = Harmonics(w.n,w.cells)
    src = members(work/"kf",w,header["source"])
    s,m,first,fingerprints = raw_stats(w,grid,src,header)
    failures = {"public": np.zeros(w.count,bool)}
    data = {"public": summarize(w,grid,s,m,first,first,failures["public"])}
    s0,m0 = s[0].copy(),m[0].copy()
    del s,m
    max_one = np.zeros(2)
    censored = 0
    for tag,job in jobs.items():
        try:
            a,b,x,failed,diff,n = recover(w,grid,cache,job,tracks[tag],timings[tag],s0,m0)
        except ValueError as exc:
            raise ValueError(f"{key}/{tag}: {exc}") from exc
        data[tag] = summarize(w,grid,a,b,x,first,failed)
        failures[tag] = failed
        max_one = np.maximum(max_one,diff)
        censored += n
    print(key, "independent reductions complete", flush=True)
    losses,tables = marginal(w,data,failures,tracks)
    tables.update(pairs(w,jobs,cfg,losses,failures,costs,timings))
    tables.update(reference=fingerprints,cost=[dict(tag=k,**v) for k,v in costs.items()])
    # The official scoring outputs are opened only after recomputing the quantities above.
    checks = crosscheck(out,data,tables)
    primary = cfg["primary"]
    base = cfg["comparators"][0]
    main = next(r for r in tables["survival"] if r["tag"] == primary and r["base"] == base)
    accuracy = next((r for r in tables["pairs"] if r["tag"] == primary and r["base"] == base
                     and r["metric"] == "log_E"),None)
    code = ("sweep_contract.py","sweep_fields.py","sweep_scores.py","audit_sweep.py","PLAN.md")
    overhead = {}
    for name in marker["data"]:
        if name.startswith("resume-"):
            plans = rows(out/name)
            ensure([p["tag"] for p in plans] == list(jobs), "Incomplete restart setup")
            overhead[name] = math.fsum(float(p["setup_s"]) for p in plans)
    return dict(status="ok" if not checks.count() else "mismatch", group=key,
                tracks=w.count, methods=len(jobs), blocks_per_method=len(w.chunks()),
                observations=[w.origin,w.origin+w.horizon], scored=[w.origin+w.burn,w.origin+w.horizon],
                censored_samples=censored, first_field_max_shell=max_one[0],
                first_field_max_moment=max_one[1], primary_survival=main,
                primary_log_E=accuracy, lock=LOCKS[key], seal=sha(out/"complete.json"),
                source_recorded=header["source"], resumed=marker["resumed"],
                restart_setup_s=overhead, elapsed_s=marker.get("elapsed_s"),
                prepare_s=header.get("prepare_s"), compile_s=header.get("compile_s"),
                exact_start_digests=sum(v[0]["first"] == header["input"] for v in timings.values()),
                score_files={name:sha(out/(name+".csv")) for name in tables},
                code={name:sha(HERE/name) for name in code}, draws=DRAWS,
                absolute_tolerance=ATOL,relative_tolerance=RTOL,sections=dict(checks.stats),
                mismatches=checks.count(),examples=checks.examples,
                compared_rows={name:len(v) for name,v in tables.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--results",type=Path,default=PROJECT/"results")
    p.add_argument("--key",choices=tuple(LOCKS),required=True)
    args = p.parse_args()
    report = run(args.key,args.work,args.results)
    folder = HERE/"reports"
    folder.mkdir(exist_ok=True)
    path = folder/(args.key+".json")
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False,
                               default=lambda x:x.item())+"\n")
    tmp.replace(path)
    print(args.key,report["status"],"mismatches",report["mismatches"],path)
    if report["mismatches"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
