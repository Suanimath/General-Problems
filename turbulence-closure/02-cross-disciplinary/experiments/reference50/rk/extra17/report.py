"""Publish a per-start signed audit and regenerate the cumulative list of completed starts."""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path

from audit_extra import DATA, ROOT, ORDER, NAME, digest, read, require, verify


def write(path,payload):
    tmp = path.with_name(path.name+f".{os.getpid()}.tmp")
    tmp.write_text(payload)
    tmp.replace(path)


def encode(value):
    return json.dumps(value,indent=2,allow_nan=False)+"\n"


def audited(frame,work):
    result = verify(frame,work)
    name = NAME(frame)
    seal = DATA/(name+".complete.json")
    paths = [ROOT/"PLAN.md",ROOT/"extend.py",ROOT/"audit_extra.py",ROOT/"report.py",
             ROOT.parent/"inspect_records.py",ROOT.parent/"stability.py"]
    source = {os.path.relpath(p,ROOT):digest(p) for p in paths}
    artifact = DATA/(name+".audit.json")
    report = dict(sources=source,result=result,cache_checked=True,seal=seal.name)
    if artifact.exists():
        require(read(artifact)==report,"recalculated audit differs from archived result")
    else:
        write(artifact,encode(report))
    return result


def consolidate(require_all=False):
    entries = []
    files = {}
    for frame in ORDER:
        name = NAME(frame)
        audit = DATA/(name+".audit.json")
        if not audit.exists():
            continue
        record = read(audit)
        require(record["result"]["frame"]==frame and record["cache_checked"] and
                all(digest(ROOT/k)==s for k,s in record["sources"].items()),"audit sources")
        seal = DATA/record["seal"]
        require(digest(seal)==record["result"]["seal"] and
                all(digest(DATA/k)==s for k,s in read(seal)["files"].items()),"sealed contents")
        for path in (audit,seal,DATA/(name+".npz"),DATA/(name+".json")):
            files[path.name] = digest(path)
        entries.append(record["result"])
    require(len(entries)>0,"no audited trajectories")
    require([r["frame"] for r in entries]==list(ORDER[:len(entries)]),"missing interior start")
    if require_all:
        require(len(entries)==len(ORDER),"not all planned attempts are archived")
    passed = [r["frame"] for r in entries if r["validated"] and r["status"]=="complete"]
    failed = [r["frame"] for r in entries if r["frame"] not in passed]
    summary = dict(order=list(ORDER),audited=len(entries),validated=passed,failed=failed,
                   pending=list(ORDER[len(entries):]),snapshots=sum(r["rows"] for r in entries),
                   rhs=sum(r["rhs"] for r in entries),restarts=sum(r["restarts"] for r in entries),
                   gpu_s=math.fsum(r["gpu_s"] for r in entries),
                   total_wall_s=math.fsum(r["wall_s"] for r in entries))
    for k in ("max_sigma","max_sigma_bound","max_outer","max_defect","max_short_diff",
              "max_reconstructed_spectrum_error"):
        summary[k] = max(r[k] for r in entries)
    summary.update(warnings=sum(r["warnings"] for r in entries),uncovered=sum(r["uncovered"] for r in entries))
    lines = io.StringIO()
    writer = csv.DictWriter(lines,list(entries[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)
    write(DATA/"summary.csv",lines.getvalue())
    write(DATA/"summary.json",encode(summary))
    for p in (DATA/"summary.csv",DATA/"summary.json"):
        files[p.name] = digest(p)
    write(DATA/"checksums.sha256","".join(f"{h}  data/{p}\n" for p,h in sorted(files.items())))
    return summary


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--add",nargs="+",type=int,choices=ORDER)
    parser.add_argument("--require-all",action="store_true")
    opts = parser.parse_args()
    if opts.add and not opts.cache:
        parser.error("adding records requires the cache")
    for j in opts.add or ():
        print(json.dumps(audited(j,opts.cache)),flush=True)
    print(json.dumps(consolidate(opts.require_all)),flush=True)
