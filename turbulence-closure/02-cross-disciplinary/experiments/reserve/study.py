"""Independent replication. No solver changes or retiming of prior measurements."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
from cohort import (ROOT, TRANSPORT, LOCK, C, REQUIRED, common, authorized, prepare, write_j,
                    launch_fields, OrderedStream, iter_trajectories, verified_info, digest)


def forecast(folder,out,cache,resume):
    """Bind a new registry and one loader to the original, unchanged march.run."""
    import march
    jobs,cfg=authorized()
    provenance=march.sources(common.KEYS["whole"])
    paths=[ROOT/f for f in ("cohort.py","proposals.py","study.py","SPLIT.md",
             "REGISTER.md","source/cache.py","source/catalog.py","source/stream.py",
             "panel.py","TUNE.md","tuning/plan.json","tuning/choice.json",
             "tuning/batches.csv","tuning/selection.csv","tuning/windows.csv")]
    paths.extend((LOCK,ROOT.parent/"sweep"/"results"/"pressure"/"run.json",
                  ROOT.parent/"kf256"/"data"/"short_tracks.csv"))
    provenance.update({os.path.relpath(p,TRANSPORT):digest(p) for p in paths})
    def list_jobs(c):
        if c!=C:
            raise ValueError("wrong group")
        return jobs,cfg
    # Only this process uses the new registry. Restore all bindings even after an interruption.
    originals = march.launch_fields,march.participants,march.sources
    try:
        march.launch_fields = launch_fields
        march.participants = list_jobs
        march.sources = lambda c: provenance
        march.run(folder,out/C.name,cache/C.name,C,resume)
    finally:
        march.launch_fields,march.participants,march.sources=originals


def archive(work,spool,folder,out,cache,header,records,times,jobs):
    import reader
    if not (out/"complete.json").is_file():
        raise ValueError("finish forecasting first")
    start=json.loads((folder/"starts.json").read_text())
    meta=verified_info(work,spool)
    if (meta["npy_sha256"]!=header["source"] or meta["initial_sha256"]!=
            [r["raw"] for r in header["ids"]]):
        raise ValueError("mismatched raw states")
    stream=OrderedStream(iter_trajectories(work,spool))
    def raw(root,c):
        if c!=C:
            raise ValueError("wrong split")
        return stream,header["source"]
    loader,dataset = reader.launch_fields, reader.raw_source
    try:
        reader.launch_fields,reader.raw_source=launch_fields,raw
        reader.pack(folder,C,out,cache/C.name,header,records,times,jobs)
        stream.finish()
    finally:
        reader.launch_fields,reader.raw_source=loader,dataset
    refs=common.read(out/"reference.csv")
    if (list(C.ids())!=[int(r["trajectory"]) for r in refs] or
            [r["sha"] for r in refs]!=meta["trajectory_sha256"]):
        raise ValueError("reference is not the entire member")
    write_j(out/"verified.json",meta)
    write_j(out/"starts.json",start)


def certify(row):
    """Restore registration flags for both primary contrasts on this new group."""
    ok=row["base"] in REQUIRED
    row["registered"]=ok
    passed=(ok and row["within"] and row["common"]>0 and row["low975"]>0.
            and not row["candidate_failed"] and row["base_failed"]>0
            and row["exact_two_sided"]<.025)
    row["meets_joint"]=bool(passed)
    return row


def score(out,work=None,spool=None,folder=None,cache=None):
    import tally
    jobs,cfg=authorized()
    path=out/C.name
    spec,records,costs,times=tally.verify(path,C,jobs,cfg)
    if work is not None:
        archive(work,spool,folder,path,cache,spec,records,times,jobs)
    report=json.loads((path/"starts.json").read_text())
    if (any(report[key]!=spec[key] for key in ("source","ids","input")) or
            report["plan"]!=digest(LOCK)):
        raise ValueError("starting frame or plan changed")
    scores,fail=tally.summarize(C,path,jobs,records,costs)
    tally.compare_kf(path,C,jobs,cfg,costs,times,scores,fail)
    tag=cfg["primary"]
    decisions=[certify(tally.decision(C,tag,base,costs,scores,fail)) for base in jobs if base!=tag]
    common.save(path/"decision.csv",decisions)
    tally.amortize(C,path,jobs,cfg,costs)
    tally.frontier(C,path,jobs,scores,costs,fail)
    for v in decisions:
        if v["registered"]:
            print("primary",tag,v["base"],v["meets_joint"],v["common"],v["reduction_pct"])
    if report["duplicates"]:
        print("WARNING: repeat detection requires reporting before interpretation.")


def main():
    p=ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="mode",required=True)
    for name in ("prepare","predict","score","tables"):
        q=s.add_parser(name)
        if name in ("prepare","score"):
            q.add_argument("--work",type=Path,required=True)
            q.add_argument("--spool",type=Path,required=True)
        if name!="tables":
            q.add_argument("--folder",type=Path,required=True)
        if name!="prepare":
            q.add_argument("--out",type=Path,required=True)
        if name in ("predict","score"):
            q.add_argument("--cache",type=Path,required=True)
        if name=="predict":
            q.add_argument("--resume",action="store_true")
    args=vars(p.parse_args())
    command=args.pop("mode")
    dict(prepare=prepare,predict=forecast,score=score,tables=score)[command](**args)


if __name__=="__main__":
    main()
