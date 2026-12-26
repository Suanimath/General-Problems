"""Blinded fifty-member trajectory study. Keep raw archives outside the device job."""
from argparse import ArgumentParser
from pathlib import Path
import sys,json,os
import numpy as np
from config import (HERE,TUNE,FIT,ROOT,TRANSPORT,common,write_j,Cascade,bind,physical,
                    RUN,engines,digest,read)
from roster_tail import LOCK,plan
from select_rates import files
import cohort


def duplicates(current,prior):
    seen={}
    repeated=[]
    for label,records in [*prior,(RUN.name,current)]:
        for r in records:
            i=int(r["trajectory"])
            for k in ("input","raw"):
                prior_key=(k,r[k])
                if label==RUN.name:
                    repeated.extend(dict(trajectory=i,field=k,other=g,index=a)
                                          for g,a in seen.get(prior_key,()))
                seen.setdefault(prior_key,[]).append((label,i))
    return repeated


def prepare(work,spool,folder,reserve):
    import blind
    plan()
    _,earlier,_=cohort.launch_fields(reserve,cohort.C)
    if len(earlier)!=30:
        raise ValueError("missing prior validation inputs")
    prior=cohort.previous(work)+[("reserve",earlier)]
    meta=blind.verified_info(work,spool)
    folder.mkdir(exist_ok=True,parents=True)
    if any(folder.iterdir()):
        raise ValueError("use a new input folder")
    raw=cohort.load_frames(blind.iter_trajectories(work,spool),meta,RUN)
    w,ids=cohort.initial(raw,RUN)
    np.save(folder/"input.npy",w,allow_pickle=False)
    report=dict(source=meta["npy_sha256"],input=common.array_id(w),ids=ids,plan=digest(LOCK),
         groups_compared={s:len(t) for s,t in prior},duplicates=duplicates(ids,prior),
         previous_inputs=digest(reserve/"starts.json"))
    write_j(folder/"starts.json",report)
    launch(folder,RUN)
    print("sealed",len(w),"starts in order, duplicates",len(report["duplicates"]),flush=True)


def launch(folder,c):
    if c!=RUN:
        raise ValueError("wrong split")
    with bind(cohort,C=RUN,LOCK=LOCK):
        return cohort.launch_fields(folder,RUN)


def sources():
    import march
    stamp=march.sources(common.KEYS["whole"])
    code=files()+[LOCK,HERE/"REGISTER.md",HERE/"run_tail.py",HERE/"roster_tail.py",
             ROOT/"halo"/"run_memory.py",ROOT/"kf256"/"data"/"short_tracks.csv",
             ROOT/"sweep"/"results"/"pressure"/"run.json"]
    code.extend(HERE/"blind"/p for p in ("__init__.py","__main__.py","adapter.py","metadata.json"))
    code.extend(TUNE/p for p in ("plan.json","choice.json","batches.csv","selection.csv",
                                 "windows.csv","compile.json"))
    stamp.update({os.path.relpath(p,TRANSPORT):digest(p) for p in code})
    return stamp


def predict(out,cache,folder,resume):
    import march
    jobs,cfg=plan()
    make,compile_plan=engines()
    stamp=sources()
    with physical(),bind(march,launch_fields=launch,participants=lambda c:(jobs,cfg),
          sources=lambda c:stamp,compile_plan=compile_plan,Executor=make):
        march.run(folder,out/RUN.name,cache/RUN.name,RUN,resume)


def archive(work,spool,folder,path,cache,spec,records,times,jobs):
    import blind,reader
    if not (path/"complete.json").is_file():
        raise ValueError("unsealed")
    meta=blind.verified_info(work,spool)
    if (meta["npy_sha256"]!=spec["source"] or
            meta["initial_sha256"]!=[r["raw"] for r in spec["ids"]]):
        raise ValueError("mismatched source")
    series=cohort.OrderedStream(blind.iter_trajectories(work,spool))
    def raw(root,c):
        if c!=RUN:
            raise ValueError("unexpected input")
        return series,meta["npy_sha256"]
    with bind(reader,launch_fields=launch,raw_source=raw):
        reader.pack(folder,RUN,path,cache/RUN.name,spec,records,times,jobs)
        series.finish(RUN)
    refs=read(path/"reference.csv")
    if ([int(r["trajectory"]) for r in refs]!=list(RUN.ids())
         or [r["sha"] for r in refs]!=meta["trajectory_sha256"]):
        raise ValueError("broken references")
    write_j(path/"starts.json",json.loads((folder/"starts.json").read_text()))
    write_j(path/"verified.json",meta)


def calibration(j,src,n):
    if not j.main or j.main.method in ("visible","edge","ngm6","ngm4"):
        return 0.,0.
    path=FIT/"cost.csv" if isinstance(j.main,Cascade) else TRANSPORT/"fit"/"calibration_cost.csv"
    [r]=[v for v in read(path) if v["src"]==src and int(v["n"])==n]
    return float(r["total_s"]),float(r["units"])


def score(**kw):
    import study,tally
    sys.path.insert(0,str(ROOT/"halo"))
    import run_memory
    with bind(study,authorized=plan,archive=archive,C=RUN,LOCK=LOCK),\
            bind(run_memory,calibration=calibration),bind(tally,amortize=run_memory.amortize):
        study.score(**kw)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="mode",required=True)
    for key in ("prepare","predict","score","tables"):
        q=modes.add_parser(key)
        if key!="prepare":
            q.add_argument("--out",type=Path,required=True)
        else:
            q.add_argument("--reserve",type=Path,required=True)
        if key!="tables":
            q.add_argument("--folder",type=Path,required=True)
        if key in ("predict","score"):
            q.add_argument("--cache",type=Path,required=True)
        if key in ("prepare","score"):
            q.add_argument("--work",type=Path,required=True)
            q.add_argument("--spool",type=Path,required=True)
        if key=="predict":
            q.add_argument("--resume",action="store_true")
    args=vars(cli.parse_args())
    dict(prepare=prepare,predict=predict,score=score,tables=score)[args.pop("mode")](**args)
