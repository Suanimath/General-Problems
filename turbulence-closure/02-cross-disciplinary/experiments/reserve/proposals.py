"""Generate the reserve registry from four predeclared winners and fixed controls."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
import json
from cohort import ROOT,C,LOCK,common,digest,authorized
from contract import Entrant,Trial,SEED
from kf_proposals import roster
import panel


def chosen(folder=ROOT/"tuning"):
    record=json.loads((folder/"choice.json").read_text())
    for key in ("batches.csv","selection.csv","windows.csv"):
        if record["inputs"][key]!=digest(folder/key):
            raise ValueError("modified screening record")
    picks=panel.choose(panel.rank(folder))
    if record["winners"]!=picks:
        raise ArithmeticError("incompatible panel selection")
    return picks


def alias(j,name):
    old=replace(j.baseline,tag=name) if j.baseline else None
    return replace(j,tag=name,baseline=old)


def proposed(picks):
    dev=panel.options()
    original=roster(common.KEYS["whole"])
    established={x["tag"]:common.restore_spec(x) for x in original["jobs"]}
    controls=("ngm6","jh","band","fast","ngm4","visible","ngmr","leith","sdmm2","dynamic",
             "smag","ngm6_guard","ngm6_head","ngm6_safe","jh_guard","jh_head","jh_safe",
             "jh135_head","jh163_head","jh_twin","jh135_twin","budget","strong_tail","edge",
             "two","wave","wave_jh","wave_ngm6","strip","strip_free","outer","outer_free",
             "drift","drift_free","flux","clock_ngm6","clock_jh","clock_jh135","clock_jh163")
    jobs={tag:established[tag] for tag in controls}
    jobs["two_head"]=dev["two_head"]
    for m in ("band","ngmr","fast"):
        tag=m+"_safe"
        jobs[tag]=Entrant(tag,"kf",baseline=Trial(tag,m,64,"cn"))
    for group,tag,fallback in (("layer","lean","strip"),("ijh","tuned_clock_jh","ijh160_200"),
                               ("safe","tuned_guard_jh","safe200"),
                               ("rapid","tuned_two_jh","rapid200")):
        key=picks[group]
        if key is not None and panel.family(key)!=group:
            raise ValueError("wrong panel family")
        jobs[tag]=alias(dev[key or fallback],tag)
    lean=jobs["lean"]
    jobs["lean_free"]=replace(lean,tag="lean_free",main=replace(lean.main,guard=False),
                                              early=replace(lean.early,guard=False))
    jobs["lean_every"]=replace(lean,tag="lean_every",main=replace(lean.main,every=1),
                                              early=replace(lean.early,every=1))
    base=jobs["tuned_clock_jh"].main.A
    for method,A in (("jh_twin_clock",2.),("jh_tuned_twin_clock",base)):
        opt=common.Model("jh",lean.k,lean.main.cap,A=A,scheme="wide4")
        jobs[method]=Entrant(method,"kf",opt,replace(opt,k=2*opt.k,cap=lean.early.cap))
    if any(k!=v.tag or (v.baseline and v.baseline.tag!=k) for k,v in jobs.items()):
        raise ArithmeticError("incorrect method order")
    return jobs


def registry():
    jobs=proposed(chosen())
    return dict(group=asdict(C),seed=SEED,jobs=[asdict(v) for v in jobs.values()],
             primary="lean",comparators=[k for k in jobs if k!="lean"],
             detail=["lean","strip","lean_free","two_head","tuned_clock_jh","drift"])


def freeze(write):
    s=json.dumps(registry(),indent=2,allow_nan=False)+"\n"
    if write and not LOCK.exists():
        LOCK.parent.mkdir(exist_ok=True)
        with LOCK.open("x") as f:
            f.write(s)
    if LOCK.read_text()!=s:
        raise ValueError("locked order changed")
    jobs,cfg=authorized()
    m=jobs[cfg["primary"]]
    print(C.name,len(jobs),"methods",m,flush=True)
    for ref in ("strip","jh","ngm6"):
        print(ref,m.work(C.n,C.horizon)/jobs[ref].work(C.n,C.horizon))
    print(digest(LOCK))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    freeze(**vars(p.parse_args()))
