"""Freeze the selected development designs without any access to reserve trajectories."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
import json
from design import Design,HERE
from dispatch import C,common,digest,SEED,INPUT_PLAN,previous,alias,make
from screen import options,selected,FALLBACK,RULES

TUNING=HERE/"tuning"
LOCK=HERE/"locked"/"reserve.json"
MAIN="color"
JH="jh_checker_second_128_163"
CONTROLS=("ngm6","jh","ngm4","fast","ngm6_guard","jh_guard","jh135_head",
          "clock_ngm6","tuned_clock_jh","jh_tuned_twin_clock","tuned_guard_jh",
          "drift","strip","vector","vector_free","lean","band")


def settings(options,picks):
    base,_=previous.plan()
    jobs={k:base[k] for k in CONTROLS}
    p=options[picks["line"] or FALLBACK].main
    q=options[picks["jh"] or JH].main
    for tag,model in ((MAIN,p),("color_jh",q)):
        jobs[tag]=make(tag,model)
    for rule in RULES:
        k=picks["line_"+rule] or "line_"+rule+"_second_144_145"
        name="rep_"+rule
        # Always include this label to expose timing repeatability when selected.
        jobs[name]=make(name,options[k].main)
    for key,kw in (("free",dict(guard=False)),("fresh",dict(every=1)),
                   ("both",dict(mode="average")),("fixed",dict(mode="fixed")),
                   ("full",dict(rule="full",mode="fixed")),("aligned",dict(aligned=True)),
                   ("wide",dict(formula="wide")),("cancel",dict(formula="cancel"))):
        tag="color_"+key
        jobs[tag]=make(tag,replace(p,**kw))
    for method,tag,a in (("jh","jh_twin",2.),("jh","jh_tuned_twin",1.63),
                          ("joint","drift_twin",2.),("visible","visible_twin",2.)):
        u=replace(p,method=method,folded=False,every=1,rate=1.,A=a)
        jobs[tag]=make(tag,u)
    if len(jobs)!=34 or list(jobs)[:2]!=["ngm6","jh"] or any(j.tag!=t for t,j in jobs.items()):
        raise ValueError("wrong comparison roster")
    return jobs


def plan(write=False):
    candidates,selection=selected(TUNING)
    jobs=settings(candidates,selection)
    cfg=dict(group=asdict(C),seed=SEED,jobs=[asdict(j) for j in jobs.values()],
             primary=MAIN,comparators=[k for k in jobs if k!=MAIN],
             detail=[MAIN,"vector","lean","band","ngm6","jh","tuned_clock_jh","color_jh"],
             input_plan=digest(INPUT_PLAN),previous_plan=digest(previous.LOCK),
             selection=selection,choice=digest(TUNING/"choice.json"))
    data=json.dumps(cfg,allow_nan=False,indent=2)+"\n"
    if write and not LOCK.exists():
        LOCK.parent.mkdir(exist_ok=True)
        with LOCK.open("x") as fp:
            fp.write(data)
    if LOCK.read_text()!=data:
        raise ValueError("reviewed plan changed")
    return jobs,cfg


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    entries,cfg=plan(parser.parse_args().write)
    print(len(entries),entries[MAIN],digest(LOCK))
