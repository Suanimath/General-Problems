"""Rebuild each frozen roster. Overwriting a different contract is forbidden."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
import json
from contract import KEYS,SEED,Model,Trial,Entrant,file,participants


def viscous():
    jobs=[]
    def control(tag,k=64,m=None,**kw):
        t=Trial(tag,m or tag,k,"cn",**kw)
        jobs.append(Entrant(tag,"case1",baseline=t))
    for m in ("ngm6","jh","ngm4","band","fast","visible"):
        control(m)
    control("strong_tail",m="fast",tail=.75)
    for k in (20,24,32):
        for m in ("ngm6","jh"):
            control(m+str(k),k,m)
    control("edge",32,"balance",edge=True,tail=1.)
    control("quick",32,"fast",tail=.75)

    def add(tag,m,k=112,**kw):
        opts=dict(cap=.145,scheme="wide4",angular=m in ("joint","line","ring"),
                  folded=m=="line")
        opts.update(kw)
        jobs.append(Entrant(tag,"case1",Model(m,k,**opts)))
    add("strip","line")
    add("strip_full_fft","line",folded=False)
    add("strip_free","line",guard=False)
    add("strip_flat","line",angular=False)
    add("strip_old","line",scheme="if4")
    add("strip_four","line",88,every=4)
    add("outer","ring")
    add("outer4","ring",88,every=4)
    add("drift","joint")
    add("flux","flux")
    add("drift_flat","joint",angular=False)
    add("drift_low","joint",68)
    add("drift_free","joint",guard=False)
    add("clock_jh","jh")
    add("clock_ngm6","ngm6")
    add("clock_visible","visible")
    return dict(jobs=[asdict(t) for t in jobs],primary="strip",
          comparators=["ngm6","jh","band","fast","jh32","clock_jh","clock_ngm6","drift","outer"],
          detail=["strip","strip_four","drift","drift_low","outer"])


def make(c):
    if c.name=="viscous":
        v=viscous()
    else:
        from kf_proposals import roster
        v=roster(c)
    return dict(group=asdict(c),seed=SEED,**v)


def freeze(c,write):
    p=file(c)
    v=make(c)
    s=json.dumps(v,indent=2,allow_nan=False)+"\n"
    if write and not p.exists():
        p.parent.mkdir(exist_ok=True)
        with p.open("x") as out:
            out.write(s)
    if p.read_text()!=s:
        raise ValueError("roster has changed")
    jobs,cfg=participants(c)
    t=jobs[cfg["primary"]]
    print(c.name,len(jobs),t.tag)
    for m in ("ngm6","jh","band"):
        print(m,"transform ratio",t.work(c.n,c.horizon)/jobs[m].work(c.n,c.horizon))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--keys",nargs="+",choices=KEYS,default=list(KEYS))
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    for key in a.keys:
        freeze(KEYS[key],a.write)
