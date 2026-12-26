"""Human-readable generator for the second, pre-outcome KF256 specifications."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
import json
import sys
from competition import SEED,window,trials,lock
from schedule import Trial

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"edge"))
from contour import gain


def registry(key):
    c=window(key)
    short=key=="pressure"
    if key not in ("pressure","late"):
        raise ValueError(key)
    standard=48 if short else 128
    pulse=6 if short else 0
    jobs=[]

    def add(tag,model=None,k=standard,family="cn",**kw):
        jobs.append(Trial(tag,model or tag,k,family,**kw))

    def jh(tag,k,a=2.,family="cn",**kw):
        add(tag,"jh",k,family,jh_gain=gain(a),**kw)

    def edge(tag,k,family="cn",tail=1.,**kw):
        add(tag,"balance",k,family,edge=True,tail=tail,**kw)

    for tag in ("ngm6","ngm4","visible","band","jh","leith","smag","dynamic","sdmm2","ngmr",
                "fast","balance"):
        add(tag)
    jh("jh163",standard,1.63)
    jh("jh135",standard,1.35)
    add("strong_tail","fast",tail=.75)
    add("plain","fast",family="plain")
    add("wave","fast",240,"wave")
    for name in ("ngm6","jh"):
        add("wave_"+name,name,240,"wave")

    if short:
        for name in ("ngm6","jh"):
            add(name+"_guard",name,standard,"guard")
            add(name+"_safe",name,64)
            add(name+"_head",name,40,pulse=6)
            add(name+"_twin",name,36,pulse=6)
        jh("jh163_guard",48,1.63,"guard")
        jh("jh163_safe",64,1.63)
        jh("jh163_head",40,1.63,pulse=6)
        jh("jh163_twin",36,1.63,pulse=6)
        jh("jh135_twin",36,1.35,pulse=6)
        add("fast_head","fast",40,pulse=6)
        add("quick","fast",32,pulse=6,tail=.75)
        add("budget","fast",36,pulse=6,tail=.75)
        # Paired controls for the low-cost profile, both with and without safeguards.
        edge("edge",36,pulse=6)
        edge("edge_plain",36,"plain",pulse=6)
        edge("edge_full",standard)
        edge("edge_low",32,pulse=6)
        edge("edge_head",40,pulse=6)
        edge("edge_shape",36,pulse=6,atten=.4)
        edge("shape_head",40,pulse=6,atten=.4)
        add("edge_ring","fast",36,pulse=6,edge=True,tail=1.)
        add("edge_blend","fast",36,pulse=6,edge=True,tail=.5)
        main="wave"
        against=["ngm6","ngm6_guard","wave_ngm6","jh","jh_guard","wave_jh",
                 "jh163_twin","ngm6_head"]
    else:
        for name in ("ngm6","jh","ngmr","sdmm2","smag"):
            add(name+"_64",name,64)
        jh("jh_48",48)
        jh("jh163_64",64,1.63)
        jh("jh163_48",48,1.63)
        jh("jh135_64",64,1.35)
        add("quick","fast",64)
        add("budget","fast",64,tail=.75)
        add("budget_low","fast",40,tail=.75)
        edge("edge",48)
        edge("edge_plain",48,"plain")
        edge("edge_full",standard)
        edge("edge_64",64)
        edge("edge_low",36)
        edge("edge_shape",48,atten=.4)
        edge("shape_64",64,atten=.4)
        add("edge_ring","fast",64,edge=True,tail=1.)
        add("edge_blend","fast",64,edge=True,tail=.5)
        main="budget"
        against=["ngm6","ngm6_64","ngmr","jh","jh163","jh135","jh_64","jh163_64"]
    # The sweep pilots target 160 steps, near two thirds of the 48-step RHS count.
    for model in ("fast","jh","ngm6"):
        add("sweep_"+model,model,160,"sweep")
    jh("sweep_jh163",160,1.63,"sweep")
    edge("two",160,"sweep")
    edge("two_plain",160,"sweep",protect=False)
    edge("two_shape",160,"sweep",atten=.4)
    edge("two_head",144,"sweep",pulse=pulse)
    add("sweep_head","fast",144,"sweep",pulse=pulse)
    jh("two_jh163",144,1.63,"sweep",pulse=pulse)
    details=["fast","wave","quick","budget","band","edge","edge_shape","two","two_shape",
             "edge_ring","edge_blend","two_head"]
    if short:
        details.extend(["edge_low","edge_head"])
    else:
        details.extend(["edge_64","budget_low"])
    ids={j.tag for j in jobs}
    if len(ids)!=len(jobs) or not set(against+details+[main])<=ids:
        raise ValueError("bad model list")
    return dict(window=asdict(c),seed=SEED,jobs=[asdict(j) for j in jobs],
                primary=main,comparators=against,detail=details)


def main(create=False):
    for key in ("pressure","late"):
        cfg=registry(key)
        c=window(key)
        if create:
            path=lock(c)
            path.parent.mkdir(exist_ok=True)
            with path.open("x") as f:
                json.dump(cfg,f,indent=2)
                f.write("\n")
        jobs,record=trials(c)
        if record!=cfg:
            raise ValueError("registry and file differ")
        print(key,len(jobs),cfg["primary"],c.count*len(jobs),"trajectories")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--create",action="store_true")
    main(**vars(p.parse_args()))
