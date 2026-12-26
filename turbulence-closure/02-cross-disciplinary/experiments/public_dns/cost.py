"""Matched timing tables and separate transform-count ceilings."""
import argparse
import json
from pathlib import Path
import math
import numpy as np
from timing import MODES,PADS
from summarize import read,save,col


def transforms(n,mode,name):
    def f(a):
        return a*a*math.log(a*n)/math.log(n)
    if name.startswith("NGM"):
        m=int(name[3:])//2
        num=(m+3)*(m+4)//2-3
        return num if mode=="point" else (num+5)*f(1.5)+5
    if name=="LL":
        return 8*f(1.5)+8 if mode=="point" else 16*f(1.5)+5
    if name=="band":
        # The measured C++ implementation reuses the larger FFT plan for
        # both products in the projected variant. The NumPy spec uses 3N/2.
        return 13*f(25/16)+8 if mode=="point" else 21*f(25/16)+5
    p=PADS[name]
    return (10 if name.startswith("patch") else 8)*f(p)+8


def analyse(src,dest):
    meta=json.loads((src/"setup.json").read_text())
    rng=np.random.default_rng(20261226)
    rows=[]
    for mode,names in MODES.items():
        for n in [128,512]:
            tag=f"{mode}-{n}"
            table=read(src/(tag+".csv"))
            group={name:[r for r in table if r["model"]==name] for name in names}
            rounds=meta["rounds"]
            if len(table)!=len(names)*rounds:
                raise ArithmeticError((tag,len(table)))
            seq=[(r["round"],r["case"],r["index"]) for r in group["NGM6"]]
            for name,sub in group.items():
                if [(r["round"],r["case"],r["index"]) for r in sub]!=seq:
                    raise ValueError("unpaired observations")
                if len(sub)!=rounds or len(set(s[0] for s in seq))!=rounds:
                    raise ValueError("incomplete or repeated rounds")
                info=meta[tag][name]
                work=transforms(n,mode,name)
                rec=dict(mode=mode,n=n,model=name,rounds=rounds,
                         batch=sub[0]['batch'],fft_units=work,**info)
                for key in ["cpu","wall"]:
                    x=col(sub,key+"_ms")
                    y=col(group["NGM6"],key+"_ms")
                    ratio=x/y
                    bs=np.median(rng.choice(ratio,size=(10000,rounds)),axis=1)
                    lo,hi=np.quantile(bs,[.025,.975])
                    rec.update({key+"_ms":np.median(x),key+"_p10":np.quantile(x,.1),
                                key+"_p90":np.quantile(x,.9),key+"_paired_vs6":np.median(ratio),
                                key+"_wins":int(np.sum(ratio<1)),
                                key+"_low":lo,key+"_high":hi})
                rows.append(rec)
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/"cost.csv",rows)
    return rows


def limits(rows,performance):
    scores={(r["mode"],r["model"]):float(r["pt_cc"])
            for r in read(performance) if r["case"]=="macro"}
    # A single method must fit the limit on BOTH grid sizes.
    for mode in MODES:
        for cap in ([18.,21.,43.] if mode=="point" else ["NGM6"]):
            for m in MODES[mode]:
                a=[r for r in rows if r["mode"]==mode and r["model"]==m]
                if len(a)!=2:
                    raise ValueError(m)
                cost=[r["fft_units"] for r in a]
                allowed=([transforms(n,"project","NGM6") for n in [128,512]]
                         if cap=="NGM6" else [cap]*2)
                ratio=[r["cpu_paired_vs6"] for r in a]
                yield dict(mode=mode,limit=cap,model=m,pt_cc=scores[mode,m],
                           fft128=cost[0],fft512=cost[1],
                           fits_fft=all(c<=d for c,d in zip(cost,allowed)),
                           cpu_ratio128=ratio[0],cpu_ratio512=ratio[1],
                           fits_cpu_ngm6=max(ratio)<=1.)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("timings",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--summary",type=Path)
    a=p.parse_args()
    rows=analyse(a.timings,a.dest)
    if a.summary:
        save(a.dest/"limits.csv",limits(rows,a.summary))
