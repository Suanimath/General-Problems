"""Development-only four-interval timing. No target or validation member beyond zero."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from contract import Entrant,Model,Trial,save,read,array_id
from executor import Executor,compile_plan,cp
from sweep_dev import series


def plans():
    a=[Entrant("jh","kf",baseline=Trial("jh","jh",48,"cn"))]
    for tag,m,ks in (("strip","line",(112,128,144,160)),
                     ("drift","joint",(144,160,176))):
        for k in ks:
            p=Model(m,k,cap=.145,scheme="wide4",folded=m=="line",every=4 if m=="line" else 1)
            a.append(Entrant(tag+str(k),"kf",p))
    return a


def timing(root,path):
    trials=plans()
    compile_plan(trials)
    v=series(root,64,range(100,490,10),0)[0]
    rows=[]
    for b in (39,30):
        w=np.ascontiguousarray(v[:b])
        rng=np.random.default_rng(2026122615+b)
        ready=[Executor(j,64,b) for j in trials]
        for i in range(5):
            for slot,id in enumerate(rng.permutation(len(ready))):
                e=ready[id]
                u,r,t=e.block(w,0,4)
                if np.any(r[:,5]) or np.any(r[:,4]!=4*e.j.k):
                    raise ValueError("invalid time grid")
                rows.append(dict(tag=e.j.tag,batch=b,k=e.j.k,repeat=i,slot=slot,
                      wall=t["wall_s"],device=t["device_s"],work=b*e.j.work(64,4),
                      input=array_id(w),output=array_id(u)))
            print(b,i,flush=True)
        for e in ready:
            e.close()
        cp.get_default_memory_pool().free_all_blocks()
    save(path,rows)
    return rows


def table(rows):
    for b in (39,30):
        def agg(m):
            v=sorted([r for r in rows if int(r["batch"])==b and r["tag"]==m],key=lambda x:int(x["repeat"]))
            if len(v)!=5 or len({(r["input"],r["output"]) for r in v})!=1:
                raise ValueError("inconsistent runs")
            return np.array([[float(r[k]) for k in ("wall","device","work")] for r in v])
        base=agg("jh")
        for j in plans():
            t=agg(j.tag)
            print(b,j.tag,*np.round(t.sum(axis=0)/base.sum(axis=0),4),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--root",type=Path)
    args=p.parse_args()
    table(timing(args.root,args.output) if args.root else read(args.output))
