"""Check step graphs on synthetic states and allowed development examples only."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from propagate import Four,cp
from law import Model,METHODS,RINGS,MULTISTEP,grid,HERE
from direct import diagnostic,fixture
from training import samples
from transfer import resize,confirm
from run_kf import save,lowpass
from development import validation


def problems(src,n,k):
    for m in METHODS:
        yield Model(m,k)
        if m=="line":
            for r in (1,4):
                yield Model(m,k,scheme="wide4",angular=True,every=r,folded=True)
        if n==64:
            for s in MULTISTEP:
                yield Model(m,k,scheme=s,guard=False,cap=.12,
                        rate=.75 if m in ("flux","joint","line","ring") else 1.,
                        A=1.35 if m=="jh" else 2.,every=4 if m in RINGS else 1,
                        angular=m in ("joint",*RINGS) and s=="wide4")
            if m not in RINGS:
                yield Model(m,k,scheme="wide4",mapping="symmetric")
            if m in ("joint","jh","ring","line"):
                yield Model(m,k,scheme="rk4")
                yield Model(m,k,scheme="wide4",mapping="advection",every=2 if m in RINGS else 1)
        if n==128 and m in ("joint","jh","line","ngm6","ring"):
            yield Model(m,k,scheme="wide4",every=4 if m in RINGS else 1)


def four_blocks(e,w):
    # Only the first 12 internal steps are read. No change to step, graph or rates.
    out=[]
    with e.stream:
        e.x.set(w)
        e.begin()
        for block in range(3):
            g=e.boot_graph if not block else e.graph
            g.launch(e.stream)
            e.snapshot(0)
            out.append(e.archive[0].get())
        obs=e.obs.get()
    return np.array(out),obs


def isolation():
    p=Model("joint",64,scheme="wide4",cap=.11)
    e=Four("kf",32,p,2)
    x=np.stack([fixture(32,14),fixture(32,9)])
    y,o,_=e.run(x,2)
    a,_,_=e.run(x,1)
    b,u,_=e.run(None,1)
    if (not np.array_equal(y[:2],a) or not np.array_equal(y[1:],b)
         or not np.array_equal(o,u)):
        raise ArithmeticError("continuation changed")
    e.run(x,1)
    with e.stream:
        e.stress[0,1,2,1]=complex(np.nan,np.inf)
    bad,v,_=e.run(None,1)
    if (not np.array_equal(b[:,0],bad[:,0]) or np.any(bad[1,1]) or v[1,5]!=65 or
            not np.array_equal(v[0],o[0]) or not np.isfinite(v[:,:11]).all()):
        raise ArithmeticError("corruption was not isolated")
    e.close()


def check(root,out):
    kf=root/"kf"/"dev-first"
    confirm(kf)
    _,case=next(samples(root/"dns"))
    rows=[]
    isolation()
    for src,n,k in (("kf",32,112),("kf",64,192),("case1",128,104)):
        dev=lowpass(validation(kf,250),n) if src=="kf" else resize(case,n)*grid(n)[-1]
        w=np.stack([fixture(n,8),dev])
        for p in problems(src,n,k):
            gpu=Four(src,n,p,2)
            data,obs=four_blocks(gpu,w)
            repeat,rv=four_blocks(gpu,w)
            gpu.close()
            if (np.any(obs[:,5]) or np.any(obs[:,4]!=12)
                    or not np.array_equal(data,repeat) or not np.array_equal(obs,rv)):
                raise ArithmeticError("graph did not repeat")
            for i,x in enumerate(w):
                ref,count=diagnostic(src,p,x,12)
                rel=np.linalg.norm(ref[4::4]-data[:,i])/np.linalg.norm(ref[4::4])
                peak=np.max(abs(ref[4::4]-data[:,i]))
                if not rel<1.e-10 or obs[i,19]!=count or obs[i,7]!=int(p.guard)*count:
                    raise ArithmeticError((src,n,p,i,rel,peak,obs[i],count))
                rows.append(dict(source=src,n=n,state="dev" if i else "synthetic",
                    **asdict(p),relative=rel,maximum=peak,guards=count))
        print(src,n,len(rows),max(r["relative"] for r in rows),flush=True)
    save(out,rows)
    print("repeated graphs, exact continuations, injected NaN and isolation passed",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    check(**vars(p.parse_args()))
