"""Check the schedule, all screening specifications and the discrete response on device."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import numpy as np
from config import (HERE,TRANSPORT,FIT,NU,digest,read,save,common,engines,grid,
                    coefficients,options,Cascade,physical,FALLBACK)
from observe import SOURCES
from line_model import build


def approved():
    p=json.loads((FIT/"calibration.json").read_text())
    for base,key in ((HERE,"own"),(TRANSPORT,"kernels"),(FIT,"data")):
        if not p[key] or any(digest(base/name)!=h for name,h in p[key].items()):
            raise ValueError("fit signature mismatch")
    checks=read(FIT/"validation.csv")
    if len(checks)!=22 or any(not 0.<=float(r["relative"])<=1.e-10 for r in checks):
        raise ValueError("fit gate")
    with np.load(FIT/"moments.npz",allow_pickle=False) as z:
        for src,n in SOURCES:
            fit,vals,rec=build(z[src+"_power"],z[src+"_action"],NU[src])
            [cost]=[r for r in read(FIT/"cost.csv") if r["src"]==src and int(r["n"])==n]
            if (int(cost["count"])!={"kf":490,"case1":100}[src] or
                any(not float(cost[k])>0. for k in ("units","device_s","total_s"))):
                raise ArithmeticError("calibration cost")
            for key,val in dict(D=fit.shells.D,c=fit.shells.c,**rec).items():
                if not np.isclose(float(cost[key]),val,rtol=1.e-11,atol=1.e-14):
                    raise ArithmeticError("tail parameters changed")
            for key,v in vals.items():
                if not np.allclose(v,coefficients(src,n,key),rtol=1.e-11,atol=1.e-14):
                    raise ArithmeticError("coarse forcing changed")


def templates():
    jobs=options()
    base=list(dict.fromkeys(p for j in jobs.values() for p in (j.main,j.early)))
    for k,s in ((64,.145),(80,.145),(112,.145),(160,.145),(320,.088)):
        p=Cascade("flux",k,s,scheme="wide4")
        for v in (p,replace(p,profile="outward"),replace(p,guard=False)):
            if v not in base:
                base.append(v)
    return base


def probes(work):
    from direct import fixture
    from training import samples
    from transfer import confirm,resize
    from run_kf import lowpass
    from development import validation
    dev=work/"kf"/"dev-first"
    confirm(dev)
    _,case=next(samples(work/"dns"))
    for src,n in SOURCES:
        q=(lowpass(validation(dev,250),n) if src=="kf" else resize(case,n)*grid(n)[5])
        ops=templates() if src=="kf" else [Cascade("flux",112,.145,scheme="wide4",profile=v)
                                          for v in ("paired","outward")]
        yield src,n,np.stack([fixture(n,8),q]),ops


def restart(x):
    from campaign import save_state,restore
    from executor import after_recovery
    factory,_=engines()
    cases=[]
    for group,key in FALLBACK.items():
        j=options()[key]
        e=factory(j,64,len(x))
        a,v,_=e.block(x,0,6)
        if np.any(v[:,5]) or np.any(v[:,4]!=6*j.early.k):
            raise ArithmeticError("bad prefix")
        records=[]
        with TemporaryDirectory() as target:
            folder=Path(target)
            for start in (6,7):
                sha=save_state(e.current(start),folder,key,start)
                y,o,_=e.block(None,start,1)
                fresh=factory(j,64,len(x))
                restore(fresh.current(start),folder,key,SimpleNamespace(block=1),start,sha)
                fresh.frames=start
                after_recovery(fresh,start)
                b,c,_=fresh.block(None,start,1)
                if (not np.array_equal(y,b) or not np.array_equal(o,c) or np.any(o[:,5]) or
                    not np.array_equal(a[-1],y[0]) or np.any(o[:,4]!=j.steps(start+1))):
                    raise ArithmeticError((key,start,"handoff or restart changed"))
                records.append(dict(start=start,images=common.array_id(y),
                                    monitor=common.array_id(o),steps=j.steps(start+1)))
                a=y
                fresh.close()
        e.close()
        cases.append(dict(group=group,tag=key,restarts=records))
    return cases


def validate(work,out):
    approved()
    from validate_gpu import four_blocks
    from direct import diagnostic
    from engine import Velocity,cp
    from device_io import device_info,publish
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise ValueError("fresh validation directory required")
    tests=[]
    with physical():
        for src,n,x,ops in probes(work):
            for i,p in enumerate(ops):
                e=Velocity(src,n,p,len(x))
                y,v=four_blocks(e,x)
                w,u=four_blocks(e,x)
                if (not np.array_equal(y,w) or not np.array_equal(v,u) or np.any(v[:,5]) or
                    not (v[:,4]==12).all()):
                    raise ArithmeticError("failed or changed graph")
                e.close()
                for a,row in enumerate(x):
                    sol,cnt=diagnostic(src,p,row,12)
                    ref=sol[4::4]
                    error=np.linalg.norm(y[:,a]-ref)/np.linalg.norm(ref)
                    if not (0<=error<1.e-10 and v[a,19]==cnt and v[a,7]==int(p.guard)*cnt):
                        raise ArithmeticError((src,n,p,a,error,cnt,v[a,19]))
                    tests.append(dict(src=src,n=n,model=i,probe=a,method=p.method,k=p.k,
                        input=common.array_id(row),guards=cnt,relative=error))
                if i%20==0:
                    print(src,i,len(ops),max(r["relative"] for r in tests),flush=True)
            if src=="kf":
                records=restart(x)
            cp.get_default_memory_pool().free_all_blocks()
    save(out/"checks.csv",tests)
    tracked=("config.py","validate_tail.py","observe.py","line_model.py","fit/calibration.json",
             "SCREEN.md","DERIVATION.md")
    publish(out/"verified.json",dict(code={k:digest(HERE/k) for k in tracked},
           count=len(tests),notes=records,hardware=device_info(),
           settings=[asdict(p) for p in templates()],checks=digest(out/"checks.csv")))
    print("validated",len(tests),max(r["relative"] for r in tests))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("out",type=Path)
    validate(**vars(cli.parse_args()))
