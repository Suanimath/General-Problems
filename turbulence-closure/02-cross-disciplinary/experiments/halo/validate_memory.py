"""Check packed input, latent and observed dynamics and the checkpointed histories."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
from lattice import Memory,pack,grid,SUBSETS,resize,FIT,HERE,mask
from physical import rhs,physical,pack_reference
from direct import fixture
from identify import save,array_id,digest
from transfer import confirm,ft
from training import samples
from development import validation
from run_kf import lowpass


def methods(n):
    p=Memory("joint",144 if n==64 else 112,.145,rate=1.5 if n==64 else 1.)
    for s in SUBSETS:
        for k in ("joint","flux","visible","jh"):
            yield replace(p,method=k,subset=s,rate=1. if k!="joint" else p.rate)
        yield replace(p,subset=s,angular=True)
    yield replace(p,method="visible",rate=1.,cap=0.)
    yield replace(p,method="jh",rate=1.,A=1.63)
    yield replace(p,guard=False)
    if n==64:
        yield replace(p,k=p.k*2,cap=.088)


def verify_inputs(work):
    folder=work/"kf"/"dev-first"
    confirm(folder)
    _,case=next(samples(work/"dns"))
    for src,n,field in (("kf",64,lowpass(validation(folder,250),64)),
                        ("case1",128,resize(case,128)*grid(128)[5])):
        raw=ft(np.random.default_rng(20261226+n).normal(size=(n+2,n+2)))
        yield src,n,np.stack([fixture(n,8,True),fixture(n,11),field]),raw


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def trace(e,x):
    samples=[]
    with e.stream:
        e.x.set(x)
        e.begin()
        for g in (e.boot_graph,e.graph,e.graph):
            g.launch(e.stream)
            e.snapshot(0)
            samples.append((e.w.get(),e.archive[0].get()))
        obs=e.obs.get()
    return np.stack([s[0] for s in samples]),np.stack([s[1] for s in samples]),obs


def stress_test(e,x):
    from campaign import save_state,restore
    from padded import Packed
    y,v,_=e.run(x,2)
    a,_,_=e.run(x,1)
    # The weak broad-band KF input crosses the output guard after two periods.
    # Preserve the failure in the checkpoint and rederive it with the host solver.
    expected=[2*e.k if e.source=="kf" else 0,0,0]
    host=[]
    for field in x:
        try:
            physical(e.source,field,e.preset,2*e.k)
        except ArithmeticError as error:
            if error.args!=(("energy",2*e.k),):
                raise
            host.append(2*e.k)
        else:
            host.append(0)
    if (not np.array_equal(y[:2],a) or not np.array_equal(v[:,5],expected)
            or host!=expected or np.any(y[2,np.array(expected)>0])):
        raise ArithmeticError(("repeat or health",host,expected,v[:,5]))
    with TemporaryDirectory() as folder:
        saved=save_state(e,Path(folder),"trial",4)
        fresh=Packed(e.source,e.n,e.preset,len(x))
        restore(fresh,Path(folder),"trial",SimpleNamespace(block=1),4,saved)
        fresh.frames=1
        fresh.restart=False
        u,o,_=fresh.run(None,1)
        if not np.array_equal(y[1:],u) or not np.array_equal(v,o):
            raise ArithmeticError("post-restart drift")
        fresh.close()
    with e.stream:
        e.stress[0,1,2,-1]=complex(np.inf,np.nan)
    u,o,_=e.run(None,1)
    if (not np.array_equal(u[:,[0,2]],y[1:,[0,2]]) or o[1,5]!=e.k+1 or np.any(u[1,1])
        or not np.array_equal(o[[0,2]],v[[0,2]])):
        raise ArithmeticError("latent corruption leaked")
    return dict(src=e.source,k=e.k,host=host,device=v[:,5].astype(int).tolist(),
                injected=int(o[1,5]))


def inspect(src,n,x,raw,p,e):
    z=pack(n,p.subset)
    w=x/grid(n)[5]
    full=resize(w,n+2)
    side=mask(n,p.subset,n+2)&~mask(n,"bare",n+2)
    full+=raw*side
    custom=pack_reference(full,n,p)
    numerical=e.rhs_packed(x,custom)
    direct=np.stack([pack_reference(rhs(y,n,p),n,p) for y in full])
    state,samples,events=trace(e,x)
    again=trace(e,x)
    if (not all(np.array_equal(u,v) for u,v in zip(again,(state,samples,events)))
          or np.any(samples[:,:,:,-1]) or np.any(samples[:,:,n//2,:])
          or np.any(events[:,5]) or not (events[:,4]==12).all()):
        raise ArithmeticError("lost information at the output boundary")
    for j,start in enumerate(x):
        y,cnt=physical(src,start,p,12)
        d=pack_reference(y[4::4],n,p)
        a=relative(numerical[j],direct[j])
        b=relative(state[:,j],d)
        c=relative(samples[:,j],resize(y[4::4],n)*grid(n)[5])
        ad=relative(numerical[j][z.hidden],direct[j][z.hidden]) if z.hidden.any() else 0.
        bd=relative(state[:,j,z.hidden],d[:,z.hidden]) if z.hidden.any() else 0.
        if (not (a<=5.e-12 and b<=1.e-10 and c<=1.e-10 and ad<=5.e-11 and bd<=5.e-10)
              or events[j,19]!=cnt or events[j,7]!=int(p.guard)*cnt):
            raise ArithmeticError((src,p,j,a,b,c,ad,bd,cnt,events[j,19]))
        yield dict(src=src,n=n,member=j,**asdict(p),input=array_id(start),rhs=a,all_history=b,
                   observed=c,rhs_hidden=ad,history_hidden=bd,requests=cnt)


def main(work,dest):
    from padded import Packed,cp
    from device_io import publish,device_info
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"records.csv").exists():
        raise ValueError("use new folder")
    tests=[]; restarts=[]
    for src,n,x,a in verify_inputs(work):
        for p in methods(n):
            e=Packed(src,n,p,len(x))
            tests.extend(inspect(src,n,x,a,p,e))
            if p.subset=="odd" and p.guard and p.method=="joint" and not p.angular:
                restarts.append(stress_test(e,x))
            e.close()
        cp.get_default_memory_pool().free_all_blocks()
        print(n,len(tests),max(t["history_hidden"] for t in tests),flush=True)
    save(dest/"records.csv",tests)
    publish(dest/"proof.json",dict(code={k:digest(HERE/k) for k in
           ("padded.py","physical.py","lattice.py","identify.py","validate_memory.py")},
           fit=digest(FIT/"provenance.json"),hardware=device_info(),size=len(tests),
           records=digest(dest/"records.csv"),restarts=restarts))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    main(a.work,a.dest)
