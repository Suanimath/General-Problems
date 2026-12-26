"""Gate FP64 two-color kernels against separate full-grid and direct-history oracles."""
from argparse import ArgumentParser
from dataclasses import asdict,replace
from pathlib import Path
import tempfile
import json
import numpy as np
from design import Design,N,G,grid,FORMULAS,HERE
from direct_color import fixture,extension,stress,reference,exact,Failed
from probe import frames
from contract import array_id,digest,save


def methods():
    line=Design("line",144,cap=.145,rate=1.5,folded=True,every=4,formula="second")
    for rule in ("checker","oct72","oct80"):
        p=replace(line,rule=rule)
        for formula in FORMULAS:
            yield replace(p,formula=formula)
        for options in (dict(mode="fixed"),dict(mode="average"),dict(aligned=True),
                        dict(every=1),dict(guard=False),dict(k=288,cap=.088)):
            yield replace(p,**options)
        for method in ("visible","jh","joint"):
            yield Design(method,144,rule=rule,A=1.35 if method=="jh" else 2.,formula="second")
    for rule in ("oct68","oct70"):
        yield replace(line,rule=rule)
    for formula in FORMULAS:
        yield replace(line,formula=formula,rule="full",mode="fixed")


def sample(root):
    x=dict(frames(root/"kf"/"dev-first"))
    return np.stack([fixture(N,3),fixture(N,17,True),x[0],x[140]])


def diff(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def cpu_fields(p,x):
    w=x/grid(N)[5]
    z,f=extension(w,p)
    both=[stress(w,p,c,z,f) for c in (0,1)]
    full=exact(w,p,z,f)
    y,events=reference(p,x,p.start+8)
    return np.stack(both),full,y[p.start::4],events


def kernels_test(e,x):
    out=[]; values=[]
    with e.stream:
        e.x.set(x)
        e.begin()
        if e.ring:
            e.update_layer(e.w)
        for c in (0,1):
            e.evaluate(e.w,c)
            e.store(c)
            out.append(e.partial.get())
        for g in (e.boot_graph,e.graph,e.graph):
            g.launch(e.stream)
            e.snapshot(0)
            values.append(e.archive[0].get())
        obs=e.obs.get()
    return np.stack(out),np.stack(values),obs


def resume_test(e,x,folder):
    from types import SimpleNamespace
    from campaign import save_state,restore
    from two_grid import Interlaced
    y,v,_=e.run(x,2)
    a,_,_=e.run(x,1)
    state=save_state(e,folder,"sample",4)
    b,w,_=e.run(None,1)
    failed=np.zeros(len(x))
    # Include forced growth of weak synthetic data and both unguarded KF
    # transients. Rebuild every expected failure from the CPU trajectory.
    for i in (1,2,3):
        if i!=1 and e.preset.guard:
            continue
        try:
            reference(e.preset,x[i],2*e.k)
        except Failed as failure:
            failed[i]=failure.step
    if (failed[1]!=2*e.k or np.any(y[-1,failed>0])
            or failed[3]!=(38 if not e.preset.guard and e.preset.rule=="checker" else 0)):
        raise ArithmeticError(("output and emergency paths",failed))
    if (not np.array_equal(a,y[:2]) or not np.array_equal(b,y[1:])
            or not np.array_equal(v,w) or not np.array_equal(v[:,5],failed)
            or np.any(v[:,4]!=np.where(failed>0,failed,2*e.k))):
        raise ArithmeticError((e.preset,"non-repeatability, events or phase error",v[:,5]))
    new=Interlaced("kf",N,e.preset,len(x))
    restore(new,folder,"sample",SimpleNamespace(block=1),4,state)
    new.frames=1
    new.restart=False
    z,r,_=new.run(None,1)
    if not np.array_equal(z,b) or not np.array_equal(r,w):
        raise ArithmeticError("recovery changed a field or ledger")
    new.close()
    with e.stream:
        e.stress[0,0,2,3]=complex(np.nan,np.inf)
    t,s,_=e.run(None,1)
    if s[0,5]!=2*e.k+1 or np.any(s[1:,5]!=failed[1:]) or np.any(t[1,0]):
        raise ArithmeticError("first-failure ledger")
    return a[1],failed


def run(root,dest):
    from two_grid import Interlaced,cp
    from device_io import device_info,publish
    dest.mkdir(exist_ok=True,parents=True)
    if (dest/"validation.csv").exists():
        raise FileExistsError(dest)
    x=sample(root)
    configs=list(methods())
    high=grid(N)[2]>=(N/4)**2
    rows=[]
    with tempfile.TemporaryDirectory(dir=root) as path:
        for i,p in enumerate(configs):
            e=Interlaced("kf",N,p,len(x))
            rhs,y,v=kernels_test(e,x)
            a,failed=resume_test(e,x,Path(path))
            for j,z in enumerate(x):
                colors,target,field,events=cpu_fields(p,z)
                d=diff(rhs[:,j],colors)
                u=diff(rhs[:,j,high],colors[:,high])
                q=diff(rhs[:,j].mean(0),target)
                h=diff(y[:,j],field)
                if (not (d<=5.e-12 and u<=5.e-10 and q<=5.e-12 and h<=1.e-10)
                      or events!=v[j,19] or v[j,4]!=p.start+8):
                    raise ArithmeticError((p,j,d,u,q,h,events,v[j,19],v[j,4]))
                rows.append(dict(case=i,member=j,input=array_id(z),colors=d,high=u,pair=q,
                                 trajectory=h,requests=events,frame1=array_id(a[j]),
                                 failed_no_prefix=int(failed[j])))
            if p.rule=="checker" and p.mode=="alternate" and p.every==4 and p.guard:
                if p.formula=="second" and p.k==144 and not p.aligned:
                    w=x.copy()
                    w[1]*=24.
                    _,y1,v1=kernels_test(e,w)
                    _,_,expected,count=cpu_fields(p,w[1])
                    error=diff(y1[:,1],expected)
                    if not error<1.e-10 or v1[1,19]!=count or not count:
                        raise ArithmeticError(("guard",error,count,v1[1,19]))
                    if not np.array_equal(y[:,0],y1[:,0]):
                        raise ArithmeticError("isolation")
                    guard=dict(error=error,count=count)
            e.close()
            print(i+1,len(configs),p.rule,p.formula,"max",max(r["trajectory"] for r in rows),flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    publish(dest/"validation.json",dict(hardware=device_info(),repair=guard,
            methods=[asdict(p) for p in configs],
            code={q:digest(HERE/q) for q in ("two_grid.py","design.py","colors.cu","emit.py",
                                             "direct_color.py","gatecheck.py","probe.py")}))
    save(dest/"validation.csv",rows)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    run(a.work,a.dest)
