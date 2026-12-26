"""Three subspaces on the same training fields. No production archive or future states."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from lattice import mask,pack,grid,HERE,TRANSPORT,SUBSETS
from profile_fit import coefficients
from angular import fit,evaluate,radial
from transfer import jacobian,resize,ft,save
from run_kf import digest,array_id


def grouped(n,key,moments,den):
    """Retain the true (K,t) labels of the independent outer rows."""
    k=n//2+1
    x,y=np.broadcast_arrays(*grid(n+2)[:2])
    x,y=np.rint(x).astype(int),abs(np.rint(y).astype(int))
    keep=mask(n,key,n+2)
    where=(k*np.maximum(x,y)+np.minimum(x,y))[keep]
    mult=1.+(x>0)
    out=np.zeros((9,k,k))
    for i,z in zip((0,2,4,5,6,7),moments,strict=True):
        out[i]=np.bincount(where,weights=(z*mult)[keep]/den,minlength=k*k).reshape(k,k)
    out[3]=out[2]*radial(k)[0]
    if abs(out[7].sum())>1.e-10 or abs((out[7]*radial(k)[0]).sum())>1.e-10:
        raise ArithmeticError("unbalanced spectral transfer")
    return out


def flux_only(data):
    a,b=coefficients(data.sum(axis=-1),"flux")
    return a,b,np.zeros_like(a),np.zeros_like(a),np.ones_like(a)


def collect(src,n,halves):
    rows=[];checks=[]
    for key in SUBSETS:
        left,right=halves[key]
        all_=(left+right)*.5
        for method,rule in (("joint",fit),("flux",flux_only)):
            for sample,data,target in (("early",left,right),("late",right,left),("all",all_,all_)):
                params=rule(data)
                spec=dict(source=src,n=n,subset=key,method=method)
                for angular in ((False,True) if method=="joint" else (False,)):
                    r=evaluate(target,params,angular)
                    if not all(np.isfinite(v) for v in r.values()):
                        raise ValueError("nonfinite calibration")
                    checks.append(dict(**spec,fit=sample,angular=angular,**r))
                if sample=="all":
                    for j,(g,a,u,b,scale) in enumerate(zip(*params,strict=True)):
                        rows.append(dict(**spec,normal=j,gain=g,extra=a,center=u,
                                        slope=b,limited=bool(scale<1.)))
    return rows,checks


def symbol(w,n,leaf,xp=np):
    """Exact projection of a pair of velocity moments on the original 3K grid."""
    m=3*n//2
    x,y,_,iq=grid(m)[:4]
    y=np.rint(y)
    x,y,iq=(xp.asarray(a) for a in (x,y,iq))
    half=xp.zeros((*w.shape[:-2],m,m//2+1),dtype=w.dtype)
    k=n//2
    half[...,:k+1,:k+1]=w[...,:k+1,:k+1]
    half[...,-k:,:k+1]=w[...,-k:,:k+1]
    a,b=xp.fft.irfft2(xp.stack([1j*x*iq*half,1j*y*iq*half]),norm="forward")
    u,v=xp.fft.rfft2(xp.stack([a*a-b*b,a*b]),norm="forward")
    y=x*y*u+(y*y-x*x)*v
    result=xp.zeros_like(w)
    result[...,:k+1,:k+1]=y[...,:k+1,:k+1]
    result[...,-k:,:k+1]=y[...,-k:,:k+1]
    return result*leaf


def oracle(raw,n):
    """An ordinary four-derivative Jacobian with a larger pad, no CUDA."""
    f=resize(ft(raw),len(raw))
    f[0,0]=0.
    w0=resize(f,n+2)
    t=jacobian(f,n+2)
    values={}
    for key in SUBSETS:
        leaf=mask(n,key,n+2)
        w=w0*leaf
        j=resize(jacobian(resize(w,2*n),n+2),n+2)*leaf
        z=t*leaf-j
        inner=lambda a,b:(a.conj()*b).real
        moments=np.stack([inner(w,w),-inner(w,z),inner(z,z),inner(j,j),inner(z,j),inner(w,j)])
        values[key]=(j,grouped(n,key,moments,1))
    return values


def calibrate(src,n,work,b):
    from device_fit import read_only,cp,triple,contraction
    start=perf_counter()
    data=read_only(work,src)
    loaded=perf_counter()-start
    length=len(data)
    half=length//2
    if length%2 or half%b or data.dtype!=np.float64:
        raise ValueError("bad training batch")
    init=perf_counter()
    leaves={s:cp.asarray(mask(n,s,n+2)) for s in SUBSETS}
    acc={s:cp.zeros((2,6,n+2,n//2+2),dtype=float) for s in SUBSETS}
    event1,event2=cp.cuda.Event(),cp.cuda.Event()
    cp.cuda.runtime.deviceSynchronize()
    setup=perf_counter()-init
    start=perf_counter()
    event1.record()
    examples=[]
    for first in range(0,length,b):
        w,target=triple(cp.asarray(data[first:first+b]),n+2)
        for s,leaf in leaves.items():
            v=w*leaf
            j=symbol(v,n,leaf,cp)
            a=contraction(v,target*leaf,j)
            acc[s][int(first>=half)]+=a
            if first in (0,half,length-b):
                examples.append((first,s,j[0].get(),contraction(v[:1],target[:1]*leaf,j[:1]).get()))
    event2.record()
    event2.synchronize()
    device=cp.cuda.get_elapsed_time(event1,event2)*.001
    pairs={s:np.stack([grouped(n,s,d,half) for d in a.get()]) for s,a in acc.items()}
    layers,checks=collect(src,n,pairs)
    elapsed=perf_counter()-start
    fine=len(data[0])
    relative=lambda v:(v/(1.5*n))**2*np.log(v)/np.log(1.5*n)
    # Raw forward, 4 inverse derivatives + 1 Jacobian, and 3 coarse stress evaluations.
    units=length*(relative(fine)+5*relative(1.5*fine)+len(SUBSETS)*4)
    cost=dict(src=src,n=n,batch=b,states=length,source=array_id(data),
        read_s=loaded,setup_s=setup,fit_s=elapsed,device_s=device,
        total_s=loaded+setup+elapsed,units=units)
    exams=[]
    for i in (0,half,length-b):
        ref=oracle(data[i],n)
        for t,s,y,m in examples:
            if t!=i:
                continue
            z,h=ref[s]
            r=np.linalg.norm(y-z)/np.linalg.norm(z)
            err=np.max(abs(grouped(n,s,m,1)-h))/np.max(abs(h))
            if max(r,err)>1.e-11 or not np.isfinite(r+err):
                raise ArithmeticError((src,t,s,r,err))
            exams.append(dict(src=src,n=n,index=i,subset=s,field=r,moments=err))
    return layers,checks,cost,exams,pairs


def run(work,out,b):
    from device_fit import cp,device_info,publish
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise ValueError("use fresh output")
    hardware=device_info()
    rows=[];checks=[];cost=[];exam=[];tables={}
    for src,n in (("kf",64),("case1",128)):
        a,v,c,e,f=calibrate(src,n,work,b)
        print(c,flush=True)
        rows.extend(a);checks.extend(v);cost.append(c);exam.extend(e)
        tables.update({src+"_"+key:value for key,value in f.items()})
        cp.get_default_memory_pool().free_all_blocks()
    for name,data in (("layers",rows),("check",checks),("calibration",cost),("validation",exam)):
        save(out/(name+".csv"),data)
    np.savez_compressed(out/"moments.npz",**tables)
    publish(out/"provenance.json",dict(hardware=hardware,
        code={x:digest(HERE/x) for x in ("identify.py","lattice.py")},
        shared={x:digest(TRANSPORT/x) for x in ("angular.py","device_fit.py","profile_fit.py")},
        files={p.name:digest(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--batch",type=int,default=5)
    a=parser.parse_args()
    run(a.work,a.out,a.batch)
