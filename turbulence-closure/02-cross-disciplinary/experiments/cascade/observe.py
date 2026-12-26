"""Fit the eliminated tail on projected coarse fields. No fine Jacobian or target."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import numpy as np
from line_model import build
from config import HERE,TRANSPORT,grid,NU,digest,save

SOURCES=(("kf",64),("case1",128))


def evaluate(w,n,xp,crop):
    """Consumes a filtered half spectrum. Use the two-component stress contraction."""
    if w.shape[-2:]!=(n,n//2+1) or w.dtype!=xp.complex128:
        raise ValueError("expected only one coarse grid per input")
    m=3*n//2
    z=w/xp.asarray(grid(n)[5])
    p=crop(z,m,xp)
    x,y,_,iq=grid(m)[:4]
    x,y,iq=(xp.asarray(t) for t in (x,y,iq))
    u,v=xp.fft.irfft2(xp.stack([1j*x*iq*p,1j*y*iq*p]),norm="forward")
    a,b=xp.fft.rfft2(xp.stack([u*u-v*v,u*v]),norm="forward")
    j=crop(x*y*a+(y*y-x*x)*b,n,xp)
    return z,j


def group(n,w,action):
    k=n//2
    x,y=grid(n)[:2]
    x,y=np.rint(x).astype(int),np.rint(abs(y)).astype(int)
    a=np.maximum(x,y);b=np.minimum(x,y)
    active=(a>0)&(a<k)
    weight=1.+(x>0)
    energy=np.bincount((k*a+b)[active],(w*weight)[active],minlength=k*k).reshape(k,k)
    moved=np.bincount(a[active],(action*weight)[active],minlength=k)
    return energy,moved


def learn(work,src,n,batch):
    from device_fit import cp,crop,read_only
    from direct import resize
    from transfer import ft,jacobian
    from run_kf import array_id
    start=perf_counter()
    raw=read_only(work,src)
    read_s=perf_counter()-start
    count=len(raw)
    if count%batch or count!={"kf":490,"case1":100}[src]:
        raise ValueError("incomplete development record")
    start=perf_counter()
    filtered=cp.asarray(grid(n)[5])
    one,two=cp.cuda.Event(),cp.cuda.Event()
    cp.cuda.runtime.deviceSynchronize()
    one.record()
    stats=cp.zeros((2,n,n//2+1),dtype=cp.float64)
    samples=[];hashes=[]
    for i in range(0,count,batch):
        field=crop(cp.fft.rfft2(cp.asarray(raw[i:i+batch]),norm="forward"),n,cp)*filtered
        z,j=evaluate(field,n,cp,crop)
        if i in (0,(count//2//batch)*batch,count-batch):
            samples.append((i,z[0].get(),j[0].get()))
        hashes.append(array_id(field.get()))
        stats[0]+=cp.sum(z.real**2+z.imag**2,axis=0)
        stats[1]+=cp.sum(z.real*j.real+z.imag*j.imag,axis=0)
    two.record()
    two.synchronize()
    device_s=cp.cuda.get_elapsed_time(one,two)/1000.
    power,action=group(n,*((stats/count).get()))
    fit,d,params=build(power,action,NU[src])
    fit_s=perf_counter()-start
    units=count*(4.+(raw.shape[-1]/(1.5*n))**2*np.log(raw.shape[-1])/np.log(1.5*n))
    rec=dict(src=src,n=n,count=count,batch=batch,input=array_id(raw),
             coarse=array_id(np.array(hashes,dtype="S64")),read_s=read_s,fit_s=fit_s,
             total_s=read_s+fit_s,device_s=device_s,units=units,D=fit.shells.D,c=fit.shells.c,
             **params)
    rows=[dict(src=src,n=n,j=j,**{key:x[j] for key,x in d.items()}) for j in range(n//2)]
    # This validation file contains visible moments only.
    with np.load(HERE/"development"/"visible.npz",allow_pickle=False) as archive:
        prev,flux=[archive[f"{src}_{n}_{k}"].mean(axis=0) for k in ("power","action")]
    ref,r,_=build(prev,flux,NU[src])
    comparisons=[("power",power,prev),("resolved_action",action,flux),
                 ("interior_D",fit.shells.D,ref.shells.D),
                 *((k,x,r[k]) for k,x in d.items())]
    for i,z,j in samples:
        prior=resize(ft(raw[i]),n)
        prior[0,0]=0.
        comparisons.extend([(f"visible_{i}",z,prior),(f"stress_{i}",j,jacobian(prior,n))])
    checks=[]
    for key,x,y in comparisons:
        a=float(np.linalg.norm(x-y)/np.linalg.norm(y))
        if not 0.<=a<=1.e-10:
            raise ArithmeticError((src,n,key,a))
        checks.append(dict(src=src,n=n,field=key,relative=a))
    return rec,rows,checks,power,action


def main(work,out,batch):
    from device_fit import cp,device_info,publish
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise ValueError("use separate output")
    stats={};settings=[];costs=[];tests=[]
    hw=device_info()
    for src,n in SOURCES:
        cost,rows,checks,power,action=learn(work,src,n,batch)
        stats[src+"_power"]=power;stats[src+"_action"]=action
        settings.extend(rows);costs.append(cost);tests.extend(checks)
        print(src,n,cost,"max",max(t["relative"] for t in checks),flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    for name,values in (("coarse",settings),("validation",tests),("cost",costs)):
        save(out/(name+".csv"),values)
    np.savez_compressed(out/"moments.npz",**stats)
    publish(out/"calibration.json",dict(hardware=hw,
        own={p:digest(HERE/p) for p in ("config.py","line_model.py","observe.py","development/visible.npz")},
        kernels={p:digest(TRANSPORT/p) for p in ("law.py","device_fit.py")},
        data={p.name:digest(p) for p in sorted(out.iterdir())}))


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("work",type=Path)
    a.add_argument("out",type=Path)
    a.add_argument("--batch",type=int,default=5)
    main(**vars(a.parse_args()))
