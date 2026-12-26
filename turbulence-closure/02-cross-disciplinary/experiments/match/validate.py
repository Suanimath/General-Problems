"""Entirely synthetic backend and restart checks before any production data."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from rules import HERE,cheap,common,weights,array_id,step_count,STABLE,FULL
from bridge import Inference,precision,dry_coefficients
from cohort import write_j


def bands():
    from backend import propagate,cp,Executor
    from validate_gpu import four_blocks,isolation
    from direct import diagnostic,fixture
    isolation()
    values=[]
    for k in (56,60,112,128,144,160):
        for s in (1.,1.5):
            j=cheap("probe",k,.165,s)
            for p in (j.early,j.main):
                x=np.stack([fixture(64,436),fixture(64,911)])
                e=propagate.Four("kf",64,p,2)
                y,obs=four_blocks(e,x)
                a,w=four_blocks(e,x)
                e.close()
                if not np.array_equal(y,a) or not np.array_equal(obs,w) or np.any(w[:,5]):
                    raise ArithmeticError("inconsistent graph execution")
                for l,start in enumerate(x):
                    ref,count=diagnostic("kf",p,start,12)
                    rel=np.linalg.norm(ref[4::4]-y[:,l])/np.linalg.norm(ref[4::4])
                    if not rel<1.e-10 or w[l,19]!=count or w[l,7]!=count:
                        raise ArithmeticError((p,l,rel))
                    values.append(dict(**asdict(p),replica=l,relative=rel,corrections=count))
    j=cheap("clock",56,.165,1.)
    p=Executor(j,64,2)
    start=dry_coefficients(2)
    a,_,_=p.block(start,0,6)
    b,m,_=p.block(None,6,10)
    if not np.array_equal(a[-1],b[0]) or not np.all(m[:,4]==j.steps(16)):
        raise ArithmeticError("history switch")
    p.close()
    cp.get_default_memory_pool().free_all_blocks()
    return values


def sample(work,cpu):
    """143+142 steps. A checkpoint on the odd sample stores the upper bracket."""
    e=Inference(work,1,[1],cpu=cpu)
    x=dry_coefficients(1)
    a,u,t0=e.block(x,0,1)
    with TemporaryDirectory(dir=work) as folder:
        path=Path(folder)/"restore.npz"
        pin=e.dump(path)
        b,v,t1=e.block(None,1,1)
        e.restore(path,pin,1)
        d,w,t2=e.block(None,1,1)
    if (not np.array_equal(b,d) or not np.array_equal(a[-1],b[0])
             or not np.array_equal(w["speed"],v["speed"]) or u["bad"].any()
             or v["bad"].any() or float(v["bound"].max())>=1.e4):
        raise ValueError("resume failed")
    x=np.stack((a[1,0],b[1,0]))
    info=dict(**e.info,model=weights.SHA,field=array_id(x),steps=step_count(2),
              peak=float(v["speed"][0]),bound=float(v["bound"][0]),restart=True)
    e.close()
    return x,info


def estimate(work,b=30):
    import cupy as cp
    e=Inference(work,b,[1],cpu=False)
    x=dry_coefficients(b)
    rows=[]
    for i in range(3):
        z,m,t=e.block(x if not i else None,i,1)
        rows.append(dict(t=i+1,steps=step_count(i+1),field=array_id(z),
                         max_roundoff=m["max_roundoff"],**t))
        if m["bad"].any():
            raise ArithmeticError("failed LI throughput pilot")
    rate=sum(r["wall_s"] for r in rows)/step_count(3)
    costs={c.name:rate*step_count(c.horizon) for c in (STABLE,FULL)}
    value=dict(setup=e.setup,info=e.info,batch=b,probes=rows,linear_projection_s=costs)
    e.close()
    cp.get_default_memory_pool().free_all_blocks()
    return value


def run(work,host,folder):
    bits=precision()
    folder.mkdir(exist_ok=True,parents=True)
    boundary=work/f"bridge-{bits}.npy"
    record=folder/f"cpu{bits}.json"
    if host:
        x,info=sample(work,True)
        np.save(boundary,x)
        write_j(record,info)
        print("host",bits,info["field"],info["peak"],flush=True)
    else:
        import backend
        x,info=sample(work,False)
        old=json.loads(record.read_text())
        ref=np.load(boundary,allow_pickle=False)
        if (old["field"]!=array_id(ref) or any(info[n]!=old[n] for n in
                ("bits","graph_mac","model","conv","fft","ifft","steps"))):
            raise ValueError("unexpected comparison input")
        errors=np.linalg.norm(ref-x,axis=(1,2))/np.linalg.norm(ref,axis=(1,2))
        if not errors.max()<(5.e-5 if bits==32 else 1.e-11):
            raise ArithmeticError(errors)
        print("LI consistency",bits,errors,flush=True)
        if bits==32:
            v=bands()
            common.save(folder/"spectral.csv",v)
            print("bands",len(v),max(r["relative"] for r in v),flush=True)
        timers=estimate(work)
        info.update(throughput=timers,relative=list(map(float,errors)),
                    device_info=backend.device_info())
        write_j(folder/f"gpu{bits}.json",info)
        print("estimated seconds",bits,timers["linear_projection_s"],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--host",action="store_true")
    p.add_argument("--folder",type=Path,default=HERE/"validation")
    run(**vars(p.parse_args()))
