"""Check mixed-runtime precision, restart, solver parity and block boundaries."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
from paired50 import (MATCH,VERIFY,C,LOCK,engines,physical,common,digest,array_id,
                      required,approved,rules,conditions,TAGS)


def check_spectral(work,jobs):
    from direct import fixture,diagnostic
    from validate_gpu import four_blocks
    from run_kf import Forecast
    values=[]
    x=np.stack([fixture(64,k) for k in (34,811)])
    factory,_=engines()
    with physical():
        for tag in TAGS:
            j=jobs[tag]
            plan=factory(j,64,len(x))
            if j.main:
                for phase,p in enumerate((j.early,j.main)):
                    e=plan.engines[phase]
                    y,v=four_blocks(e,x)
                    other,o=four_blocks(e,x)
                    if (np.any(v[:,5]) or not np.array_equal(y,other)
                         or not np.array_equal(v,o) or not np.all(v[:,4]==12)):
                        raise ArithmeticError("inconsistent GPU restart")
                    for i,w in enumerate(x):
                        ref,hits=diagnostic("kf",p,w,12)
                        rel=np.linalg.norm(y[:,i]-ref[4::4])/np.linalg.norm(ref[4::4])
                        if not (rel<1.e-10 and hits==v[i,19] and v[i,7]==int(p.guard)*hits):
                            raise ArithmeticError((tag,i,p,rel))
                        values.append(dict(tag=tag,solver=p.method,k=p.k,member=i,steps=12,
                                    relative=rel,input=array_id(w)))
                a,_,_=plan.block(x,0,6)
                b,m,_=plan.block(None,6,10)
                if (not np.array_equal(a[-1],b[0]) or not np.all(m[:,4]==j.steps(16))
                        or np.any(m[:,5]) or not np.all(np.isfinite(b))):
                    raise ArithmeticError(("incorrect transition",tag,m[:,5]))
            else:
                if tag!="band":
                    raise ValueError("unexpected old solver")
                y,v,_=plan.block(x,0,1)
                if np.any(v[:,5]):
                    raise ArithmeticError("band failed")
                e=Forecast(work/"flow.so",64,tag)
                for i,w in enumerate(x):
                    if e.call(w,j.k,1,rules.H/j.k):
                        raise ArithmeticError("CPU band failed")
                    rel=np.linalg.norm(y[-1,i]-e.data[1])/np.linalg.norm(e.data[1])
                    if not rel<1.e-10:
                        raise ArithmeticError((tag,i,rel))
                    values.append(dict(tag=tag,solver=tag,k=j.k,member=i,steps=j.k,
                                       relative=rel,input=array_id(w)))
                e.close()
            plan.close()
            print(tag,len(values),max(r["relative"] for r in values),flush=True)
    return values


def main(work):
    sys.path.insert(0,str(MATCH))
    import backend
    sys.path.insert(0,str(MATCH))
    import validate
    from cohort import write_j
    if (backend.propagate.fft_api is not backend.cuda13_fft or
              Path(validate.__file__).resolve()!=MATCH/"validate.py" or validate.precision()!=32):
        raise ValueError("incorrect validation runtime")
    jobs,_=required(C)
    VERIFY.mkdir(exist_ok=True)
    if any(VERIFY.iterdir()):
        raise ValueError("archive any existing record before repeating")
    host=MATCH/"validation"/"cpu32.json"
    q=json.loads(host.read_text())
    ref=np.load(work/"bridge-32.npy",allow_pickle=False)
    x,info=validate.sample(work,False)
    err=np.linalg.norm(x-ref,axis=(1,2))/np.linalg.norm(ref,axis=(1,2))
    if (array_id(ref)!=q["field"] or not err.max()<5.e-5 or any(info[k]!=q[k]
        for k in ("model","bits","conv","fft","ifft","graph_mac","steps"))):
        raise ArithmeticError("invalid LI continuation")
    print("LI",err,flush=True)
    timers=validate.estimate(work,C.count)
    with conditions():
        values=check_spectral(work,jobs)
    common.save(VERIFY/"spectral.csv",values)
    write_j(VERIFY/"checks.json",dict(**info,relative=err.tolist(),input=digest(host),
             solver=digest(VERIFY/"spectral.csv"),parent=digest(LOCK),batch=C.count,
             cases=len(values),probe=timers,device_info=backend.device_info(),
             baseline_binary=digest(work/"flow.so")))
    approved()


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    main(**vars(cli.parse_args()))
