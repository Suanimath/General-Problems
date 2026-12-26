"""GPU against a separate CPU implementation on validation track zero only."""
import argparse
from pathlib import Path
import numpy as np
from batch import Batch,H,grid,METHODS,HERE
from solver_long import Climate
from run_kf import Forecast,MODELS,lowpass,digest,save
from development import validation
from line_reference import predict


def rel(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def check(root,climate,flow,out):
    rows=[]
    for n,cells,nu,axis in ((32,2.,.001,1),(64,2.,.001,1),(64,3.,.001,1),
                            (32,2.,.00005,0)):
        g=grid(n)[-1]
        fac=g**((cells/2)**2-1)
        x=np.array([lowpass(validation(root,t),n)*fac for t in (250,32,0)])
        for m in METHODS:
            steps=8
            dt=H/190
            gpu=Batch(n,m,len(x),4,interval=4*dt,cells=cells,nu=nu,axis=axis)
            r=gpu.rhs(x)
            a,oa,_=gpu.run(x,1)
            b,ob,_=gpu.run(None,1)
            y,o,_=gpu.run(x,2)
            if (np.any(o[:,5]) or np.any(o[:,7]) or not np.all(o[:,4]==steps)
                    or np.any(o[:,10]>1.e-11) or not np.array_equal(a[-1],b[0])
                    or not np.array_equal(b[-1],y[-1]) or not np.array_equal(ob,o)):
                raise ValueError((n,m,"continuation or invariant errors"))
            if m=="line":
                q,z=predict(x[0],steps,dt,cells=cells,nu=nu,axis=axis)
                name="scipy"
            else:
                if m in MODELS and cells==2. and axis==1:
                    engine=Forecast(flow,n,m)
                    name="flow"
                else:
                    engine=Climate(climate,n,m,cells,nu,axis)
                    name="climate"
                q=engine.rhs(x[0])
                if engine.call(x[0],4,2,dt):
                    raise RuntimeError((m,n,"failed reference step"))
                z=engine.data[:3]
                engine.close()
            rhs=rel(r[0],q)
            diff=rel(y[-1,0],z[-1])
            start=rel(y[0],x)
            print(n,cells,nu,m,f"{rhs:.2e} {diff:.2e}",flush=True)
            if not (rhs<2.e-11 and diff<1.e-11 and start<1.e-14):
                raise ArithmeticError((n,m,rhs,diff,start))
            rows.append(dict(n=n,cells=cells,nu=nu,axis=axis,method=m,ref=name,
                             rhs=rhs,field=diff,initial=start,steps=steps,
                             repeat_exact=True,gap=o[:,10].max()))
            gpu.close()
    save(out,rows)
    print("verified",len(rows),"source hashes",*[digest(HERE/s) for s in
          ("operators.cu","batch.py","validate.py","line_reference.py")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","climate","flow","out"):
        p.add_argument(k,type=Path)
    check(**vars(p.parse_args()))
