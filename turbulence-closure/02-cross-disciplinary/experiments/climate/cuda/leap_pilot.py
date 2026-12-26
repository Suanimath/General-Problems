"""Validation record 0, including independent time-step checks and controls."""
import argparse
import numpy as np
from pathlib import Path
from leap import Wave,work
from batch import grid,H
from run_kf import lowpass,save
from metrics import dot
from development import validation
from line_reference import ring,balanced
from pilot_gpu import metrics


def reference(w,dt,steps,speed,damp):
    n=len(w)
    q,iq,_,g=grid(n)[2:]
    u=w/g
    f=np.zeros_like(w)
    f[4,0]=f[-4,0]=-2.
    a=np.ones_like(q)*.53 if not speed else 1./(1.+np.sqrt(np.maximum(0.,1.-(dt*speed)**2*q)))
    fade=np.exp(-dt*.101)
    load=(1-fade)*np.sqrt(8.)/.101
    for i in range(steps):
        if i%4==0:
            z=ring(u)
        h=dt if i else .5*dt
        r=h*(.001*q+.1)
        if not i:
            x=u
        y=((1.-r)*x+2*h*(balanced(u,z,.001,.5)+f))/(1.+r)
        d=damp*.5*(x-2*u+y) if i else 0.
        x=u+a*d
        v=y+(a-1)*d
        low=(fade*np.sqrt(dot(u,u*iq))+.25*load)/np.sqrt(dot(v,v*iq))
        allq=(fade*np.sqrt(dot(u,u))+load)/np.sqrt(dot(v,v))
        u=v*min(1.,low,allq)
    return g*u


def verify(root,out):
    rows=[]
    for n in (32,64):
        w=np.stack([lowpass(validation(root,i),n) for i in (0,1,250)])
        for speed in (4.,0.):
            k=8
            dt=H/(n*2)
            pred=[reference(x,dt,k*2,speed,.05) for x in w]
            settings=dict(n=n,model="line",batch=3,k=k,interval=k*dt,speed=speed)
            s=Wave(**settings)
            y,o,_=s.run(w,1)
            y,o,_=s.run(None,1)
            s.close()
            p=Wave(capture=False,**settings)
            u,a,_=p.run(w,2)
            p.close()
            if not np.array_equal(u[-1],y[-1]) or not np.array_equal(o,a):
                raise ValueError("bad continuation or CUDA graph")
            for j,true in enumerate(pred):
                err=np.linalg.norm(u[-1,j]-true)/np.linalg.norm(true)
                if err>=2.e-10:
                    raise ArithmeticError((n,j,speed,err))
                rows.append(dict(n=n,frame=(0,1,250)[j],speed=speed,steps=k*2,field=err,
                                 restarts=True,projects=int(o[j,7])))
    save(out/"leap_validation.csv",rows)
    print("checked",max(r["field"] for r in rows),flush=True)


def study(root,out):
    rows=[]
    n=64
    ids=range(0,480,16)
    ref=np.stack([[lowpass(validation(root,i+h),n) for i in ids] for h in range(11)])
    for k in (160,128,192):
        for m,s,d in (("line",4.,.05),("fast",4.,.05),("balance",4.,.05),
                      ("jh",4.,.05),("line",0.,.05),("line",4.,.2),
                      ("line",4.,.02),("line",3.,.05)):
            g=Wave(n,m,len(ids),k,damp=d,speed=s)
            y,o,t=g.run(ref[0],10)
            g.close()
            f=int(np.sum(o[:,5]>0))
            r=dict(k=k,model=m,speed=s,damp=d,failed=f,fft_units=work(m,n)*k,
                   projections=int(o[:,7].sum()),min_factor=o[:,8].min(),**t)
            if not f:
                r.update(metrics(y,ref))
            print(k,m,s,d,f,r["projections"],*(round(r.get(c,999),5) for c in
                  ("omega","log","pooled_log","E","Z","device_s")),flush=True)
            rows.append(r)
            keys=dict.fromkeys(k for r in rows for k in r)
            save(out/"leap_dev.csv",[{**keys,**r} for r in rows])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for tag in ("root","out"):
        p.add_argument(tag,type=Path)
    opt=p.parse_args()
    verify(**vars(opt))
    study(**vars(opt))
