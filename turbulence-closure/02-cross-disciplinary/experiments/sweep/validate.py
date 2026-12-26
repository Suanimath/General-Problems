"""Screened two-level steps compared to direct Cartesian derivatives and bigger grids."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from step import Sweep,H
from reference import predict,Grid
from leap import Wave
from run_kf import save,lowpass
from development import validation


def rel(a,b):
    return np.linalg.norm(a-b)/np.linalg.norm(b) if b.any() else np.linalg.norm(a)


def check(root,out):
    rows=[]
    trials=((64,96,.001,1),(64,128,.001,1),(32,64,.001,1),(128,320,.00005,0))
    for n,k,nu,axis in trials:
        dt=H/k if axis else .25/k
        base=dict(n=n,batch=2,k=4,interval=4*dt,nu=nu,axis=axis)
        w=np.stack([lowpass(validation(root,t),n) for t in (0,250)])
        if axis==0:
            w=np.stack([Grid(n).project(np.fft.rfft2(
                np.fft.irfft2(x,norm="forward").T,norm="forward")) for x in w])
            w[:,0,0]=0.
        for model in ("fast","line","balance","visible","jh","ngm4","ngm6","leith"):
            options=[dict(law="gaussian",reach=3.5,damp=.025,semi=True,protect=True)]
            if n==64 and k==96:
                options+=[dict(law="none",reach=3.,damp=.05,semi=False,protect=True),
                          dict(law="cap",reach=4.,damp=.01,semi=True,protect=False)]
            for extra in options:
                x=Sweep(model=model,**base,**extra)
                rhs=x.rhs(w)
                a,_,_=x.run(w,1)
                y,m,_=x.run(None,1)
                h,r,_=x.run(w,2)
                x.close()
                if (not np.array_equal(m,r) or not np.array_equal(h[1:],y)
                        or not np.array_equal(h[:2],a) or np.any(m[:,5])
                        or np.any(m[:,4]!=8) or not np.isfinite(m).all()):
                    raise ArithmeticError((n,k,model,"graph/repeated-step error"))
                old=None
                if extra["law"]=="none":
                    p=Wave(model=model,**base)
                    u,_,_=p.run(w,2)
                    p.close()
                    old=rel(h,u)
                    if old>=1.e-12:
                        raise ArithmeticError((model,"wave control",old))
                for i,z in enumerate(w):
                    q,u,f=predict(z,8,dt,model,nu,axis,**extra)
                    e=rel(rhs[i],q)
                    g=rel(h[:,i],u[::4])
                    gain=f.min() if extra["protect"] else 1.
                    if (max(e,g)>2.e-10 or abs(gain-r[i,8])>1.e-10 or
                            (extra["protect"] and int((f<1.).sum())!=int(r[i,7]))):
                        raise ArithmeticError((n,k,i,model,extra,e,g,gain,r[i]))
                    rows.append(dict(n=n,k=k,nu=nu,axis=axis,model=model,
                                     t=(0,250)[i],**extra,rhs=e,field=g,min_gain=gain,
                                     restores=True,original=old))
        print(n,k,"done",len(rows),flush=True)
    save(out,rows)
    print("worst",max(v["rhs"] for v in rows),max(v["field"] for v in rows))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    check(**vars(p.parse_args()))
