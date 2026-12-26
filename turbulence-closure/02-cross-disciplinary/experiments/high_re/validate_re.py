"""Check Re=20000 and x forcing against independent CPU stepping. Synthetic inputs."""
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from plan import settings,grid,jobs,project,save,STEP,SIZES
from run_re import engine
from solver_long import Climate
from dynamic.reference import Reference as DynRef
from ngmr.reference import Reference as NgmrRef
from line_reference import predict,align,resize,unit,complete,balanced
from metrics import dot

NU=1./20000


def initial(n):
    rng=np.random.default_rng(n+111)
    w=np.fft.rfft2(rng.normal(size=(2,n,n)),norm="forward")
    w[:,0,0]=0.
    w[:,0,4]+=[.2-.4j,-.6+.1j]
    return project(w,n)


def wave(z,dt,steps):
    n=len(z)
    m=25*n//16
    q,iq=grid(n)[2:4]
    g=np.exp(-(4*np.pi/n)**2*q/24)
    w=z/g
    f=np.zeros_like(z)
    f[0,4]=-2.
    alpha=1./(1.+np.sqrt(np.maximum(1.-16*dt**2*q,0.)))
    fade=np.exp(-dt*(NU+.1))
    load=(1.-fade)*np.sqrt(8.)/(NU+.1)
    for j in range(steps):
        if j%4==0:
            ang,taper=align(w)
            phi=unit(m,ang)
            ring,_=complete(resize(w,m)*phi.conj(),n,17/16,1.5,1/16,1.5*taper)
            ring*=phi
        r=balanced(w,ring,NU,.5)
        if j==0:
            rhs=g*r
            x=w
        h=dt if j else dt/2
        s=h*(NU*q+.1)
        y=((1.-s)*x+2*h*(r+f))/(1.+s)
        d=.025*(x+y-2*w) if j else 0.
        x=w+alpha*d
        v=y+(alpha-1)*d
        gain=[(fade*np.sqrt(dot(w,w*a))+b*load)/np.sqrt(dot(v,v*a))
              for a,b in ((iq,.25),(1.,1.))]
        w=v*min(1.,*gain)
    return rhs,g*w,None,"numpy-wave"


def cpu(lib,w,j):
    n=len(w)
    dt=STEP/j.k
    if j.mode=="wave":
        return wave(w,dt,8)
    if j.model=="line":
        r,out=predict(w,8,dt,nu=NU,axis=0)
        return r,out[-1],None,"scipy"
    if j.model=="ngmr":
        ref=NgmrRef(n,2.,NU,0)
        r=ref.probe(ref.initial(w))[0]
        snapshots,_=ref.predict(w,8,dt)
        z,s=snapshots[-1]
        return r,z,s,"numpy-ngmr"
    if j.model in ("dynamic","sdmm2"):
        ref=DynRef(n,j.model,2.,NU,0,True)
        r,_,z=ref.predict(w,8,dt)
        return r,z,None,"numpy-dynamic"
    sim=Climate(lib,n,j.model,2.,NU,0,j.tail)
    r=sim.rhs(w)
    if sim.call(w,4,2,dt):
        raise ArithmeticError("FFTW check failed")
    sim.close()
    return r,sim.data[-1],None,"fftw"


def rel(y,x):
    return np.linalg.norm(y-x)/np.linalg.norm(x)


def validate(lib,out):
    rows=[]
    for n in SIZES:
        w=initial(n)
        c=settings(n)
        for name,j in jobs(c).items():
            r,z,s,method=cpu(lib,w[0],j)
            ref,_=engine(c,j,len(w),k=4)
            h=ref.rhs(w)
            x,_,_=ref.run(w,1)
            y,a,_=ref.run(None,1)
            mem=rel(ref.memory()[0],s) if s is not None else 0.
            b,o,_=ref.run(w,2)
            if (not np.array_equal(y[0],x[-1]) or not np.array_equal(y[-1],b[-1])
                    or not np.array_equal(a,o) or np.any(o[:,5])):
                raise ArithmeticError((n,name,"restart error"))
            e,d=rel(h[0],r),rel(y[-1,0],z)
            if not max(e,d,mem)<2.e-11:
                raise ArithmeticError((n,name,e,d,mem))
            rows.append(dict(n=n,tag=name,reference=method,dt=STEP/j.k,steps=8,
                             rhs=e,field=d,stress=mem if s is not None else None,exact=True))
            ref.close()
            print(n,name,e,d,flush=True)
    save(out,rows)


if __name__=="__main__":
    p=ArgumentParser()
    for name in ("lib","out"):
        p.add_argument(name,type=Path)
    validate(**vars(p.parse_args()))
