"""Design a two-grid recurrence using only the scalar imaginary test equation."""
from argparse import ArgumentParser
from fractions import Fraction
from math import comb
from pathlib import Path
from scipy.optimize import differential_evolution,minimize
import numpy as np
import json
from screen import parameters


def projection(s,p,w):
    if s<p+w:
        raise ValueError("too few coefficients")
    j=np.arange(s)
    r=[(q+1)*(-j)**q for q in range(p)]+[(-1)**j*(-j)**q for q in range(w)]
    rhs=np.stack([(-j)**q for q in range(1,p+1)],axis=1)
    m=np.array(r,dtype=float)
    # For additional degrees of freedom, use late coefficients as free values.
    f=np.linalg.inv(m[:,:p+w]).T
    def calc(a,extra):
        b=((1.-a@rhs)@f[:p]-extra@(m[:,p+w:].T@f))
        return np.concatenate((b,extra),axis=-1)
    return calc


def eig(a,b,angles):
    # Companion eigenvalues for A+i*x*B at every requested phase.
    batch,n=a.shape
    data=np.zeros((batch,len(angles),n,n),complex)
    data[:,:,0,:]=a[:,None,:]+(1j*angles)[None,:,None]*b[:,None,:]
    data[:,:,1:,:-1]=np.eye(n-1)
    return np.linalg.eigvals(data)


def design(s,p,w,linear,count=120):
    calc=projection(s,p,w)
    def ab(y):
        a=parameters(y[:,:s-1],s,linear)
        b=calc(a,y[:,s-1:])
        return a,b
    # Optimise all roots and the branch nearest to the exact evolution.
    desired=.74
    angles=np.r_[np.array([.12,.2,.28,.36,.44,.5,.56,.6]),np.linspace(.64,desired,5)]
    exact=np.exp(1j*angles)[None,:,None]
    def objective(y):
        y=np.atleast_2d(y.T)
        a,b=ab(y)
        z=eig(a,b,angles)
        absolute=np.abs(z)
        delta=np.abs(z-exact)
        # Keep nonprincipal roots away from the circle in the passband.
        main=np.argmin(delta,axis=2)
        diff=delta.min(axis=2)
        g=np.maximum(absolute.max(axis=2)-1.,0.)
        damp=np.where(main[:,:,None]==np.arange(s),0.,absolute)
        penalty=np.maximum(damp[:,:8].max(axis=(1,2))-.969,0.)
        phase=(diff[:,0:8]/(angles[:8]**3)).mean(axis=1)
        return (phase+5*diff[:,:6].max(axis=1)+100*g.max(axis=1)
                +50*g.mean(axis=1)+.15*penalty+.0003*np.sum(b*b,axis=1))
    bounds=[(-.935,.935)]*linear+[(.01,.935),(-.995,.995)]*((s-1-linear)//2)
    bounds+=[(-1.,1.)]*(s-p-w)
    v=differential_evolution(objective,bounds,updating="deferred",seed=20261226,
            maxiter=count,popsize=8,vectorized=True,polish=False,tol=5.e-5)
    a,b=ab(v.x[None,:])
    z=eig(a,b,np.linspace(0,.92,1841))[0]
    outside=np.where(abs(z).max(axis=1)>1.+1.e-10)[0]
    limit=float(outside[0]/2000.) if len(outside) else .92
    return dict(s=s,p=p,w=w,linear=linear,raw=v.x.tolist(),A=a[0].tolist(),
                B=b[0].tolist(),value=float(v.fun),limit=limit)


def explore(out,count):
    runs=[]
    for s,p,w,lin in ((6,4,2,1),(7,4,2,2),(7,4,3,2),(8,4,3,1),(8,4,4,1),
                      (8,4,2,1),(6,4,1,1),(5,4,1,2),(6,3,2,1),(5,3,2,2),(4,3,1,1)):
        v=design(s,p,w,lin,count)
        runs.append(v)
        print(s,p,w,lin,round(v["value"],6),v["limit"],flush=True)
        out.write_text(json.dumps(runs,indent=2)+"\n")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=90)
    explore(**vars(p.parse_args()))
