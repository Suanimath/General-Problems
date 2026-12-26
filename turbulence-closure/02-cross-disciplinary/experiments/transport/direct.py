"""Small CPU check with the full four w and four G histories (no transposed recursion)."""
import sys
import numpy as np
from law import HERE,DT,NU,Model,scalar,grid,RINGS,MULTISTEP
from ring_fit.ring_profile import raw_bracket,canonical,quadratic
from transfer import resize,ft
sys.path.insert(0,str(HERE.parent/"rollout"))
from solver import Products,Grid


def fixture(n,seed,wave=False):
    a=np.random.default_rng(seed).normal(size=(n,n))
    w=resize(ft(a),n)
    x,y,q,_,_,g=grid(n)
    w[0,0]=0.
    if not wave:
        w/=np.sqrt(1.+q/30.)
        w[0,1]+=.35+.2j
    return w*g


def diagnostic(src,p,x,steps):
    n=len(x); k=n//2
    grid_n=Grid(n,nu=NU[src])
    u,v,q,iq,_,g=grid(n)
    h=DT[src]/p.k
    op=scalar(src,n,p)
    filtered=p.method in ("ngm4","ngm6")
    filt=1. if filtered else g
    ext=op.force/op.decay
    mult=1.+(u>0)
    E=np.exp(-op.decay*h)
    r=np.sqrt(E)
    a,b=MULTISTEP["if4" if p.scheme=="rk4" else p.scheme]
    rhs=Products(grid_n,int(p.method[-1])//2 if filtered else 0)
    z=phase=None

    def f(w,update=True):
        nonlocal z,phase
        y=w*op.sigma
        if p.method in RINGS:
            if update:
                _,z,phase=canonical(y,p.method)
            J=quadratic(y*phase.conj(),z,len(z))*phase
        else:
            J,extra=rhs.evaluate(y)
            if extra is not None:
                J+=extra
        R=op.gain*J
        if p.method=="jh":
            power=abs(w)**2*mult
            m=power.sum()
            mu=.95*(q*power).sum()/m if m else 0.
            lam=(2./p.A)**1.5*np.sqrt((q*q*power).sum())/(k**6*(1.-.95/np.log(k)))
            R+=op.clock*(op.shift+lam*q*(mu-q))*w
        return R

    def norms(w):
        d=abs(w)**2*mult*op.guard
        return np.sqrt(np.array([(d*iq).sum(),d.sum()]))

    def measured(w):
        p=abs(w*filt)**2*mult
        return np.array([(p*iq).sum(),p.sum()])

    w=x/filt
    initial=measured(w)
    old=[]; out=[x.copy()]
    count=0
    for t in range(steps):
        if t<3 or p.scheme=="rk4":
            k1=f(w)
            k2=f(r*(w-ext+.5*h*k1)+ext)
            k3=f(r*(w-ext)+ext+.5*h*k2)
            k4=f(E*(w-ext)+ext+h*r*k3)
            new=ext+E*(w-ext)+h/6.*(E*k1+2.*r*(k2+k3)+k4)
        else:
            k1=f(w,t==3 or t%p.every==0)
            hist=[(w,k1),*old]
            new=ext+sum(E**(j+1)*(a[j]*(y-ext)+h*b[j]*R)
                        for j,(y,R) in enumerate(hist))
        old=[(w,k1),*old[:2]]
        if not np.isfinite(new).all() or np.max(abs(new*filt))>1.e4:
            raise ArithmeticError("candidate exceeded peak before projection")
        bound=op.fade*norms(w)+np.array([.25,1.])*op.load
        z_n=norms(new)
        factor=min(1.,*np.divide(bound,z_n,out=np.ones_like(bound),where=z_n>0.))
        count+=int(factor<1.)
        w=new*factor if p.guard else new
        if (t+1)%p.k==0 and np.any(measured(w)>100.*initial):
            raise ArithmeticError("output passed 100 times initial energy or enstrophy")
        out.append(w*filt)
    return np.array(out),count
