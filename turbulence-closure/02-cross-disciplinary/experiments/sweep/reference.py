"""Unfused, real derivative and 2N quadrature reference for eight-step checks."""
from pathlib import Path
import sys
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path[:0]=[str(BASE.parent/"climate/cuda"),str(BASE.parent/"symmetry")]
from line_reference import quadratic,ring
from phase_grid import align,unit,resize,complete
from solver import Grid,Products


def weights(q,twice_energy,dt,reach,law):
    if law=="none":
        return np.ones_like(q),1./(1.+np.sqrt(np.maximum(0.,1.-16*dt**2*q)))
    s=dt*np.sqrt(q*twice_energy/2)
    v=np.exp(-s*s/2) if law=="gaussian" else np.ones_like(s)
    v/=np.maximum(1.,v*s*reach/np.sqrt(.85))
    r=np.clip(s*reach*v/np.sqrt(.85),0.,1.)
    return np.sqrt(v),1./(1.+np.sqrt(1.-r**2))


def extend(w):
    n=len(w)
    m=n*25//16
    a,t=align(w)
    d=unit(m,a)
    z,_=complete(resize(w,m)*d.conj(),n,17/16,1.5,1/16,1.5*t)
    return z*d


def multiplier(g,m,w,p,tail,edge=False,jh_gain=1.):
    q,iq,K,dot=g.q,g.iq,g.h,g.dot
    if not w.any():
        return np.zeros_like(q)
    M=dot(w,w)
    if m in ("ngm4","ngm6","visible"):
        return np.zeros_like(q)
    if m=="leith":
        return -q*np.sqrt(dot(q*w,w))/(np.sqrt(2.)*K)**3
    if m=="jh":
        rate=np.sqrt(dot(q*w,q*w))/(K**6*(1.-.95/np.log(K)))
        return jh_gain*rate*q*(.95*dot(q*w,w)/M-q)
    U=dot(iq*w,w)
    S=np.sqrt(M)
    D=(q/K**2)**3
    a,b=dot(iq*w,D*w),dot(w,D*w)
    e,z=dot(iq*w,p),dot(w,p)
    r=K-np.maximum(g.x,abs(g.y))
    edge_shape=r<=K/8
    if edge:
        D=np.where((r>0)&(r<K),K**1.5/(40*(1+3.**((r-1.)*(32./K)**.2))),0.)
        a,b=dot(iq*w,D*w),dot(w,D*w)
        edge_shape=D
    dz=max(0.,-z)+tail*S*dot(w,w*edge_shape)
    de=dz/(K*(K+np.sqrt(S/(np.pi*g.nu))))
    A=np.array([[a,-U],[b,-M]])
    lam=0.
    if np.linalg.det(A)>1.e-12*U*b:
        lam=float(np.clip(np.linalg.solve(A,[e+de,z+dz])[0],0,2*S))
    gam=min((lam*a-e-de)/U,(lam*b-z-dz)/M,2*S)
    rate=gam-lam*D
    assert dot(w,p+w*rate)<=-dz+1.e-10 and dot(w*iq,p+w*rate)<=-de+1.e-10
    return rate


def predict(v,steps,dt,model,nu=.001,axis=1,tail=.5,reach=3.5,
            law="gaussian",semi=True,damp=.025,protect=True,edge=False,atten=0.,
            jh_gain=1.):
    """One track; no CPU performance claims. Closure and force coordinates match."""
    n=len(v)
    grad=model in ("ngm4","ngm6")
    g=Grid(n,nu=nu,filtered=grad,forced=False)
    G=g.gauss
    if grad:
        poly=Products(g,2 if model=="ngm4" else 3)
    w=v.copy() if grad else v/G
    force=np.zeros_like(w)
    if axis==1:
        force[4,0]=force[-4,0]=-2.
    else:
        force[0,4]=-2.
    force*=g.g
    fade=np.exp(-dt*(nu+.1))
    load=(1.-fade)*np.sqrt(8.)/(nu+.1)
    def norm(z,m):
        if grad:
            z=z/G
        return np.sqrt(g.dot(m*z,z))
    trace=[v.copy()]
    factors=[]
    for step in range(steps):
        e=norm(w,g.iq)
        M,alpha=weights(g.q,e*e,dt,reach,law)
        if atten:
            r=g.h-np.maximum(g.x,abs(g.y))
            M=M*np.sqrt(1.-np.where((r>0)&(r<g.h),atten*2/(1.+2.**(r-1)),0.))
        u=M*w
        if step%4==0:
            z=ring(u) if model=="line" else extend(u) if model=="fast" else np.zeros_like(u)
        if grad:
            a,b=poly.evaluate(u)
            p=M*(a+b)
        else:
            p=M*quadratic(u,z,n*2)
        l=multiplier(g,model,w,p,tail,edge,jh_gain)
        if step==0:
            initial=(p+l*w)*(1. if grad else G)
            x=w.copy()
        h=dt if step else .5*dt
        neg=np.maximum(0.,-l) if semi else 0.
        d=h*(g.drag+g.nu*g.q+neg)
        y=((1.-d)*x+2*h*(p+force+(l+neg)*w))/(1.+d)
        corr=damp/2*(x+y-2*w) if step else 0.
        x=w+alpha*corr
        y=y+(alpha-1.)*corr
        f=min([1.]+[(fade*norm(w,a)+b*load)/norm(y,a)
                    for a,b in ((g.iq,.25),(1.,1.)) if norm(y,a)])
        w=f*y if protect else y
        trace.append(w.copy() if grad else w*G)
        factors.append(f)
    return initial,np.stack(trace),np.array(factors)
