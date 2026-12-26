"""Reproduce the discrete search from rounded, continuous pilot designs.

This is a small local search, not a proof that nearby coefficients are best.
Only the discrete linear equations use exact arithmetic here. The exact global
stability certificate is produced separately by certify.py.
"""
from fractions import Fraction as Q
from math import factorial, lcm
import json

import numpy as np

from formulas import METHODS


# Rows: s, w, common input scale, centre, sample count, limits at i*nu and zero,
# passband nuisance cap, phase cost, alternating cost. The centre represents
# A[1:], B[4+w:] at the common scale. A[0] and B[:4+w] are solved exactly.
SEEDS={
    "double6":(6,2,1024,(1380,-25,-1160,157,749),12000,.738,.957,.998,1.,.001),
    "triple7":(7,3,1024,(1561,1251,-1166,-1153,602,679),12000,.729,.967,.998,1.,.0008),
    "low9":(9,2,2048,(1728,-908,-897,616,464,72,290,-497,875,-1498,142),
            50000,.729,.953,.989,.9,.001),
}


def inverse_integer(a):
    """Return G,D with G*a=D*I via rational elimination."""
    n=len(a)
    m=[[Q(int(c)) for c in row]+[Q(i==j) for j in range(n)] for i,row in enumerate(a)]
    for i in range(n):
        k=next(k for k in range(i,n) if m[k][i])
        m[i],m[k]=m[k],m[i]
        m[i]=[x/m[i][i] for x in m[i]]
        for k in range(n):
            if k!=i:
                m[k]=[x-m[k][i]*y for x,y in zip(m[k],m[i])]
    d=lcm(*(v.denominator for r in m for v in r[n:]))
    g=np.array([[int(v*d) for v in r[n:]] for r in m],dtype=np.int64)
    assert np.array_equal(g@a,d*np.eye(n,dtype=np.int64))
    return g,d


def generate(s,w,den,center,count):
    j=np.arange(s,dtype=np.int64)
    k=4+w
    bmat=np.array([i*(-j)**(i-1) for i in range(1,5)]+[(-1)**j*j**i for i in range(w)])
    amat=np.array([(-j)**i for i in range(1,5)]+[0*j]*w)
    target=np.array([1]*4+[0]*w)*den
    rnd=np.random.default_rng(30052)
    pert=rnd.integers(-3,4,size=(count,len(center)))
    pert[0]=0
    u=pert+np.array(center,dtype=np.int64)
    a=np.c_[den-u[:,:s-1].sum(axis=1),u[:,:s-1]]
    tail=u[:,s-1:]
    g,d=inverse_integer(bmat[:,:k])
    mult=2**(w+4)
    right=target-a@amat.T-tail@bmat[:,k:].T
    assert int(abs(right).max())*int(abs(g).max())*k*mult < 2**62
    top=mult*(right@g.T)
    idx=np.all(top%d==0,axis=1)
    b=np.c_[top[idx]//d,tail[idx]*mult]
    assert np.all(b@bmat.T+mult*(a[idx]@amat.T)==mult*target)
    return a[idx]/den,b/(den*mult)


def stable(poly,radius):
    """Floating Schur screen, used only to select candidates."""
    p=poly/radius**np.arange(poly.shape[1])
    ok=np.ones(len(poly),bool)
    for _ in range(poly.shape[1]-1):
        ok&=abs(p[:,0])>abs(p[:,-1])
        q=p[:,0:1].conj()*p[:,:-1]-p[:,-1:]*p[:,:0:-1].conj()
        p=q/np.maximum(abs(q[:,0:1]),1.e-15)
    return ok


def refine(label,params):
    s,w,den,center,count,lim,r0,dpass,phase_weight,alt_weight=params
    a,b=generate(s,w,den,center,count)
    j=np.arange(s)
    rho=np.c_[np.ones(len(a)),-a]
    parasitic=np.cumsum(rho[:,:-1],axis=1)
    pi=1+a@((-1)**j)
    dc=b.sum(axis=1)
    k6=-np.abs(np.arange(-1,s)[:,None]-j[None,:])**6/720.
    leading=np.sum((rho@k6)*b,axis=1)
    idx=np.flatnonzero(stable(parasitic,r0)&(pi>.01)&(dc>.25)&(leading>.0001*dc**2))
    for h in (lim,.7,.6,.5,.32,.2,.11):
        p=rho[idx].astype(complex)
        p[:,1:]-=1j*h*b[idx]
        idx=idx[stable(p,1.-1.e-6*h**6)]
    phase=abs(1-a[idx]@(-j)**5-5*b[idx]@(-j)**4)/(120*dc[idx])
    corr=abs(b[idx]@((-1)**j*j**w))/(factorial(w)*pi[idx])
    reg=.2*np.linalg.norm(parasitic[idx,1:],axis=1)+.25*np.linalg.norm(b[idx],axis=1)
    cost=phase_weight*phase+alt_weight*corr+.005*reg
    angles=np.linspace(0.,lim,181)
    mat=np.zeros((len(angles),s,s),complex)
    mat[:,1:,:-1]=np.eye(s-1)
    for rank,i in enumerate(np.argsort(cost,kind="stable")[:25],1):
        t=idx[i]
        mat[:,0,:]=a[t]+1j*angles[:,None]*b[t]
        z=np.linalg.eigvals(mat)
        main=np.argmin(abs(z-np.exp(1j*angles[:,None])),axis=1)
        other=np.where(main[:,None]==j,0.,abs(z))
        if abs(z).max()<1.+2.e-12 and other[angles<=.56].max()<dpass:
            got=a[t],b[t]
            assert all(np.array_equal(x,y) for x,y in zip(got,METHODS[label].floats()[:2]))
            return dict(samples=count,representable=len(a),shortlist=len(idx),rank=rank,
                        cost=float(cost[i]),A=got[0].tolist(),B=got[1].tolist())
    raise ArithmeticError((label,"no verified local design"))


def check():
    return {name:refine(name,params) for name,params in SEEDS.items()}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2))
