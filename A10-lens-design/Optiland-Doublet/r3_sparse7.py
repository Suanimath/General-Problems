"""Positive pupil rule: solve the seventh-degree moment problem in a stable basis."""
import numpy as np
from time import monotonic
from pathlib import Path
import sys,json


def basis(t,v,der=False):
    # Shifted Legendre in t and t^j T_j(2v-1). These span exactly the
    # required even polynomials of total degree <=7 in r^2 and y.
    l=2.*t-1.;m=2.*v-1.
    z=np.ones_like(t);q=np.zeros_like(t)
    A=[z,l];B=[q,z*2.]
    for j in range(1,7):
        A.append(((2*j+1)*l*A[-1]-j*A[-2])/(j+1))
        B.append(((2*j+1)*(l*B[-1]+2.*A[-2])-j*B[-2])/(j+1))
    # Angular recurrences, and derivatives with respect to v.
    H=np.vstack((z,m,2*m*m-1.,4*m**3-3.*m))
    V=np.vstack((q,z*2.,8*m,24*m*m-6.))
    w=[0,1,2,3]
    P=np.vstack((z,t,t*t,t*t*t))
    R=np.vstack((q,z,2*t,3*t*t))
    i,d=layout
    p=np.stack(A)[i];h=H[d];r=P[d]
    return p*r*h,(np.stack(B)[i]*r+p*R[d])*h,p*r*V[d]


layout=np.array([(i,j)for j in range(4)for i in range(8-2*j)]).T


def split(x,k):
    n=(len(x)-k)//2
    return x[:n],np.r_[x[2*n:],np.zeros(n-k)],x[n:2*n]


def equations(x,k,fixed=()):
    t,v,w=split(x,k)
    p,a,b=basis(t,v)
    r=p@w;r[0]-=1.
    J=np.hstack((a*w,p,b[:,:k]*w[:k]))
    if len(fixed):
        for i,u in fixed:
            r=np.r_[r,x[i]-u];J=np.vstack((J,np.eye(1,len(x),i)))
    return r,J


def margin(x,k):
    t,v,w=split(x,k)
    return min(np.min(t),np.min(1.-t),np.min(w),np.min(v[:k]),np.min(1.-v[:k]))


def guess(k,m,rng):
    n=k+m
    t=np.sort(rng.uniform(.02,.996,size=k))
    v=rng.permutation(np.linspace(.15,.96,k))
    v=np.clip(v+rng.normal(0,.04,len(v)),.06,.99)
    h=np.sort(rng.uniform(.19,.979,size=m))
    w=rng.uniform(.5,1.5,n);w/=w.sum()
    return np.r_[t,h,w,v]


def solve(k,m,start,limit=180,fixed=(),bounded=False):
    from scipy.optimize import least_squares
    def ff(x):return equations(x,k,fixed)[0]
    def jac(x):return equations(x,k,fixed)[1]
    opts=dict(max_nfev=limit,ftol=2.e-14,xtol=2.e-14,gtol=2.e-14)
    under=len(start)>20+len(fixed)
    if bounded or under:
        b=(.0005,.9995)if bounded else(-np.inf,np.inf)
        sol=least_squares(ff,start,jac=jac,method='trf',bounds=b,**opts)
    else:sol=least_squares(ff,start,jac=jac,method='lm',**opts)
    eps=np.max(abs(sol.fun))
    return dict(k=k,m=m,margin=float(margin(sol.x,k)),err=float(eps),x=sol.x.tolist(),
                calls=sol.nfev,condition=float(np.linalg.cond(sol.jac)),fixed=fixed)


def run(tag='r3sparse7',rounds=30):
    rng=np.random.default_rng(566773)
    start=monotonic();results=[];short=[]
    for k,m in ((5,3),(6,1)):
        best=None;success=0
        for j in range(rounds):
            x=guess(k,m,rng)
            f=[(k+m-1,x[k+m-1])] if k==5 else []
            a=solve(k,m,x,240,f,False)
            score=max(a['err'],max(0.,-a['margin']))
            if best is None or score<best[0]:
                best=score,a
                if j%4==0:print('approach',k,j,score,a['margin'],round(monotonic()-start,2))
            if a['err']<1.e-9 and a['margin']>0.:
                success+=1;results.append(a)
                print('found',k,j,a['margin'],a['condition'],round(monotonic()-start,2))
                if success>=2:break
        short.append(best[1])
        print('best',k,m,best[1]['err'],best[1]['margin'])
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(winners=results,best=short,seconds=monotonic()-start),
        indent=2,allow_nan=False,default=int)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:3]))

