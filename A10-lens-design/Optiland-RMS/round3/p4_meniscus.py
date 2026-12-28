"""Topology continuation via a null meniscus in an aimed six-element system.
A zero-thickness, equal-curvature pair is an optical identity. The five
remaining elements are optimized before displacing that pair. Only
ordinary real six-element endpoints can be scored.
"""
from p4_hull import *
from scipy.optimize import brentq
from functools import lru_cache
base,I0,cfg0=baseline('f4c')
geo=np.r_[0:23,24]
@lru_cache(48)
def beam(slot,k):
    return CPU(dict(cfg0,slot=int(slot)),k)
def adjust(s,j,u):
    y=s.copy()
    if j>=0:
        y[6*j]+=(1.-u)*(2.+cfg0['reserve'])
        y[6*j+1]+=(1.-u)*(1.+cfg0['reserve'])
    return y
def basis(x,j=-1,freeze=True,gauge=None):
    possible=np.arange(12)
    if j>=0:possible=np.setdiff1d(possible,[2*j,2*j+1])
    if gauge is None:gauge=possible[np.argmax(abs(x[possible]))]
    locked=[gauge]
    if freeze and j>=0:locked+=[2*j+1,12+2*j]
    cols=np.setdiff1d(geo,locked)
    M=np.eye(25)[cols]
    if freeze and j>=0:M[cols==2*j,2*j+1]=1.
    return M
def price(y,f,C,q,j,u):
    g=adjust(C[0],j,u)
    return float(y[0]@y[0]+q*q*np.minimum(g,0)@np.minimum(g,0))
def step_matrix(A,O,r,s,lam,w,d=None):
    C=O[1:26]
    J=A[1:26]
    Jt=r@J;Gt=r@C
    offset=A[0] if d is None else A[0]+d@J
    gap=s if d is None else s+d@C
    H=Jt@Jt.T
    scale=(r*r)@(metric[:25]**2)
    H.flat[::len(H)+1]+=lam*scale
    u=dualrow(H,Jt@offset,Gt.T,gap,w)
    return u@r

def evolve(x,slot,j,u,M,steps,k=7,w=10.,d0=None,reg=.001):
    f=beam(slot,k);y=x.copy()
    if d0 is not None:
        out=f(y,26,4)
        if out is None:return None
        A,C=(v.copy()for v in out);s=adjust(C[0],j,u)
        for lm in (.02,.3,3.):
            dz=step_matrix(A,C,M,s,lm,w,d0)
            v=y.copy();v[:25]+=d0+dz
            if f(v,1,4)is not None:break
        else:return None
        y=v
    outcome=None;update=True;quiet=0
    for it in range(steps):
        if update:
            out=f(y,26,4)
            if out is None:return None
            A,C=(v.copy()for v in out);s=adjust(C[0],j,u)
            old=objective(A[0],s,w)
            if not np.isfinite(old):return None
        dz=step_matrix(A,C,M,s,reg,w)
        v=y.copy();v[:25]+=dz
        res=f(v,1,4)
        new=objective(res[0][0],adjust(res[1][0],j,u),w) if res is not None else 1.e55
        update=new<old
        if update:
            quiet=quiet+1 if old-new<1.e-11 else 0
            y=v;reg=max(1.e-9,reg*.4)
            if quiet>=3:break
        else:
            reg*=6.
            if reg>1.e9:break
    res=f(y,1,4)
    if res is None:return None
    r,c=res;g=adjust(c[0],j,u)
    return y,float(np.sqrt(objective(r[0],g,w))),float(g.min())

def distort(x,slot,j,t,goal):
    d=np.zeros(25)
    d[2*j]=(goal[0]-(x[2*j]-x[2*j+1]))/2
    d[2*j+1]=-d[2*j]
    d[12+2*j]=goal[1]-x[12+2*j]
    return d


def down(X,slot,j,bend=1.,n=14):
    # Shrinking thickness faster or slower than the net surface pair
    # power gives different routes through the nonconvex constraints.
    assert j!=(slot-6)//2
    x=X.copy()
    M=basis(x,j)
    p=x[2*j]-x[2*j+1];v=x[12+2*j]
    values=[]
    for t in np.linspace(1,0,n+1)[1:]:
        u=t**bend
        d=distort(x,slot,j,t,(p*t,v*u))
        result=evolve(x,slot,j,u,M,32,7,9.,d)
        if result is None or result[1]>40.:return None
        x,cost,s=result;values.append(cost)
    x[2*j+1]=x[2*j];x[12+2*j]=0.
    for k,w in [(7,4.),(13,28.),(14,120.)]:
        result=evolve(x,slot,j,0.,M,55,k,w)
        if result is None:return None
        x,cost,s=result
    assert abs(x[2*j]-x[2*j+1])<1.e-9 and x[12+2*j]==0.
    return x,cost,s,values

def shrink(key,dst,n='12'):
    X,I,d=baseline(key)
    slot=d['slot']
    out=[]
    start=time.monotonic()
    for j in range(6):
        if j==(slot-6)//2:continue
        for bend in (1.,1.55,.63):
            res=down(X,slot,j,bend,int(n))
            if res is None:
                print('collapse failed',key,j,bend,flush=True);continue
            x,score,sl,history=res
            out.append((j,x,score,bend,history,sl))
            print('collapse',j,bend,score,sl,'time',time.monotonic()-start,flush=True)
    if not out:raise RuntimeError('No feasible reduction path')
    j,x,score,bend,history,sl=zip(*out)
    np.savez('models/'+dst+'.npz',j=j,x=x,rms=score,bend=bend,history=history,slack=sl,slot=slot,I=I,key=key)

if __name__=='__main__' and sys.argv[1]=='down':shrink(*sys.argv[2:])

