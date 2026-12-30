"""Continuous-thickness outer and inner tests for catalogue doublet surgery.

The outer interval test deliberately overestimates overlap clearance. The
inner test gives a witness satisfying nominal cap, edge and neighboring
clearance. Both use nominal mechanical radii. Ray aiming is tested separately.
"""
import os,sys
import numpy as np
from time import process_time
from w5rest_chart import Anchor,VALID,N,NAMES,ROOT,put
def s(c,R):
    return c*R*R/(1.+np.sqrt(np.maximum(0.,1.-(R*c)**2)))
def fixed(b):
    j=2*b.l
    a=b.data.a; r=b.data.r
    assert b.k in (5,6)
    R=b.R
    ri=min(R,r[b.k-2])
    ro=min(R,r[b.k+1])
    ci=a[j-1];co=a[j+4]
    ai=a[16+j-1]-s(ci,ri)
    ao=a[16+j+3]+s(co,ro)
    return R,ri,ro,ai,ao

def enclose(b,n,m,u,v):
    # Both exterior powers are affine in reciprocal thickness, so their
    # extrema occur at endpoints. For the shared surface curvature use
    # k = p/t + q/(T-t). Independent extrema of the terms give a safe
    # enclosure even across a turning point.
    T,B=b.T,b.B
    R,ri,ro,ai,ao=fixed(b)
    a=b.contact(n,m,u);z=b.contact(n,m,v)
    den=m-n
    p=n*(T-m*B)/(T*den)
    q=m*(T-n*B)/(T*den)
    lo=np.minimum(p/u,p/v)+np.minimum(q/(T-u),q/(T-v))
    hi=np.maximum(p/u,p/v)+np.maximum(q/(T-u),q/(T-v))
    lo=np.maximum(lo,-1./R);hi=np.minimum(hi,1./R)
    tiny=5.e-11
    assert np.max(lo-np.minimum(a[:,1],z[:,1]))<tiny and np.max(np.maximum(a[:,1],z[:,1])-hi)<tiny
    q0=np.minimum(a,z);q1=np.maximum(a,z)
    # Necessary upper bounds on the best possible edge and gap margins.
    e1=v+s(hi,R)-s(q0[:,0],R)-1.
    e2=T-u+s(q1[:,3],R)-s(lo,R)-1.
    ai=ai+s(q1[:,0],ri)
    ao=ao-s(q0[:,3],ro)
    return np.minimum.reduce((e1,e2,ai,ao))
def witness(b,n,m,t):
    a=b.contact(n,m,t)
    T=b.T
    R,ri,ro,ai,ao=fixed(b)
    return np.minimum.reduce((t+s(a[:,1],R)-s(a[:,0],R)-1.,
          T-t+s(a[:,3],R)-s(a[:,1],R)-1.,ai+s(a[:,0],ri),
          ao-s(a[:,3],ro),1.-np.max(abs(a[:,:4]),axis=1)*R))
def screen(b,span=48,levels=11,check=lambda:None,ids=VALID):
    start=process_time()
    stats=np.zeros((levels,3),np.int64)
    good=[];raw=0;unknown=0;failed=0
    for a in range(0,len(ids),span):
        check()
        ns=ids[a:a+span]
        i,j=np.broadcast_arrays(ns[:,None],ids[None,:])
        lo,hi,ok=b.intervals(N[i,1],N[j,1])
        if not ok.any():continue
        i=i[ok];j=j[ok]
        n=N[i,1];m=N[j,1];raw+=len(n)
        loc=np.arange(len(n));solved=np.zeros(len(n),bool)
        lower=lo[ok];upper=hi[ok]
        for level in range(levels):
            if not len(loc):break
            check()
            x=n[loc];y=m[loc]
            bounds=enclose(b,x,y,lower,upper)
            pos=witness(b,x,y,(lower+upper)/2.)
            assert (pos<=bounds+2.e-10).all()
            success=(pos>2.e-9)
            if success.any():
                sample=np.flatnonzero(success)
                gr=np.unique(loc[sample],return_index=True)[1]
                sample=sample[gr];orig=loc[sample]
                good.append(np.column_stack([i[orig],j[orig],(lower[sample]+upper[sample])*.5,pos[sample]]))
                solved[orig]=True
            viable=(bounds>=-5.e-10)&(~solved[loc])
            loc,lower,upper=loc[viable],lower[viable],upper[viable]
            stats[level]+=np.array([len(loc),np.unique(loc).size,solved.sum()])
            if level==levels-1:break
            mid=(lower+upper)*.5
            loc=np.r_[loc,loc];lower,upper=np.r_[lower,mid],np.r_[mid,upper]
        unknown+=np.unique(loc).size
        failed+=len(n)-np.unique(loc).size-int(solved.sum())
    q=np.vstack(good) if good else np.empty((0,4))
    assert len(q)+unknown+failed==raw
    return q,dict(k=b.k,nominal_cap=raw,witnesses=len(q),unknown=unknown,excluded=failed,cpu=process_time()-start,
                  levels=levels,progress=stats.tolist())
def validate(src='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    data=Anchor(src);results=[]
    for j in (6,5):
        q,d=screen(data.pair(j))
        print({k:v for k,v in d.items() if k!='progress'},flush=True)
        np.savez_compressed(ROOT/(src+'_witness'+str(j)+'.npz'),rows=q)
        results.append(d)
        put(ROOT/(src+'_mechanics.json'),results)
if __name__=='__main__':validate(*sys.argv[1:])
