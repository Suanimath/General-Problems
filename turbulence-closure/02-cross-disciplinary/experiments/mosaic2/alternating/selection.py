"""Reproduce the local dyadic grid search after the continuous design."""
from polish import projection,eig
import numpy as np
import json


def select():
    # Centre rounded *before* this search. A fifth entry is fixed by consistency.
    base=np.array([.18988,.91643,-.82236,-.06431])
    a=np.indices([11]*4).reshape(4,-1).T-5+np.rint(256*base).astype(int)
    A=np.c_[a,256-a.sum(axis=1)]/256.
    B=projection(5,4,1)(A,np.empty((len(A),0)))
    dyadic=np.max(abs(B-np.rint(B*8192)/8192),axis=-1)<1.e-10
    A,B=A[dyadic],B[dyadic]
    th=np.array([0.,.1,.33,.47,.57,.63,.685,.72])
    q=eig(A,B,th)
    good=(np.max(abs(q[:,1:]),axis=(1,2))<1.)&(np.sort(abs(q[:,0]),axis=1)[:,-2]<.947)
    err=abs(q[good,4]-np.exp(.57j)).min(axis=1)
    idx=np.flatnonzero(good)[np.argmin(err)]
    x=np.rint(A[idx]*256).astype(int)
    y=np.rint(B[idx]*2048).astype(int)
    if not np.allclose(y,B[idx]*2048,atol=1e-7,rtol=0):
        raise ValueError("nonrepresentable weights")
    return dict(points=len(dyadic),dyadic=int(dyadic.sum()),screened=int(good.sum()),
            A_times_256=x.tolist(),B_times_2048=y.tolist(),error_at_point_57=float(err.min()))


if __name__=="__main__":
    print(json.dumps(select(),indent=2))
