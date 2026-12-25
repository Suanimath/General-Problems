"""Common bounded Gauss-Newton subproblem for J14 and DG."""
import numpy as np
from scipy.optimize import lsq_linear

def sqp(H,q,lo,hi):
    """Solve the strictly convex local box problem. Use a feasible active set.
    Bounds include zero. The only approximations are regularization and
    the KKT tolerance. A BVLS fallback covers rare ill-conditioned systems."""
    n=len(q)
    v=np.clip(-np.linalg.solve(H,q),lo,hi)
    state=(v>=hi).astype(int)-(v<=lo).astype(int)
    for k in range(3*n+2):
        active=state!=0
        free=~active
        if free.any():
            a=v.copy()
            a[free]=np.linalg.solve(H[free][:,free],-q[free]-H[free][:,active]@v[active])
            bad=free&((a<lo)|(a>hi))
            if bad.any():
                indices=np.flatnonzero(bad)
                fac=(np.where(a[bad]>hi[bad],hi[bad],lo[bad])-v[bad])/(a[bad]-v[bad])
                t=np.argmin(fac);j=indices[t]
                v=np.clip(v+fac[t]*(a-v),lo,hi)
                state[j]=1 if a[j]>hi[j] else -1
                v[j]=hi[j] if state[j]==1 else lo[j]
                continue
            v=a
        d=(H@v+q)*state
        j=np.argmax(d)
        if d[j]<=1.e-11*max(1.,np.linalg.norm(q,np.inf)):return v
        state[j]=0
    A=np.linalg.cholesky(H).T;b=-np.linalg.solve(A.T,q)
    return lsq_linear(A,b,bounds=(lo,hi),method='bvls',tol=1.e-11).x

