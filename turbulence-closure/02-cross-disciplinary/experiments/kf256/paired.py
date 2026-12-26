"""Track-level descriptive resampling, shared across the KF256 audits."""
from functools import lru_cache
import numpy as np


@lru_cache(4)
def weights(n,seed=251226,resamples=50000):
    if not (n>=1 and resamples>0):
        raise ValueError("empty resample")
    indices=np.random.default_rng(seed).integers(n,size=(resamples,n))
    matrix=np.zeros((resamples,n),float)
    np.add.at(matrix,(np.arange(resamples)[:,None],indices),1./n)
    return matrix


def paired(a,b,larger=False,seed=251226):
    """Positive signed gain always favors a. Extra dimensions are not samples."""
    a,b=np.array(a,float),np.array(b,float)
    if (a.ndim!=1 or b.shape!=a.shape or not np.isfinite(a).all()
            or not np.isfinite(b).all()):
        raise ValueError("expected two paired vectors of finite observations")
    d=a-b if larger else b-a
    low,high=np.quantile(weights(len(a),seed)@d,[.025,.975])
    return dict(n_pairs=len(a),candidate=a.mean(),reference=b.mean(),gain=d.mean(),
                reduction_pct=None if larger or b.mean()<=0 else 100*d.mean()/b.mean(),
                low=low,high=high,wins=int((d>0).sum()),ties=int((d==0).sum()),
                losses=int((d<0).sum()),minimum=d.min(),maximum=d.max())


def trap(x):
    if len(x)<2:
        raise ValueError("two endpoints required")
    x=np.array(x,float)
    return (.5*x[0]+x[1:-1].sum(axis=0)+.5*x[-1])/(len(x)-1)
