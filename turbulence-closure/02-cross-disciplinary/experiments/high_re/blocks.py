"""Moving circular blocks of frame IDs, not DNS samples or Fourier shells."""
from functools import lru_cache
import numpy as np

LENGTHS=(1,2,4,5,10)
PRIMARY=4
SEED=251226
REPS=50000


@lru_cache(maxsize=10)
def multiplicities(n,length):
    """Draw complete blocks uniformly with replacement, truncate only the final one."""
    if n<=0 or length not in LENGTHS or length>n:
        raise ValueError("invalid block length")
    starts=np.random.default_rng(SEED).integers(n,size=(REPS,(n+length-1)//length))
    indices=(starts[:,:,None]+np.arange(length))%n
    indices=indices.reshape(REPS,-1)[:,:n]+np.arange(REPS)[:,None]*n
    out=np.bincount(indices.ravel(),minlength=REPS*n).reshape(REPS,n).astype(float)
    out.flags.writeable=False
    return out


def intervals(delta,allowed,length):
    """Paired benefits shaped [original_id, comparison]; skip a missing pair in place.

    Keep the original lattice, including the three holes for the 'added' cohort.
    A replicate with no paired survivors contributes no quantile and is counted.
    """
    if (delta.ndim!=2 or delta.shape!=allowed.shape or allowed.dtype!=np.bool_ or
            not np.isfinite(delta[allowed]).all()):
        raise ValueError("expected finite differences on all common IDs")
    a=multiplicities(len(delta),length)
    out=[]
    # Bound peak allocation independently of how many outcomes were requested.
    for start in range(0,delta.shape[1],24):
        part=slice(start,start+24)
        mask=allowed[:,part]
        num=a@np.where(mask,delta[:,part],0.)
        den=a@mask.astype(float)
        np.divide(num,den,out=num,where=den>0)
        for y,count in zip(num.T,den.T,strict=True):
            v=y[count>0]
            lo,hi=np.quantile(v,[.025,.975]) if v.size else (None,None)
            out.append(dict(block=length,replicates=len(v),empty=REPS-len(v),
                            low=lo,high=hi))
    return out
