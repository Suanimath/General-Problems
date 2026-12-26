"""Forecast-side summaries. Requires no DNS records and no GPU to import."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from plan import CLIM
from metrics_long import describe
sys.path.insert(0,str(CLIM/"independent"))
from spectra import Grid


@lru_cache(3)
def full_grid(n):
    return Grid(n,2)


def trace_values(values,y,o,j,left,shells=None):
    """Check every surviving output with an independent full-complex representation."""
    full=full_grid(y.shape[-2])
    peak=np.zeros(2)
    for t in range(0 if left==0 else 1,len(y)):
        ok=(o[:,5]==0)|(o[:,5]>(t+left)*j.k)
        if np.any(y[t,~ok]):
            raise ArithmeticError("failed member is not latched")
        values[left+t]=np.nan
        if shells is not None:
            shells[left+t]=np.nan
        if ok.any():
            active=np.ascontiguousarray(y[t,ok])
            spec,diag=describe(active)
            a,b=full.snapshots(full.unpack(active))
            for i,(u,v) in enumerate(((spec[:,:,1:full.half+1],a),(diag,b))):
                if not np.allclose(u,v,rtol=1.e-11,atol=1.e-13):
                    raise ArithmeticError("independent reduction mismatch")
                peak[i]=max(peak[i],np.max(abs(u-v)))
            values[t+left,ok]=diag
            if shells is not None:
                shells[t+left,ok]=spec
            if (diag[:,:2]>100*values[0,ok,:2]).any():
                raise ArithmeticError("missed sampled norm threshold")
    return dict(check_spectrum=peak[0],check_globals=peak[1])
