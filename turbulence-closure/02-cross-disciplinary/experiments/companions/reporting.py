"""Host side conversion, independent of JAX or accelerator libraries."""
import numpy as np
from rules import canonical


def checked_canonical(x):
    # Same projection as LI, with a relative roundoff check as well for
    # high-amplitude precursors. Never rescale the state or non-boundary modes.
    scale=max(1.,float(np.max(np.abs(x)))/32.)
    if scale==1.:
        return canonical(x)
    y=np.array(x,dtype=np.complex128,copy=True)
    canonical(y/scale)
    delta=0.
    for col in (0,32):
        z=y[...,col]
        avg=.5*(z+z[...,(-np.arange(64))%64].conj())
        delta=max(delta,float(np.max(abs(z-avg))))
        z[:]=avg
    return np.ascontiguousarray(y),delta
