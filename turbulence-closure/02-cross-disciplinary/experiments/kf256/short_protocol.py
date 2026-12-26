"""Frozen forecast schedule shared by the GPU driver and CPU-only auditor."""
import numpy as np
from run_kf import MODELS,REFINE,STEPS,COUNT,SEED

METHODS=tuple(MODELS)+("fast","line","balance","jh")
BLOCKS=((64,STEPS),(32,STEPS),(64,2*STEPS))


def schedule(n,k):
    if (n,k) not in BLOCKS:
        raise ValueError("unknown block")
    return (METHODS,tuple(range(COUNT)),5) if k==STEPS else (tuple(MODELS),REFINE,1)


def sequence(n,k,j,t):
    methods,_,_=schedule(n,k)
    r=np.random.default_rng(SEED+n*1000+2*t+j+(k!=STEPS)*500)
    return list(map(str,r.permutation(methods)))


def key(n,k,origin,m):
    return f"N{n}-k{k}-t{origin}-{m}"
