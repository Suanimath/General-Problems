"""Case 1 matched-time extension. Batch 20, three separate reference trajectories."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
CLIM=HERE.parent/"climate"
sys.path[:0]=[str(CLIM),str(CLIM/"cuda")]
from protocol import Case,Job,units
from run_kf import read,save,array_id,digest,grid
from fields import resize

STEP=.25
PAIR=(0,9,19)
SIZES=(128,64,32)
MASTER=HERE.parent/"rollout"/"holdout"


def settings(n):
    if n not in SIZES:
        raise ValueError(n)
    return Case(f"Re20000-{n}",n,2,0,200,100,5,n//2)


def jobs(c):
    names=("ngm6","ngm4","visible","band","fast","line","balance","jh","leith",
           "exponential","dynamic","sdmm2","ngmr")
    plans=[Job(m,m,c.steps) for m in names]
    plans.extend((Job("strong_tail","fast",c.steps,tail=.75),
                  Job("quick","fast",c.steps//2),Job("wave","fast",c.steps*5,mode="wave")))
    return {v.tag:v for v in plans}


def sequence(c,b):
    return list(map(str,np.random.default_rng(20262000+100*c.n+b).permutation(list(jobs(c)))))


def project(w,n):
    # Keep the exact multiplication order of rollout.solver.Grid.project.
    return resize(w,n)*np.exp(-(4*np.pi/n)**2*grid(n)[2]/24)
