"""Mosaic third trial. Same timing and assessment, stronger Fourier control."""
from dataclasses import asdict,replace
import numpy as np
from stress import (HERE,OLD,PREV,Shape,Spectral,Pair,GRIDS,SEEDS,MEASURE,END,step_size)
import mosaic.spec as first
import mosaic2.spec as second
from mosaic.spec import (BASES,REPEATS,HASH,crc,save,read,dump,table,data_id,file_name,reference_path)

ROOT=HERE
MAIN="octagon"
SEED=202612263


def methods():
    old=second.methods()
    active=[old[k] for k in ("rk4","etd2","etd2_wide","diagonal","outer","wide_grid")]
    p=Shape(MAIN)
    active.extend((Spectral(),p))
    def add(label,**kw):
        active.append(replace(p,label=label,**kw))
    add("oct_safe",cap=.14)
    add("oct_symmetric",mapping="symmetric",cap=.14)
    add("oct_plus",rule="biased")
    add("oct_exact",rule="exact")
    add("oct_wide",scheme="wide")
    add("oct_15",side=15)
    add("oct_14",side=14)
    add("oct_tail",loss=2.)
    add("spin",support="disk")
    add("spin15",side=15,support="disk")
    add("spin_exact",support="disk",rule="exact")
    if len({m.label for m in active})!=len(active):
        raise ValueError("duplicated case")
    return {m.label:m for m in active}


def names():
    return (*BASES,*methods())


def config():
    return dict(reference=HASH,grids=list(GRIDS),seeds=list(SEEDS),
                times=list(range(1,END+1)),score=MEASURE,primary=MAIN,
                standard=list(BASES),repeats=REPEATS,ordering=SEED,
                approaches=[asdict(v) for v in methods().values()])


def order(n,r,seed):
    if n not in GRIDS or seed not in SEEDS or not 0<=r<=REPEATS:
        raise ValueError("invalid input triple")
    return list(map(str,np.random.default_rng(SEED+n*1000+r*10+seed).permutation(names())))


def manifest():
    keys=("stress.py","spec.py","project.cu","engine.py","run.py","verify.py",
          "optimized/__init__.py","optimized/fourier.py","optimized/synthetic.json",
          "REGISTER.md","DESIGN.md","suppression.py","synthetic.json")
    return {**{"../mosaic2/"+k:v for k,v in second.manifest().items()},
            **{k:crc(HERE/k) for k in keys}}


def transforms(n,key):
    steps=round(END/step_size(n))
    if key=="fourier":
        return 2*steps,n,10*steps,10*steps+1+END+2*(3+3*END)
    if key in BASES or not isinstance(methods()[key],Shape):
        return second.transforms(n,key)
    p=methods()[key]
    m,_=p.layout(n)
    calls=p.rhs(steps)
    norm=calls*4*(m/n)**2*np.log(m)/np.log(n)
    return calls,m,norm,norm+2+2*END
