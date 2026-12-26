"""Second public experiment. Pins the first round's unchanged evaluator and clock."""
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from pair import HERE,OLD,Pair,GRIDS,SEEDS,MEASURE,END,step_size
import mosaic.spec as first
from mosaic.spec import (BASES,SEED as previous_seed,REPEATS,HASH,ROOT as PREVIOUS_ROOT,crc,
                         save,read,dump,table,data_id,file_name,reference_path)
ROOT=HERE
MAIN="diagonal"
SEED=202612262


def methods():
    old=first.methods()
    active=[old[k] for k in ("compact","rk4","etd2","etd2_wide")]
    p=Pair(MAIN,cap=0.)
    def add(label,**kw):
        active.append(replace(p,label=label,**kw))
    active.append(p)
    add("limit",cap=.135)
    add("narrow",width=.9)
    add("outer",side=16)
    add("smaller",side=14)
    add("tail",loss=2.)
    add("biased",rule="biased")
    add("symmetric",mapping="symmetric",cap=.135)
    add("precise",rule="exact")
    add("wide",scheme="wide")
    add("wide_grid",scheme="wide",rule="grid",side=20,halves=1,cap=.14)
    add("old_grid",scheme="old",rule="grid",side=20,halves=1,cap=.14)
    add("grid",rule="grid")
    for scheme in ("advance","timed","center"):
        add("duo_"+scheme,scheme=scheme,halves=1)
    add("duo_grid",scheme="advance",rule="grid",halves=1,side=20)
    add("duo_exact",scheme="advance",rule="exact",halves=1)
    if len({m.label for m in active})!=len(active):
        raise ValueError("repeated label")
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
    keys=("pair.py","spec.py","diagonal.cu","dual.cu","dual.py","twostage/coefficients.py",
          "engine.py","run.py","verify.py","REGISTER.md",
          "alternating/certificate.json","alternating/exact.py","departure.py","synthetic.json")
    return {**{"../mosaic/"+k:v for k,v in first.manifest().items()},
            **{k:crc(ROOT/k) for k in keys}}


def transforms(n,key):
    if key in BASES or key in ("compact","rk4","etd2","etd2_wide"):
        return first.transforms(n,key)
    p=methods()[key]
    m,_=p.layout(n)
    calls=p.rhs(round(END/step_size(n)))
    norm=calls*5*(m/n)**2*np.log(m)/np.log(n)
    return calls,m,norm,norm+2+2*END
