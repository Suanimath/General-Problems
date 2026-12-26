"""No field access on import. Input preparation, prediction and scoring are separate."""
from dataclasses import asdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from method import Method,GRIDS,SEEDS,MEASURE,END,step_size

ROOT=Path(__file__).resolve().parent
SOURCE="mosaic/benchmarks/problems/navier_stokes_grid/references/forward_kolmogorov.npz"
HASH="73f5bf71dfa511cc3f7daf75c71c73c91a0a5e1447b26b231063f396e265c5ee"
BASES=("exponax","jax-cfd")
MAIN="compact"
REPEATS=7
SEED=26122641


def methods():
    return {m.label:m for m in (
        Method(MAIN,factor=5,cap=.24,loss=1.),
        Method("full",factor=6,cap=.24,loss=1.),
        Method("thin",factor=4,cap=.24,loss=1.),
        Method("strong",factor=5,cap=.24,loss=6.),
        Method("nocap",factor=5,cap=0.,loss=1.),
        Method("nodrain",factor=5,cap=.24,loss=0.),
        Method("plain",factor=5,cap=0.,loss=0.,compensation=False),
        Method("rk4",stepper="rk4",factor=5,cap=0.,loss=0.),
        Method("etd2",stepper="etd2",factor=4,cap=0.,loss=0.),
        Method("etd2_wide",stepper="etd2",factor=5,cap=0.,loss=0.),
    )}


def names():
    return (*BASES,*methods())


def config():
    return dict(reference=HASH,grids=list(GRIDS),seeds=list(SEEDS),
                times=list(range(1,END+1)),score=MEASURE,primary=MAIN,
                standard=list(BASES),repeats=REPEATS,ordering=SEED,
                approaches=[asdict(v) for v in methods().values()])


def order(n,r,seed):
    if n not in GRIDS or seed not in SEEDS or not 0<=r<=REPEATS:
        raise ValueError("invalid grid or trial")
    return list(map(str,np.random.default_rng(SEED+n*1000+r*10+seed).permutation(names())))


def crc(path):
    return sha256(path.read_bytes()).hexdigest()


def data_id(a):
    return sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def dump(path,obj):
    def encode(item):
        if isinstance(item,np.generic):
            return item.item()
        raise TypeError(str(type(item)))
    s=json.dumps(obj,sort_keys=True,indent=2,allow_nan=False,default=encode)
    p=path.with_name(path.name+".tmp")
    p.write_text(s+"\n")
    p.replace(path)


def read(path):
    return json.loads(path.read_text())


def save(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def reference_path(upstream):
    p=upstream/SOURCE
    if crc(p)!=HASH:
        raise ValueError("inconsistent upstream reference file")
    return p


def manifest():
    keys=("method.py","engine.py","advance.cu","spec.py","forecast.py","inputs.py","evaluate.py",
          "ledger.py","REGISTER.md","vendor_check/__init__.py","vendor_check/adapter.py",
          "vendor_check/_pinned.py")
    return {key:crc(ROOT/key) for key in keys}


def file_name(n,seed,m):
    return f"{m}-{n}-{seed}.npy"


def transforms(n,key):
    """Nominal equivalent real FFTs on an N by N grid. Core count excludes I/O."""
    steps=round(END/step_size(n))
    if key=="jax-cfd":
        return None,None,None,None
    if key=="exponax":
        # Explicit nonlinear term has 4 inverse + 1 forward, ETDRK2 uses two.
        # Each step also maps q to a spectrum and back to the physical grid.
        return steps*2,n,steps*12,None
    method=methods()[key]
    m,_=method.layout(n)
    calls=method.rhs(steps)
    normal=calls*5*(m/n)**2*np.log(m)/np.log(n)
    return calls,m,normal,normal+2+2*END
