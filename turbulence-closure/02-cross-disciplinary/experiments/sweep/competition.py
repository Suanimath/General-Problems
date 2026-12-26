"""Offline contract for the second round. No CUDA and no dataset reads at import."""
from dataclasses import asdict,dataclass,fields
import json
from pathlib import Path
import sys
import numpy as np
from schedule import Trial,H,LOCAL,CLIMATE,grid,lowpass,digest,array_id
from run_kf import open_record,NAME
from fetch_validation import BYTES,HEADER,N,URL,SIZE
from metrics_long import describe,SCALARS
sys.path.insert(0,str(CLIMATE/"independent"))
from spectra import Grid as FullGrid

SEED=26122617
TEST_SHA="2461fa5a2ea817c0332f53c17bdb43edeb173602b81a6c5e21418e3967da6441"


@dataclass(frozen=True)
class Window:
    name:str
    split:str
    first:int
    count:int
    origin:int
    horizon:int
    burn:int
    n:int=64
    cells:int=2

    def ids(self):
        return range(self.first,self.first+self.count)

    def blocks(self):
        # The short blocks permit an exact handoff at the end of a pulse.
        if self.horizon==199:
            return [(t,3) for t in range(0,39,3)]+[(t,5) for t in range(39,199,5)]
        if self.horizon%3:
            raise ValueError("unexpected window length")
        return [(t,3) for t in range(0,self.horizon,3)]

    def shape(self):
        return (self.count,self.n,self.n//2+1)


RESERVED=(
    Window("pressure","validate",1,39,0,60,10),
    Window("late","test",0,30,300,199,39),
    # Same initial states as stress64. Explicitly exploratory if invoked.
    Window("revisit","test",0,30,0,60,10)
)


def window(name):
    match=[x for x in RESERVED if name==x.name]
    if not match:
        raise ValueError(name)
    return match[0]


def order(c,jobs,b):
    if not 0<=b<len(c.blocks()):
        raise IndexError("block index")
    seed=SEED+1000*RESERVED.index(c)+b
    return list(map(str,np.random.default_rng(seed).permutation(list(jobs))))


def lock(c):
    return LOCAL/"locked"/(c.name+".json")


def trials(c):
    cfg=json.loads(lock(c).read_text())
    if cfg["window"]!=asdict(c) or cfg["seed"]!=SEED:
        raise ValueError("window or seed changed")
    if any(set(j)!={e.name for e in fields(Trial)} for j in cfg["jobs"]):
        raise ValueError("incomplete specifications")
    jobs={t["tag"]:Trial(**t) for t in cfg["jobs"]}
    if (len(jobs)!=len(cfg["jobs"]) or not set(("ngm6","jh","band","fast",cfg["primary"],
             *cfg["comparators"])).issubset(jobs) or cfg["primary"] in cfg["comparators"]
            or any(j.tag=="public" or not j.tag.isidentifier() or not j.tag.isascii()
                   or (j.pulse and j.pulse not in {t for t,_ in c.blocks()})
                   or j.fft(c.n)<=0 for j in jobs.values())):
        raise ValueError("invalid trials or schedule")
    return jobs,cfg


def raw_source(root,c):
    """Check all raw byte digests. Values are read by selecting the exact time below."""
    if c.split=="test":
        x,h=open_record(root)
        if h!=TEST_SHA:
            raise ValueError("changed public test file")
        return x,h
    if c.split!="validate" or c.origin or c.horizon+1!=N:
        raise ValueError("wrong input split")
    folder=root/"held"
    p=LOCAL/"validation_ranges.json"
    if digest(p)!=digest(folder/"index.json"):
        raise ValueError("unrecognized validation ranges")
    meta=json.loads(p.read_text())
    if (meta["split"]!=c.split or meta["url"]!=URL or meta["bytes"]!=SIZE
            or meta["ranges"]["validation.header"]!=[0,HEADER,digest(folder/"validation.header")]):
        raise ValueError("unverified validation dataset")
    x={}
    for i in c.ids():
        path=folder/f"initial-{i:02d}.raw"
        rec=meta["ranges"][path.name]
        if (rec!=[HEADER+500*i*BYTES,N*BYTES,digest(path)] or path.stat().st_size!=N*BYTES):
            raise ValueError((i,"changed source record"))
        x[i]=np.memmap(path,mode="r",dtype="<f4",shape=(N,256,256))
    return x,digest(p)


def initial(source,c):
    """Only this function returns visible values to the forecast program."""
    records=[]
    fields=[]
    for i in c.ids():
        raw=source[i][c.origin]
        a=lowpass(raw,c.n)
        records.append(dict(trajectory=i,raw=array_id(raw),input=array_id(a)))
        fields.append(a)
    return np.stack(fields),records


def status(j,v,t):
    # Do not assume a single k when counting integration steps.
    step,fail=map(int,v[4:6])
    if (not np.isfinite(v[:11]).all() or not 0<=fail<=j.steps(t)
            or step!=(fail or j.steps(t)) or v[4]!=step or v[5]!=fail
            or not 0<v[8]<=1 or not 0<=v[7]<=step):
        raise ArithmeticError("inconsistent step monitor")
    count=v[19] if j.family=="sweep" else None
    excess=v[20] if j.family=="sweep" else None
    if count is not None and (not v[7]<=count<=step or not 0.<=excess<=1.):
        raise ArithmeticError("inconsistent raw interventions")
    return dict(steps_done=step,failed_step=fail,failed_time=j.first_time(fail),
                peak=v[6],rescales=int(v[7]),min_factor=v[8],capped=int(v[9]),gap=v[10],
                attempts=count,largest_excess=excess)


def verify_pair(a,b):
    diff=float(np.max(abs(a-b)))
    if not np.allclose(a,b,rtol=5.e-11,atol=1.e-13):
        raise ArithmeticError(("independent reduction mismatch",diff))
    return diff


def summarize_native(x,alive,full):
    """Reduce one batch without truth. Double-check spectra against full complex FFTs."""
    b,n,_=x.shape
    ns=int(np.rint(np.sqrt(2)*n/2))+1
    sp=np.full((b,2,ns),np.nan)
    moments=np.full((b,len(SCALARS)),np.nan)
    if not np.any(alive):
        return sp,moments,np.zeros(4)
    active=x[alive]
    sp[alive],moments[alive]=describe(active)
    y=full.unpack(active)
    nsp,stats=full.snapshots(y)
    s=verify_pair(sp[alive,:,1:1+n//2],nsp)
    m=verify_pair(moments[alive],stats)
    v=float(np.max(np.abs(active)))
    herm=float(np.max(abs(active[:,:,0]-active[:,(-np.arange(n))%n,0].conj())))
    if v>1.e4 or herm>1.e-10:
        raise ArithmeticError(("spectral sample violation",herm,v))
    return sp,moments,np.array((s,m,v,herm))


def block_summary(c,j,t,y,o,base,full):
    """Never count a failed state. Verify finiteness and censoring from the step counter."""
    size=y.shape[0]-1
    failed=o[:,5].astype(np.int64)
    clock=np.arange(t+1,t+1+size)
    reached=np.array([j.steps(h) for h in clock])
    valid=(failed==0)|(reached[:,None]<failed)
    if np.any(y[1:][~valid]):
        raise ArithmeticError((j.tag,t,"nonzero state after failure"))
    results=[]
    for frame,alive in zip(y[1:],valid,strict=True):
        sp,st,v=summarize_native(frame,alive,full)
        ratio=st[alive,:2]/base[alive,:2]
        if np.any((ratio<=0.)|(ratio>100.)):
            raise ArithmeticError("invalid sampled budget")
        results.append((sp,st,v))
    return dict(shells=np.stack([s for s,_,_ in results]),
                moments=np.stack([m for _,m,_ in results]),
                checks=np.stack([x for _,_,x in results]),alive=valid,monitor=o)


def save_fields(folder,b,j,y,data):
    p=folder/f"{j.tag}-{b:03d}.npz"
    if not b:
        data={**data,"one":y[1]}
    np.savez(p,**data)
    return dict(first=array_id(y[0]),last=array_id(y[-1]),forecast=array_id(y),
                reduced=digest(p))
