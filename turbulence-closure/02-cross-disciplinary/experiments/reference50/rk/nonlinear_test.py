"""Four-step GPU unit test on the invariant (4a,400b) sublattice using direct convolutions."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from inspect_records import DATA, require, digest, read, array_id

A = 127
X = 4*np.arange(-A,A+1)
Y = np.array([-400,0,400])
Q = X[None,:]**2+Y[:,None]**2
IX = np.ix_(Y%1024,X[A:])
COLS = 2*A+1
TEST = {(4,0):-4.65+1.23j,(12,0):1.3-.65j,(508,0):.15+.05j,
        (508,400):.24+.11j,(-504,400):-.1+.3j,(0,400):.2+.4j,(4,400):.3-.5j}


def initial():
    w = np.zeros_like(Q,dtype=np.complex128)
    for (x,y),v in TEST.items():
        w[y//400+1,x//4+A] = v
        w[-y//400+1,-x//4+A] = np.conj(v)
    return w


def advection(w):
    """Convolve full positive and negative frequencies without padding or FFT."""
    inv = np.divide(w,Q,out=np.zeros_like(w),where=Q>0)
    out = np.zeros_like(w)
    for p,yp in enumerate(Y):
        for q,yq in enumerate(Y):
            target = p+q-1
            if 0<=target<3:
                c = (yp*np.convolve(inv[p],X*w[q])-yq*np.convolve(X*inv[p],w[q]))
                out[target] += c[A:A+COLS]
    out[1,A] = 0.
    return out


def rhs(w):
    a = advection(w)
    b = a-(.1+Q/20000.)*w
    b[1,A-1] -= 2.
    b[1,A+1] -= 2.
    return b,a


def direct(w,h):
    """Independent classical RK4 tableau including the forcing and linear terms."""
    states = [w]
    rates,nonlinear = [],[]
    for factor in (.5,.5,1.,None):
        k,a = rhs(states[-1])
        rates.append(k)
        nonlinear.append(a)
        if factor is not None:
            states.append(w+h*factor*k)
    average = lambda a:np.average(np.stack(a),axis=0,weights=[1,2,2,1])
    return w+h*average(rates),[w,average(states),average(nonlinear),nonlinear[0]]


def padded(w):
    full = np.zeros((1024,513),dtype=np.complex128)
    full[IX] = w[:,A:]
    return full


def evaluate(h):
    from gpu import RK, GROUP, NEVER
    from common import signature, utc
    require(GROUP==4 and signature(h)==read(DATA/("check-00-"+("main" if h==.0005 else "half")+
                                                  ".json"))["signature"],"not the validated solver")
    start = perf_counter()
    utc_start = utc()
    w = initial()
    rk = RK(h)
    try:
        rk.load(padded(w))
        monitor,gpu_s,wall = rk.advance(4)
        state,log = rk.snapshots()
    finally:
        rk.close()
    require(int(monitor[0])==16 and monitor[1]==NEVER,"stage count or numerical failure")
    for _ in range(4):
        w,stages = direct(w,h)
    items = {}
    for k,x,small in zip(("current","previous","stage_mean","nonlinear_mean","A0"),
                         (state,*log),(w,*stages),strict=True):
        y = padded(small)
        diff = x-y
        error = float(np.linalg.norm(diff)/np.linalg.norm(y))
        maximum = float(abs(diff).max())
        diff[IX] = 0
        leakage = float(abs(diff).max())
        items[k] = dict(gpu_hash=array_id(x),independent_hash=array_id(y),relative=error,
                        max_abs=maximum,outside_lattice=leakage)
    passed = all(r["relative"]<1e-12 and r["max_abs"]<1e-10 for r in items.values())
    return dict(dt=h,passed=passed,started_utc=utc_start,ended_utc=utc(),gpu_s=gpu_s,
                integration_wall_s=wall,total_wall_s=perf_counter()-start,arrays=items)


if __name__=="__main__":
    path = DATA/"nonlinear_test.json"
    require(not path.exists(),"preserve archived nonlinear check")
    rows = [evaluate(dt) for dt in (.0005,.00025)]
    info = dict(source_sha256=digest(Path(__file__)),steps=4,initial_hash=array_id(padded(initial())),
                modes={str(k):[z.real,z.imag] for k,z in TEST.items()},tests=rows)
    path.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    for row in rows:
        print(row["dt"],row["passed"],max(r["relative"] for r in row["arrays"].values()),
              max(r["max_abs"] for r in row["arrays"].values()))
    require(all(r["passed"] for r in rows),"nonlinear check failed")
