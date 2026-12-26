"""Synthetic and laminar verification only. No opening of benchmark data."""
from argparse import ArgumentParser
import gc
from pathlib import Path
import numpy as np
from spec import BASES,GRIDS,methods,save,dump,crc,ROOT
from method import reference,synthetic
from engine import Engine,cp
from forecast import hardware
from vendor_check import Mosaic


def compare(y,z):
    if y.shape!=z.shape or not np.isfinite(y).all() or not np.isfinite(z).all():
        raise ValueError("invalid validation fields")
    x=(y.astype(float)-z).reshape(len(y),-1)
    return float(np.max(np.linalg.norm(x,axis=1)/np.linalg.norm(z.reshape(len(z),-1),axis=1)))


def shear(n):
    a=np.zeros((n,n,1,2),dtype=np.float32)
    t=2.
    rate=.05*16+.1
    a[:,:,0,0]=-np.expm1(-rate*t)/rate*np.sin(8*np.pi*(np.arange(n)+.5)/n)
    return a


def test_method(n,m,v):
    # 4 outputs after 4,8,12,16 steps, including start-up and regular calls.
    ref=reference(v,m,16,4)
    gpu=Engine(n,m)
    try:
        got=gpu.solve(v,16,4)
        again=gpu.solve(v,16,4)
        if not np.array_equal(got,again):
            raise ArithmeticError("uncleared carry or non-determinism")
        if m.label=="compact":
            # Exercise the ten-step captured path with the same initial state.
            many=gpu.solve(v,52,13)
    finally:
        gpu.close()
    err=compare(got,ref)
    unrolled=None
    if m.label=="compact":
        direct=Engine(n,m,capture=False)
        try:
            raw=direct.solve(v,52,13)
            if not np.array_equal(many,raw):
                raise ArithmeticError("graph differs from raw stepping")
            unrolled=compare(many,reference(v,m,52,13))
        finally:
            direct.close()
    if err>3.e-5 or unrolled is not None and unrolled>5.e-5:
        raise ArithmeticError((n,m.label,err,unrolled))
    return dict(solver=m.label,n=n,steps=16,max_rel=err,unroll_rel=unrolled,
                deterministic=True,graph_match=True if unrolled is not None else None)


def main(upstream,out):
    out.mkdir(exist_ok=True,parents=True)
    api=Mosaic(upstream)
    hw=hardware(api)
    print(hw,flush=True)
    rows=[]
    exact=[]
    for n in GRIDS:
        x=synthetic(n)
        for m in methods().values():
            z=test_method(n,m,x)
            print("check",z["solver"],n,z["max_rel"],z["unroll_rel"],flush=True)
            rows.append(z)
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
    for n in GRIDS[:-1]:
        initial=np.zeros((n,n,1,2),np.float32)
        target=shear(n)
        for m in methods().values():
            e=Engine(n,m,frames=1,dt=.002,viscosity=.05)
            try:
                got=e.solve(initial,1000,1000)
                err=compare(got,target[None])
                if err>1.e-4:
                    raise ArithmeticError(("forced shear",m.label,n,err))
            finally:
                e.close()
            exact.append(dict(solver=m.label,n=n,steps=1000,rel=err,jax_rel=None))
        for base in BASES:
            got,official=api.laminar(base,n)
            err=compare(got[None],target[None])
            if not np.isclose(err,official,atol=2.e-7,rtol=2.e-5):
                raise ArithmeticError(("laminar scoring",base,n,err,official))
            exact.append(dict(solver=base,n=n,steps=1000,rel=err,jax_rel=official))
            print("laminar",base,n,err,flush=True)
    save(out/"comparison.csv",rows)
    save(out/"laminar.csv",exact)
    dump(out/"verification.json",dict(hardware=hw,files={k:crc(ROOT/k) for k in
         ("advance.cu","engine.py","method.py","spec.py","validate_cuda.py","forecast.py")}))
    print("worst",max(v["max_rel"] for v in rows),flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("upstream",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
