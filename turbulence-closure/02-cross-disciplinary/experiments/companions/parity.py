"""Compare native tensor graphs with finite-volume and residual CNN oracles."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from bindings import (PINS,HERE,verify,executable,array_id)
from rules import digest
from native import space,li,require_stack


def check(work,host):
    out=HERE/"validation"/("oracle-host.json" if host else "oracle-device.json")
    details=require_stack(host)
    with np.load(work/"auxlearn"/"pairs.npz",allow_pickle=False) as z:
        uv=z["faces"]
        if uv.shape!=(4,2,64,64) or uv.dtype!=np.float32:
            raise ValueError("incorrect face samples")
        tests={}
        for key in PINS:
            params=li.device_params(verify(work/"auxlearn",key))
            x=li.jnp.asarray(uv)
            f,g=executable(key,params,x)
            y=f(params,x)
            d=np.asarray(space(y))
            y=np.asarray(y)
            ref=z[key]
            if ref.shape!=y.shape or ref.dtype!=np.float64:
                raise ValueError("wrong reference")
            flat=lambda a:np.linalg.norm(a.reshape(len(a),-1),axis=1)
            err=flat(y-ref)
            rel=err/flat(ref)
            inc=err/flat(ref-uv)
            if not (np.max(rel)<8.e-6 and np.max(inc)<2.e-4):
                raise ArithmeticError((key,rel,inc))
            tests[key]=dict(ref=array_id(ref),output=array_id(y),relative=rel.tolist(),
                 increment_relative=inc.tolist(),diagnostics=d.tolist(),graph=g)
            print(key,"relative",rel,"increment",inc,flush=True)
    dst=dict(backend=details,observations=tests,samples=array_id(uv),
             oracle=digest(HERE/"independent"/"oracle.py"))
    if not host:
        other=json.loads((HERE/"validation"/"oracle-host.json").read_text())
        if (other["samples"]!=dst["samples"] or any(tests[m]["ref"]!=other[
                         "observations"][m]["ref"] for m in PINS)):
            raise ValueError("changed oracle")
    with out.open("x") as f:
        json.dump(dst,f,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("--host",action="store_true")
    check(**vars(p.parse_args()))
