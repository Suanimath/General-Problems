"""Blind Mosaic solver work. Reads only the previously prepared input cache."""
from argparse import ArgumentParser
from importlib.metadata import version
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import jax
from engine import Engine,cp,library,ct
from vendor_check import Mosaic,PIN
from spec import (methods,config,order,manifest,names,read,dump,crc,data_id,file_name,save,
                  GRIDS,SEEDS,BASES,END,REPEATS)


def hardware(api):
    if (api.device.platform!="gpu" or len(jax.devices("gpu"))!=1 or
            cp.cuda.runtime.getDeviceCount()!=1 or jax.config.x64_enabled):
        raise RuntimeError("require exactly one visible GPU, FP32 and no CPU fallback")
    prop=cp.cuda.runtime.getDeviceProperties(0)
    v=ct.c_int()
    if library().cufftGetVersion(ct.byref(v)):
        raise RuntimeError("could not identify cuFFT")
    return dict(device=prop["name"].decode(),jax_device=api.device.device_kind,
         memory=prop["totalGlobalMem"],driver=cp.cuda.runtime.driverGetVersion(),
         cuda=cp.cuda.runtime.runtimeGetVersion(),cufft=v.value,
         versions={k:version(k) for k in ("jax","jaxlib","exponax","equinox","jax-cfd","numpy",
                                          "scipy","cuda-bindings")},
         cupy=cp.__version__,shared=True,upstream=PIN,
         preallocate=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
         precision="FP32 fields, complex64 spectra",transport="in-process, synchronized to host")


def load_inputs(n,header,cache):
    inputs={}
    for s in SEEDS:
        file=cache/f"v0-{n}-{s}.npy"
        seal=header["ids"][str(s)]["grids"][str(n)]
        if crc(file)!=seal["file"]:
            raise ValueError("wrong input file")
        x=np.load(file,allow_pickle=False)
        if (data_id(x)!=seal["array"] or x.dtype!=np.float32 or x.shape!=(n,n,1,2)
                or not np.isfinite(x).all()):
            raise ValueError("invalid input velocity")
        x.flags.writeable=False
        inputs[s]=x
    return inputs


def rollout(n,api,out,cache,header):
    inputs=load_inputs(n,header,cache)
    implementations=methods()
    engines={}
    records=[]
    seals={}
    first={}
    for r in range(REPEATS+1):
        for seed,x in inputs.items():
            for slot,name in enumerate(order(n,r,seed)):
                # Both branches return a synchronized NumPy array of all four outputs.
                # First calls also pay any remaining JIT, plan and graph preparation.
                cp.cuda.Device().synchronize()
                start=perf_counter()
                if name in BASES:
                    y=api.solve(name,x)
                    plan_s=None
                else:
                    if name not in engines:
                        engines[name]=Engine(n,implementations[name])
                        plan_s=engines[name].plan_s
                    else:
                        plan_s=0.
                    y=engines[name].solve(x)
                wall=perf_counter()-start
                if y.shape!=(END,n,n,1,2) or y.dtype!=np.float32:
                    raise RuntimeError((name,n,"invalid output dimensions"))
                y=np.ascontiguousarray(y)
                f=file_name(n,seed,name)
                if not r:
                    first[f]=y.copy()
                    np.save(cache/f,y,allow_pickle=False)
                    seals[f]=crc(cache/f)
                same=data_id(y)==data_id(first[f])
                if not same:
                    # Keep divergent or nondeterministic repetitions for diagnostics.
                    extra=f"repeat-{r}-{f}"
                    np.save(cache/extra,y,allow_pickle=False)
                    seals[extra]=crc(cache/extra)
                records.append(dict(grid=n,repeat=r,seed=seed,slot=slot,solver=name,
                     input=data_id(x),output=data_id(y),wall_s=wall,plan_s=plan_s,identical=same,
                     finite=bool(np.isfinite(y).all())))
            if data_id(x)!=header["ids"][str(seed)]["grids"][str(n)]["array"]:
                raise ValueError("changed input")
        save(out/f"times-{n}.csv",records)
        print("grid",n,"repeat",r,"calls",len(records),"wall_s",
              round(sum(row["wall_s"] for row in records),3),flush=True)
    for e in engines.values():
        e.close()
    dump(out/f"seal-{n}.json",dict(files=seals,times=crc(out/f"times-{n}.csv"),
                                   calls=len(records)))
    cp.get_default_memory_pool().free_all_blocks()


def main(upstream,out,cache,resume=False):
    header=read(out/"inputs.json")
    if header["config"]!=config() or header["code"]!=manifest():
        raise ValueError("the submitted protocol changed")
    api=Mosaic(upstream)
    for name in BASES:
        api.prepare(name)
    info=hardware(api)
    info["inputs"]=crc(out/"inputs.json")
    print(info,flush=True)
    file=out/"hardware.json"
    if file.exists():
        if not resume or read(file)!=info:
            raise FileExistsError(file)
    else:
        dump(file,info)
    for grid in GRIDS:
        seal=out/f"seal-{grid}.json"
        if seal.is_file():
            record=read(seal)
            if (crc(out/f"times-{grid}.csv")!=record["times"] or
                    any(crc(cache/f)!=h for f,h in record["files"].items())):
                raise ValueError("previously sealed record changed")
            continue
        # Preserve the record of any interrupted, incomplete timing series.
        target=out/f"times-{grid}.csv"
        if target.exists():
            if not resume:
                raise FileExistsError(target)
            target.rename(out/f"interrupted-{grid}-{crc(target)[:12]}.csv")
        rollout(grid,api,out,cache,header)
    files=["inputs.json","hardware.json"]+[f"seal-{n}.json" for n in GRIDS]
    dump(out/"complete.json",{f:crc(out/f) for f in files})


if __name__=="__main__":
    p=ArgumentParser()
    for key in ("upstream","out","cache"):
        p.add_argument(key,type=Path)
    p.add_argument("--resume",action="store_true")
    main(**vars(p.parse_args()))
