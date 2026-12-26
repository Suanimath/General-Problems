"""Metadata, inputs and accounting shared by the short and long GPU runs."""
import json
import os
import platform
from time import perf_counter
import numpy as np
from batch import Batch,cp,H,HERE,fft_api,ct,grid
from run_kf import lowpass,digest,array_id,NAME

KD=HERE.parents[1]/"kf256"


def device_info():
    rt=cp.cuda.runtime
    props=rt.getDeviceProperties(rt.getDevice())
    v=ct.c_int(0)
    if fft_api().cufftGetVersion(ct.byref(v)):
        raise RuntimeError("cannot read cuFFT version")
    return dict(device=props["name"].decode(),capacity=props["totalGlobalMem"],
                numpy=np.__version__,cupy=cp.__version__,python=platform.python_version(),
                platform=platform.platform(),driver=rt.driverGetVersion(),cuda=rt.runtimeGetVersion(),
                cufft=v.value,precision="float64/complex128",shared=True)


def publish(path,info):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info,sort_keys=True,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def manifest(out,cache,sha,files,info):
    for folder in (out,cache):
        folder.mkdir(exist_ok=True,parents=True)
    path=out/"run.json"
    if path.exists():
        raise FileExistsError(path)
    code={os.path.relpath(f,HERE):digest(f) for f in
          (HERE/"batch.py",HERE/"operators.cu",HERE/"device_io.py",HERE.parent/"solver_long.py",
           KD/"run_kf.py",KD/"download.py",KD/"../public_dns/fields.py",*files)}
    record=dict(source=sha,api="Zenodo 14801580",file=NAME,interval=H,code=code,
                machine=device_info(),**info)
    publish(path,record)
    return record


def inputs(x,indices,t,n,cells=2.):
    # Exactly one archive time for each member. No later frame is passed to a solver.
    t0=perf_counter()
    frames=[x[int(i),t] for i in indices]
    w=np.array([lowpass(frame,n) for frame in frames])
    if cells!=2.:
        w*=np.exp(-grid(n)[2]*(cells*2*np.pi/n)**2/24)/grid(n)[-1]
    seconds=perf_counter()-t0
    return w,[(array_id(a),array_id(b)) for a,b in zip(frames,w,strict=True)],seconds


def build(create=Batch,**kw):
    # Includes planning, graph capture and warmup. Compile separately with
    # functions() before the first solve to avoid charging just one method.
    cp.cuda.runtime.deviceSynchronize()
    free=cp.cuda.runtime.memGetInfo()[0]
    start=perf_counter()
    obj=create(**kw)
    cp.cuda.runtime.deviceSynchronize()
    buf=sum(v.nbytes for v in vars(obj).values() if isinstance(v,cp.ndarray))
    wall=perf_counter()-start
    return obj,dict(setup_s=wall,buffer_bytes=buf,free_before=free,
                    free_after=cp.cuda.runtime.memGetInfo()[0])


def diagnostics(v,steps):
    completed=int(v[4])
    failed=int(v[5])
    if completed!=(failed or steps) or not 0<=failed<=steps or not np.isfinite(v[:11]).all():
        raise ValueError("inconsistent GPU monitor")
    return dict(steps_done=completed,failed_step=failed,peak=v[6],rescales=int(v[7]),
                min_factor=v[8],capped_stages=int(v[9]),gap=v[10])
