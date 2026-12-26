"""GPU-only receipts for the DG study. No automatic fallback to a CPU backend."""
import os, time, sys, json, subprocess, hashlib
from pathlib import Path
from importlib.metadata import version
import numpy as np
from base_dg import require, save, UPSTREAM
from functools import wraps
import pynvml as nv

def nvinit():
    nv.nvmlInit()
    h=nv.nvmlDeviceGetHandleByUUID(os.environ['DG_GPU_UUID'])
    return h

def device_info():
    h=nvinit()
    return dict(model=nv.nvmlDeviceGetName(h),uuid=nv.nvmlDeviceGetUUID(h),
                driver=nv.nvmlSystemGetDriverVersion(),sm=list(nv.nvmlDeviceGetCudaComputeCapability(h)),
                total_MiB=nv.nvmlDeviceGetMemoryInfo(h).total//2**20)

def processes(h):
    return {x.pid:int(x.usedGpuMemory//2**20) for x in nv.nvmlDeviceGetComputeRunningProcesses(h)}

def initialize():
    for k,v in dict(JAX_PLATFORMS='cuda',JAX_PLATFORM_NAME='cuda',JAX_ENABLE_X64='1',
                    JAX_DEFAULT_MATMUL_PRECISION='highest',XLA_PYTHON_CLIENT_PREALLOCATE='false').items():
        require(os.environ.get(k)==v,k)
    import jax
    require(jax.default_backend()=='gpu' and jax.config.x64_enabled and len(jax.devices())==1,'one GPU, x64')
    require(jax.config.jax_default_matmul_precision=='highest','matmul precision')
    packages=['jax','jaxlib','jax-cuda12-plugin','jax-cuda12-pjrt','numpy','scipy','cma','psutil','nvidia-ml-py','quadprog']
    versions={name:version(name) for name in packages}
    require(all(versions[k]=='0.6.1' for k in packages[:4]),'JAX stack')
    d=jax.devices()[0]
    meta=dict(**device_info(),versions=versions,backend=jax.default_backend(),python=sys.version.split()[0],
         device=str(d),platform_version=d.client.platform_version,x64=True,matmul=jax.config.jax_default_matmul_precision,
         tf32_override=os.environ.get('NVIDIA_TF32_OVERRIDE'),upstream=UPSTREAM)
    require(meta['model']==d.device_kind and os.getpid() in processes(nvinit()),'CUDA PID/target mismatch')
    return meta

class Receipt:
    """Assert placement and precision of actual outputs before every host conversion."""
    def __init__(self, folder):
        import jax
        self.dir=Path(folder)
        self.dir.mkdir(parents=True,exist_ok=True)
        self.start=time.perf_counter()
        self.cpu0=time.process_time()
        self.meta=initialize()
        self.device=jax.devices()[0]
        self.counts={}
        self.h=nvinit()
        self.sync()

    def check(self,tag,a,n=1):
        require(a.dtype==np.float64 and a.devices()=={self.device},f'GPU FP64 required for {tag}')
        a.block_until_ready()
        if tag not in self.counts:
            self.counts[tag]=dict(device=str(self.device),dtype=str(a.dtype),first_shape=list(a.shape),packets=0,designs=0)
        row=self.counts[tag]
        row['packets']+=1
        row['designs']+=int(n)
        return a

    def wrap(self,tag,fn,batch=False):
        @wraps(fn)
        def run(*args,**kwargs):
            out=fn(*args,**kwargs)
            return self.check(tag,out,len(out) if batch else 1)
        return run

    def sync(self):
        usage=processes(self.h)
        pid=os.getpid()
        require(pid in usage,'PID disappeared from expected GPU')
        peak=self.device.memory_stats() or {}
        rec=dict(**self.meta,pid=pid,wall=time.perf_counter()-self.start,cpu=time.process_time()-self.cpu0,
                 utc=time.time(),pid_MiB=usage[pid],external_pids=len(usage)-1,counts=self.counts,
                 memory={k:int(v) for k,v in peak.items() if 'peak' in k or 'in_use' in k})
        save(self.dir/'gpu.json',rec)
        return rec

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fingerprint(paths):
    return {Path(p).name:digest(p) for p in paths}

