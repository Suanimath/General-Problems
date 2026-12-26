"""Timed LI deployment and restart. Every forecast starts at exactly one 64² field."""
from pathlib import Path
from time import perf_counter
import os
import numpy as np
from rules import (OPERATIONS,weights,array_id,digest,canonical,step_count,
                   physical_check)
from learned import li
import jax
import jax.numpy as jnp


def precision():
    return int(jnp.finfo(li.real_dtype()).bits)


def require_stack(cpu=False):
    root=Path(li.model_builder.__file__)
    if (root.parents[2].name!="ported" or jax.__version__!="0.10.0" or
        (not cpu and (jax.default_backend()!="gpu" or
                      os.environ.get("JAX_DEFAULT_MATMUL_PRECISION")!="highest"))):
        raise RuntimeError("use the ported jax-cfd 0.1.0, JAX 0.10.0 and highest precision")
    return dict(jax=jax.__version__,backend=jax.default_backend(),bits=precision(),
                device=str(jax.devices()[0]),precision=jax.config.jax_default_matmul_precision)


def executable(params,x):
    lowered=li.make_step().lower(params,x)
    source=lowered.as_text()
    if source.count("stablehlo.convolution")!=7:
        raise ArithmeticError("the checkpoint is not bound to the interpolation layers")
    jit=lowered.compile()
    code=jit.as_text()
    details=dict(conv=7,fft=code.count("fft_type=RFFT"),ifft=code.count("fft_type=IRFFT"),
                 graph_mac=sum(int(np.prod(layer["w"].shape)) for layer in params.values())*64**2,
                 lowered=array_id(np.frombuffer(source.encode(),dtype=np.uint8)),
                 compiled=array_id(np.frombuffer(code.encode(),dtype=np.uint8)))
    if (details["fft"],details["ifft"],details["graph_mac"])!=(3,3,OPERATIONS):
        raise ArithmeticError(("inspect the installed linear solve graph",details))
    return jit,details


def zero_faces(n):
    return jnp.zeros((n,2,64,64),dtype=li.real_dtype())


def dry_coefficients(n):
    """Smooth synthetic field with the same array format as a low-pass input."""
    y,x=np.mgrid[0:64,0:64]*2*np.pi/64
    ph=.05*np.arange(n).reshape(-1,1,1)
    w=.95*np.cos(4*y+ph)+.17*np.cos(3*y-2*x-ph)+.32*np.sin(x+ph)
    v=np.fft.rfft2(w,norm="forward")
    a,b=np.fft.fftfreq(64,1./64)[:,None],np.arange(33)[None,:]
    v*=np.exp(-(a*a+b*b)*(4*np.pi/64)**2/24)
    v[:,0,0]=v[:,32,:]=v[:,:,32]=0.
    return np.ascontiguousarray(v)


def compiled_block(frames,params,faces):
    f=li.make_block(frames//2,odd=bool(frames%2),monitor=True)
    a=f.lower(params,faces,li.empty_stats(faces))
    graph=a.as_text()
    # The save loop contains 142 mandatory steps and a conditional extra step.
    if graph.count("stablehlo.convolution")!=14:
        raise ArithmeticError("unexpected LI scan")
    return a.compile()


class Inference:
    def __init__(self,work,count,sizes,*,cpu=False):
        begin=perf_counter()
        self.info=require_stack(cpu)
        self.count=count
        self.bits=precision()
        self.events=None
        if not cpu:
            import cupy as cp
            self.events=cp.cuda.Event(),cp.cuda.Event()
        params=weights.load(work/"learned")
        self.manifest=weights.manifest(params)
        self.params=li.device_params(params)
        self.host=np.complex64 if self.bits==32 else np.complex128
        sample=dry_coefficients(count).astype(self.host)
        self.encode=li.make_encoder().lower(sample).compile()
        faces=self.encode(sample)
        _,hlo=executable(self.params,faces)
        self.info.update(hlo)
        self.blocks={k:compiled_block(k,self.params,faces) for k in sorted(set(sizes))}
        compiled=perf_counter()-begin
        # Warm all shapes with only synthetic fields and discard their states.
        for k,f in self.blocks.items():
            z,u,o=f(self.params,faces,li.empty_stats(faces))
            jax.block_until_ready((z,u,o))
            if int(o["steps"])!=step_count(k) or np.any(np.asarray(o["first_bad"])):
                raise ArithmeticError("invalid warm-up")
        self.setup=dict(setup_s=perf_counter()-begin,compile_s=compiled)
        self.u=self.stats=self.last=None
        self.frames=0

    def reset(self):
        self.u=self.stats=self.last=None
        self.frames=0

    def block(self,x,t,k):
        if self.frames!=t or (t==0)!=(x is not None) or k not in self.blocks:
            raise ValueError("bad batch sequence")
        a=perf_counter()
        if x is not None:
            # Count host conversion/upload on the wall clock only. The spectral
            # solver also uploads its input before its first device event.
            self.last=x
            dev=jax.device_put(x.astype(self.host,copy=False))
            jax.block_until_ready(dev)
        if self.events is not None:
            start,stop=self.events
            start.record()
            start.synchronize()
        if x is not None:
            self.u=self.encode(dev)
            self.stats=li.empty_stats(self.u)
        z,self.u,self.stats=self.blocks[k](self.params,self.u,self.stats)
        jax.block_until_ready((z,self.u,self.stats))
        if self.events is not None:
            stop.record()
            stop.synchronize()
            import cupy as cp
            device=cp.cuda.get_elapsed_time(start,stop)/1000.
        else:
            device=perf_counter()-a
        result=np.asarray(z)
        monitor=jax.device_get(self.stats)
        # Include conversion to the common host output and projection of round-off.
        q,delta=canonical(result.swapaxes(0,1))
        y=np.concatenate([self.last[None],q])
        self.last=q[-1].copy()
        self.frames=t+k
        peak=monitor["peak_speed2"]
        bad=monitor["first_bad"]
        certificate=physical_check(peak,bad)
        if (int(monitor["steps"])!=step_count(t+k) or int(monitor["frames"])!=self.frames
                or y.shape!=(k+1,self.count,64,33)):
            raise ValueError("inconsistent LI observation schedule")
        timing=dict(wall_s=perf_counter()-a,device_s=device,
                    transfer_s=0.,transfer_device_s=0.)
        return y,dict(raw=result,speed=peak,bad=bad,bound=certificate,
                     max_roundoff=delta),timing

    def dump(self,path):
        np.savez(path,velocities=np.asarray(self.u),last=self.last,**jax.device_get(self.stats))
        return digest(path)

    def restore(self,path,sha,t):
        if digest(path)!=sha:
            raise ValueError("learned checkpoint was changed")
        with np.load(path,allow_pickle=False) as data:
            self.u=jax.device_put(data["velocities"])
            self.last=data["last"]
            self.stats={k:jax.device_put(data[k])
                        for k in ("steps","frames","first_bad","peak_speed2")}
        self.frames=t
        if (self.u.dtype!=li.real_dtype() or self.u.shape!=(self.count,2,64,64)
               or int(self.stats["frames"])!=t or int(self.stats["steps"])!=step_count(t)):
            raise ValueError("inconsistent learned checkpoint")
        jax.block_until_ready((self.u,self.stats))

    def close(self):
        self.reset()
        self.blocks.clear()
