"""JAX-CFD native LC/EPD forecasts with monitor and MAC-grid diagnostics."""
from pathlib import Path
from time import perf_counter
import numpy as np
import jax
import jax.numpy as jnp
from bindings import PINS,LAYERS,executable,advance,verify,step_count
from objects import manifest
from rules import digest
from reporting import checked_canonical
from bridge import dry_coefficients,require_stack,precision
from learned import li

SPEC_LIMIT=1.e4
SPEED_CHECK=4.e5
MONITOR=("frames","steps","first_bad","peak_speed2","checks","peak_upper","invalid_speed",
         "extra_batches")


def space(uv):
    """[B,2,64,64] periodic face velocities at x- and y-offset faces."""
    u,v=uv[:,0],uv[:,1]
    def avg(a):
        return jnp.mean(a,axis=(-2,-1))
    dx=uv-jnp.roll(uv,1,axis=-2)
    dy=uv-jnp.roll(uv,1,axis=-1)
    div=dx[:,0]+dy[:,1]
    norm=avg(jnp.sum(dx**2+dy**2,axis=1))
    return jnp.stack((jnp.sqrt(avg(div**2)/jnp.where(norm>0,norm,1.)),
                      avg(u*u+v*v),avg(u),avg(v)),axis=1)


def start(uv):
    a=li.empty_stats(uv)
    a["checks"]=jnp.zeros_like(a["first_bad"])
    a["peak_upper"]=jnp.zeros_like(a["peak_speed2"])
    a["invalid_speed"]=jnp.zeros_like(a["first_bad"])
    a["extra_batches"]=jnp.int32(0)
    return a


def health(uv,stats):
    """If a sufficient (not necessary) Parseval bound is inadequate, measure the peak."""
    k=stats["steps"]+1
    live=stats["first_bad"]==0
    v=jnp.mean(uv[:,0]**2+uv[:,1]**2,axis=(-1,-2))
    finite=jnp.isfinite(v)
    high=live&finite&(v>SPEED_CHECK)
    bound=14.*jnp.sqrt(jnp.where(finite,v,0.))
    def measured(uv):
        p=jnp.max(jnp.abs(li.observe(uv)),axis=(-1,-2))
        return jnp.where(high,p,bound)
    need=jnp.any(high)
    peak=jax.lax.cond(need,measured,lambda _:bound,uv)
    ok=live&finite&jnp.isfinite(peak)&(peak<=SPEC_LIMIT)
    record=jnp.where(live&~ok,k,stats["first_bad"])
    stat=dict(frames=stats["frames"],steps=k,first_bad=record,
              peak_speed2=jnp.maximum(stats["peak_speed2"],jnp.where(live&finite,v,0.)),
              peak_upper=jnp.maximum(stats["peak_upper"],jnp.where(ok,peak,0.)),
              checks=stats["checks"]+high.astype(jnp.int32),
              extra_batches=stats["extra_batches"]+need.astype(jnp.int32),
              invalid_speed=stats["invalid_speed"]+(live&~finite).astype(jnp.int32))
    return jnp.where(ok[:,None,None,None],uv,0.),stat


def make_block(key,horizon,diagnostics=True):
    # Cumulative native step count is ceil(142.5 * t). The lower and upper
    # brackets are only averaged for observation; the latter remains live.
    if horizon<1:
        raise ValueError("empty block")
    solver=advance(key)

    def integrate(params,faces,stats):
        def one(i,state):
            u,d=state
            return health(solver(params,u),d)
        def odd(state):
            u,d=one(None,state)
            a=.5*(state[0]+u)
            return u,d,jnp.where((d["first_bad"]==0)[:,None,None,None],a,0.)
        def new_frame(state,_):
            u,d=jax.lax.fori_loop(0,142,one,state)
            i=d["frames"]+1
            last,d,out=jax.lax.cond(i%2==1,odd,lambda s:(s[0],s[1],s[0]),(u,d))
            z=li.observe(out)
            detail=space(out) if diagnostics else jnp.zeros((len(u),4),u.dtype)
            return (last,dict(d,frames=i)),(z,detail)
        (u,d),(z,info)=jax.lax.scan(new_frame,(faces,stats),None,length=horizon)
        return z.swapaxes(0,1),u,d,info
    return jax.jit(integrate)


class Native:
    def __init__(self,key,work,count,sizes,cpu=False,diagnostics=True):
        init=perf_counter()
        self.key=key
        self.info=require_stack(cpu)
        self.count=count
        if precision()!=32:
            raise ValueError("only native FP32")
        self.events=None
        if not cpu:
            import cupy as cp
            self.events=cp.cuda.Event(),cp.cuda.Event()
        params=verify(work/"auxlearn",key)
        self.manifest=manifest(params)
        self.params=li.device_params(params)
        sample=dry_coefficients(count).astype("<c8")
        self.encoder=li.make_encoder().lower(sample).compile()
        u=self.encoder(sample)
        _,info=executable(key,self.params,u)
        self.info.update(info)
        ft=3 if key=="lc" else 0
        if (info["fft"],info["ifft"])!=(ft,ft):
            raise ValueError("unexpected native Fourier work")
        mark=perf_counter()
        self.blocks={}
        for n in sorted(set(sizes)):
            fn=make_block(key,n,diagnostics)
            a=fn.lower(self.params,u,start(u))
            if a.as_text().count("stablehlo.convolution")!=2*LAYERS[key]:
                raise ArithmeticError("unexpected native integration graph")
            self.blocks[n]=a.compile()
        comp=perf_counter()-mark
        for n,f in self.blocks.items():
            z,w,o,d=f(self.params,u,start(u))
            jax.block_until_ready((z,w,o,d))
            if int(o["steps"])!=step_count(n):
                raise ArithmeticError("invalid warm-up clock")
        self.setup=dict(setup_s=perf_counter()-init,compile_s=comp)
        self.reset()

    def reset(self):
        self.u=self.stats=self.last=None
        self.frames=0

    def block(self,x,t,n):
        if self.frames!=t or (t==0)!=(x is not None) or n not in self.blocks:
            raise ValueError("unexpected native block or state")
        mark=perf_counter()
        if x is not None:
            self.last=x
            dev=jax.device_put(x.astype("<c8",copy=False))
            jax.block_until_ready(dev)
        if self.events:
            first,last=self.events
            first.record()
            first.synchronize()
        if x is not None:
            self.u=self.encoder(dev)
            self.stats=start(self.u)
        z,self.u,self.stats,d=self.blocks[n](self.params,self.u,self.stats)
        jax.block_until_ready((z,self.u,self.stats,d))
        if self.events:
            last.record()
            last.synchronize()
            import cupy as cp
            seconds=cp.cuda.get_elapsed_time(first,last)/1000.
        else:
            seconds=perf_counter()-mark
        raw=np.asarray(z)
        trace=np.asarray(d)
        stats=jax.device_get(self.stats)
        q,delta=checked_canonical(raw.swapaxes(0,1))
        y=np.concatenate((self.last[None],q))
        self.last=q[-1].copy()
        self.frames=t+n
        if (int(stats["steps"])!=step_count(t+n) or int(stats["frames"])!=t+n
            or y.shape!=(n+1,self.count,64,33) or trace.shape!=(n,self.count,4)
            or not np.isfinite(trace).all() or np.max(trace[...,0])>1.0001):
            raise ArithmeticError("invalid network output")
        timer=dict(wall_s=perf_counter()-mark,device_s=seconds,
                     transfer_s=0.,transfer_device_s=0.)
        bad=np.asarray(stats["first_bad"],dtype=np.int64)
        o=np.zeros((len(bad),24))
        o[:,4]=np.where(bad!=0,bad,step_count(t+n))
        o[:,5]=bad
        o[:,6]=np.where(bad!=0,1.e120,np.asarray(stats["peak_upper"],dtype=float))
        o[:,8]=1.
        o[:,11],o[:,12]=stats["peak_speed2"],delta
        o[:,13],o[:,14]=stats["checks"],stats["invalid_speed"]
        o[:,15]=stats["extra_batches"]
        return y,o,timer,dict(raw=raw,trace=trace)

    def dump(self,path):
        np.savez(path,velocities=np.asarray(self.u),last=self.last,**jax.device_get(self.stats))
        return digest(path)

    def restore(self,path,sha,t):
        if digest(path)!=sha:
            raise ValueError("changed native state")
        with np.load(path,allow_pickle=False) as z:
            self.u=jax.device_put(z["velocities"])
            self.last=z["last"]
            self.stats={k:jax.device_put(z[k]) for k in MONITOR}
        self.frames=t
        if (self.u.dtype!=li.real_dtype() or self.u.shape!=(self.count,2,64,64)
            or int(self.stats["frames"])!=t or int(self.stats["steps"])!=step_count(t)):
            raise ValueError("inconsistent network checkpoint")
        jax.block_until_ready((self.u,self.stats))

    def close(self):
        self.reset()
        self.blocks.clear()
