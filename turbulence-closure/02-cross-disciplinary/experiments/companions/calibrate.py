"""Pressure, time alignment, conservation diagnostics and model isolation on synthetic states."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from objects import HERE,PINS,conv_macs,DT
from bindings import advance,step_count,array_id
from native import Native,start,health,space,li,MONITOR
from bridge import dry_coefficients
from rules import digest
import jax
import jax.numpy as jnp


def host_metrics(x):
    u=x[:,0].astype(float)
    v=x[:,1].astype(float)
    a=u-np.roll(u,1,-2)
    b=v-np.roll(v,1,-1)
    dx=[a,b,u-np.roll(u,1,-1),v-np.roll(v,1,-2)]
    mean=lambda z:z.mean(axis=(-2,-1))
    return np.stack([np.sqrt(mean((a+b)**2)/mean(sum(f*f for f in dx))),
                     mean(u*u+v*v),mean(u),mean(v)],axis=1)


def stress():
    t=np.arange(64)*2*np.pi/64
    u=np.random.default_rng(607).normal(size=(4,2,64,64)).astype("<f4")
    u[1]=2000.
    u[2,0]=4000.*np.cos(12*t)
    u[3,1,0,7]=np.inf
    uv=jnp.asarray(u)
    y,stats=jax.device_get(jax.jit(health)(uv,start(uv)))
    if (stats["first_bad"].tolist()!=[0,0,1,1] or stats["checks"].tolist()!=[0,1,1,0]
            or stats["invalid_speed"].tolist()!=[0,0,0,1] or int(stats["extra_batches"])!=1 or np.any(y[2:])
            or not np.array_equal(y[:2],u[:2])):
        raise ArithmeticError(stats)
    q=jax.device_get(jax.jit(space)(uv[:1]))
    np.testing.assert_allclose(q,host_metrics(u[:1]),rtol=5.e-6,atol=1.e-7)


def sample(work,cpu):
    """Compile both. Exercise LC only after EPD has replaced the process Gin bindings."""
    x=dry_coefficients(1)
    models={k:Native(k,work,1,[1],cpu) for k in PINS}
    checks={}
    data={}
    for key,e in models.items():
        print("checking",key,flush=True)
        a,_,_,u=e.block(x,0,1)
        with TemporaryDirectory(dir=work) as d:
            p=Path(d)/"probe.npz"
            sha=e.dump(p)
            b,q,_,v=e.block(None,1,1)
            top=np.asarray(e.u)
            e.restore(p,sha,1)
            c,r,_,w=e.block(None,1,1)
        if (not np.array_equal(b,c) or not np.array_equal(a[-1],b[0]) or
             not np.array_equal(q,r) or any(not np.array_equal(v[k],w[k]) for k in v)
             or int(q[0,4])!=285 or np.any(q[:,5]) or q[0,13]!=0 or q[0,15]!=0):
            raise ValueError("unrepeatable state")
        np.testing.assert_allclose(v["trace"][0],host_metrics(top),rtol=1.e-4,atol=2.e-6)
        z=np.stack([a[1,0],b[1,0]])
        data[key]=z
        checks[key]=dict(**e.info,raw=PINS[key].digest,steps=285,output=array_id(z),
                         speed=float(q[0,11]),peak=float(q[0,6]),restart=True,
                         sample=np.vstack([u["trace"][:,0],v["trace"][:,0]]).tolist())
        if cpu:
            # Match the previously checked native 142/143 schedule without our extra monitor.
            uv=e.encoder(x.astype("<c8"))
            fn=li.jax.jit(li._block(2,True,advance(key)))
            ref,raw,stats=fn(e.params,uv,li.empty_stats(uv))
            rel=float(np.linalg.norm(np.asarray(ref[0])-z)/np.linalg.norm(z))
            if rel>=8.e-6 or int(stats["steps"])!=285:
                raise ArithmeticError((key,"timing",rel))
            checks[key]["agreement"]=rel
        print(key,checks[key],flush=True)
        e.close()
    return checks,data


def compare_costs(work,count):
    from time import perf_counter
    pairs={}
    for key in PINS:
        rates={flag:Native(key,work,count,[1],False,diagnostics=flag) for flag in (True,False)}
        x=dry_coefficients(count)
        rows=[]
        for i in range(3):
            for flag in ((False,True) if i%2 else (True,False)):
                model=rates[flag]
                z,q,t,_=model.block(x if i==0 else None,i,1)
                rows.append(dict(t=i+1,diagnostics=flag,sha=array_id(z),
                                 hit=int(q[:,5].astype(bool).sum()),**t))
        errors=np.linalg.norm(np.asarray(rates[True].u)-np.asarray(rates[False].u))
        scale=np.linalg.norm(np.asarray(rates[True].u))
        if errors>5.e-5*scale:
            raise ValueError("diagnostics affected solve")
        for e in rates.values():
            e.close()
        pairs[key]=dict(rows=rows,relative=float(errors/max(scale,1.e-12)))
    return pairs


def run(work,host):
    stress()
    dst=HERE/"validation"
    dst.mkdir(exist_ok=True)
    p=dst/"cpu32.json"
    store=work/"companions-host.npz"
    if host:
        stats,arrays=sample(work,True)
        np.savez(store,**arrays)
        with p.open("x") as f:
            json.dump(stats,f,indent=2,allow_nan=False)
            f.write("\n")
        return
    import backend
    ref=json.loads(p.read_text())
    stats,arrays=sample(work,False)
    with np.load(store,allow_pickle=False) as z:
        for k,r in stats.items():
            old=ref[k]
            if old["output"]!=array_id(z[k]) or any(old[s]!=r[s] for s in
                     ("conv","fft","ifft","graph_mac","steps","raw")):
                raise ValueError("model change")
            delta=np.linalg.norm(arrays[k]-z[k],axis=(1,2))/np.linalg.norm(z[k],axis=(1,2))
            if not delta.max()<5.e-5:
                raise ArithmeticError((k,delta))
            print("host vs GPU",k,delta,flush=True)
            stats[k]["consistency"]=list(map(float,delta))
    impacts=compare_costs(work,50)
    proof=dict(cpu=digest(p),gpu=backend.device_info(),checks=stats,overhead=impacts,
               batch=50,step=DT,inputs={name:digest(HERE/name) for name in
               ("objects.py","bindings.py","manifest.json","native.py","calibrate.py","REGISTER.md")})
    with (dst/"gpu32.json").open("x") as f:
        json.dump(proof,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("--host",action="store_true")
    run(**vars(p.parse_args()))
