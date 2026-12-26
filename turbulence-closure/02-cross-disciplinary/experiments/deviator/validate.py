"""FP64 device gates and blinded, interleaved one-output timing on development data."""
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import numpy as np
from engine import Four,Velocity,Standard,Protected,EdgeControl,EdgeCN,Model,kernels,cp
from generate import HERE,degree,price,classic_price
from law import AXIS,DT,NU,grid
from validate_gpu import four_blocks
from direct import diagnostic,fixture
from training import samples
from transfer import resize,confirm
from development import validation
from run_kf import lowpass,save,array_id
from device_io import build,device_info,publish
from batch import work


def norm(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def compare(n,x,src,spin=True):
    b=len(x)
    k=192 if n<=64 else 112
    fields=np.stack([fixture(n,j,True) for j in range(2)])
    probes=np.concatenate([fields,x])
    common=dict(n=n,k=k,axis=AXIS[src],interval=DT[src],nu=NU[src])
    for name in ("ngm6","ngm4","jh","visible","balance","fast","line","bare","leith"):
        if not spin and not name.startswith("ngm"):
            continue
        pair=[EdgeCN,Standard]
        extra={}
        for guard in ([False,True] if name in ("ngm6","jh") else [False]):
            if guard:
                pair=[EdgeControl,Protected]
                extra=dict(protect="radial")
            data=[]
            for e in pair:
                kw=dict(spin=spin) if e in (Standard,Protected) else {}
                a=e(model=name,batch=len(probes),**common,**extra,**kw)
                rhs=a.rhs(probes)
                y,o,_=a.run(probes,1)
                yy,oo,_=a.run(probes,1)
                if not np.array_equal(y,yy) or not np.array_equal(o,oo) or np.any(o[:,5]):
                    raise ArithmeticError((name,n,guard,"graph nonrepetition or fail",o[:,5]))
                a.close()
                data.append((rhs,y,o))
            x0,t0,l0=data[0]
            x1,t1,l1=data[1]
            k0=grid(n)[2]>=(n/4)**2
            for i in range(len(probes)):
                a,b1,c=norm(x1[i],x0[i]),norm(x1[i][k0],x0[i][k0]),norm(t1[1:,i],t0[1:,i])
                if a>5.e-12 or b1>2.e-9 or c>2.e-10 or l0[i,7]!=l1[i,7]:
                    raise AssertionError((name,n,guard,i,a,b1,c))
                yield dict(src=src,n=n,solver=name,route="CN",spin=spin,k=k,member=i,guard=guard,
                        input=array_id(probes[i]),rhs=a,upper=b1,end=c,cpu=None,count=l0[i,7])
    for name in ("line","ring","joint","jh","ngm4","ngm6","visible"):
        if not spin and not name.startswith("ngm"):
            continue
        p=Model(name,k,scheme="wide4",folded=name=="line",every=4 if name in ("line","ring") else 1)
        variants=[p]
        if n==64:
            if p.folded:
                variants.extend([replace(p,folded=False),replace(p,guard=False),replace(p,every=1)])
            if name in ("joint","jh"):
                variants.append(replace(p,mapping="symmetric"))
        for v in variants:
            data=[]
            for typ in (Four,Velocity):
                e=typ(src,n,v,b,**(dict(spin=spin) if typ==Velocity else {}))
                f,o=four_blocks(e,x)
                y,stats,_=e.run(x,2)
                a1,_,_=e.run(x,1)
                a2,st,_=e.run(None,1)
                if (not np.array_equal(a1,y[:2]) or not np.array_equal(a2,y[1:])
                        or not np.array_equal(st,stats) or np.any(st[:,5])):
                    raise ArithmeticError((v,"continuation changed or solver failed",st[:,5]))
                e.close()
                data.append((f,o,y,stats))
            for i,z in enumerate(x):
                ref,count=diagnostic(src,v,z,12)
                err=norm(data[1][0][:,i],ref[4::4])
                end=norm(data[1][2][1:,i],data[0][2][1:,i])
                if not err<1.e-10 or not end<1.e-9 or count!=data[1][1][i,19]:
                    raise AssertionError((n,v,err,end,count))
                tag=name+("_fold" if v.folded else "")+f"_{v.every}_{v.mapping}"
                yield dict(src=src,n=n,solver=tag,route="wide4",spin=spin,k=k,member=i,guard=v.guard,
                       input=array_id(z),rhs=None,upper=None,end=end,cpu=err,count=count)


def isolate():
    a=Velocity("kf",32,Model("line",112,every=4,folded=True,scheme="wide4"),2)
    x=np.stack([fixture(32,35),fixture(32,18)])
    y,o,_=a.run(x,2)
    a.run(x,1)
    with a.stream:
        a.stress[0,0,2,3]=complex(np.nan,np.inf)
    v,r,_=a.run(None,1)
    if (np.any(v[1,0]) or r[0,5]!=113 or not np.array_equal(v[:,1],y[1:,1])
            or not np.array_equal(r[1],o[1])):
        raise ArithmeticError("corrupted track escaped monitor or affected its neighbor")
    a.close()


def check(root,target):
    target.mkdir(parents=True,exist_ok=True)
    kf=root/"kf"/"dev-first"
    confirm(kf)
    isolate()
    _,case=next(samples(root/"dns"))
    rows=[]
    for n,src in ((32,"kf"),(64,"kf"),(128,"case1")):
        dev=lowpass(validation(kf,250),n) if src=="kf" else resize(case,n)*grid(n)[-1]
        w=np.stack((fixture(n,8),dev))
        rows.extend(compare(n,w,src))
        rows.extend(compare(n,w,src,False))
        print(n,src,len(rows),{t:max(y[t] or 0. for y in rows) for t in ("rhs","upper","end","cpu")},
              flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    save(target/"validation.csv",rows)
    publish(target/"hardware.json",device_info())


def suite(n):
    k=128 if n==64 else 88
    for key in ("ngm6","ngm4","jh","fast"):
        yield key,None
    for key in ("line","joint","jh","ngm6"):
        p=Model(key,k,scheme="wide4",every=4 if key=="line" else 1,
                folded=key=="line",cap=.145,rate=1.25 if key=="line" else 1.)
        yield key+"_clock",p


def timed(n,root):
    src="kf" if n==64 else "case1"
    b=30 if n==64 else 20
    raw=([lowpass(validation(root,i),n) for i in range(100,100+6*b,6)]
             if n==64 else [fixture(n,i) for i in range(b)])
    x=np.stack(raw)
    rng=np.random.default_rng(261226006+n)
    for label,p in suite(n):
        if p is None:
            k=64
            args=dict(n=n,model=label,k=k,batch=b,interval=DT[src],nu=NU[src],axis=AXIS[src])
            charge=work(label,n)*k,classic_price(label,n,True)*k
            cls=(EdgeCN,Standard)
        else:
            k=p.k
            args=dict(n=n,p=p,batch=b,src=src)
            charge=p.fft_count(n,1),price(p,n,1,True)
            cls=(Four,Velocity)
        if not charge[1]<charge[0]:
            raise ValueError((label,"cost",charge))
        engines=[build(create=c,**args) for c in cls]
        outputs={}
        for t in range(11):
            data={}
            pair=[]
            for slot,z in enumerate(rng.permutation(2)):
                e,s=engines[z]
                y,o,rate=e.run(x,1)
                if np.any(o[:,5]) or np.any(o[:,4]!=k):
                    raise ValueError((label,"development failure",o[:,5]))
                data[z]=y[-1]
                val=array_id(y)
                if val!=outputs.setdefault(z,val):
                    raise ArithmeticError("repetition mismatch")
                pair.append(dict(n=n,source="validation0" if n==64 else "synthetic",label=label,
                        batch=b,k=k,reduced=int(z),repeat=t,slot=slot,**rate,**s,work=b*charge[z],
                        input=array_id(x),output=val))
            r=norm(data[1],data[0])
            if not r<1.e-8:
                raise ValueError((n,label,r))
            yield from (dict(**row,relative=r) for row in pair)
        for e,_ in engines:
            e.close()
        cp.get_default_memory_pool().free_all_blocks()
        print(n,label,r,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--skip-timing",action="store_true")
    a=p.parse_args()
    check(a.root,a.out)
    if not a.skip_timing:
        rows=[]
        for n in (64,128):
            rows.extend(timed(n,a.root/"kf"/"dev-first"))
            save(a.out/"timings.csv",rows)
