"""Directional resolved budgets on KF256 development trajectory 0.
No temporal integration. Dealias the exact snapshot Jacobian before truncation.
"""
from pathlib import Path
from argparse import ArgumentParser
from functools import lru_cache
import hashlib
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"kf256"))
from run_kf import grid,save
from fields import resize,ft,inv
from development import validation

PREFIX="a211204a6853ef05f57538dfa098f12afafec68ddb323688832216e35edef4d3"


def confirm(root):
    h=hashlib.sha256((root/"validation.header").read_bytes())
    for i in range(0,500,4):
        h.update((root/f"frames-{i:03d}.raw").read_bytes())
    if h.hexdigest()!=PREFIX:
        raise ValueError("unexpected development trajectory")


def jacobian(raw,nout):
    m=len(raw)*3//2
    x,y,_,iq=grid(m)[:4]
    w=resize(raw,m)
    a,b,c,d=inv(1j*np.array([x*iq,y*iq,np.broadcast_to(x,w.shape),np.broadcast_to(y,w.shape)])*w)
    y=resize(ft(a*d-b*c),nout)
    y[0,0]=0.
    return y


@lru_cache(maxsize=4)
def square(n):
    K=n//2
    x,y,q,iq=grid(n)[:4]
    x,y=np.broadcast_arrays(x,y)
    a=np.maximum(x,abs(y)).astype(int)
    b=np.minimum(x,abs(y)).astype(int)
    valid=(a>0)&(a<K)
    weight=(1.+(x>0))*valid
    return a,b,valid,weight,iq


def rates(w,jtrue):
    n=len(w)
    K=n//2
    a,b,valid,u,iq=square(n)
    j=jacobian(w,n)
    missing=jtrue-j
    ww=u*abs(w)**2
    inner=lambda x,y:u*(x*y.conj()).real
    z=inner(w,j)
    if max(abs(z.sum()),abs((iq*z).sum()))>1.e-10:
        raise ArithmeticError("nonlinear conservation")
    exact=-inner(w,missing)
    s=np.sqrt(ww.sum())
    # Loss in the true projected equation, and linear response scaled by S.
    r=np.stack([ww,ww*s,exact,iq*exact,inner(missing,missing),
       inner(j,j),inner(missing,j),inner(w,j),ww*np.sqrt((ww*iq).sum()/2)])
    # Average under D4 rotations and reflections. This is an estimator,
    # not a symmetry assumption on the forced ensemble.
    labels=(a*K+b)[valid]
    return np.stack([np.bincount(labels,weights=q[valid],minlength=K*K).reshape(K,K)
                for q in r])


def allowed(root):
    confirm(root)
    for i in range(500):
        raw=ft(np.ascontiguousarray(validation(root,i).T,dtype=float))
        raw[0,0]=0.
        raw=resize(raw,len(raw))
        yield i,raw


def zoom(tables,selection):
    rr=tables[selection].mean(axis=0)
    a,b=np.indices(rr[0].shape)
    def record(spec):
        w,ws,dz,de,mm,jj,jm,wj,wu=spec
        det=w*jj-wj*wj
        return dict(W=w,S_times_W=ws,dZ=dz,dE=de,missing2=mm,resolved2=jj,
                  missing_dot_resolved=jm,resolved_Z=wj,frequency=dz/w,normalized=dz/ws,
                  projection_fraction=dz*dz/(w*mm),rel_adv=jm/jj,
                  joint_frequency=(dz*jj+jm*wj)/det,joint_adv=(jm*w+dz*wj)/det,
                  speed_times_W=wu)
    for x in range(1,rr.shape[1]):
        for y in range(-1,x+1):
            selected=(a==x)&((b==y) if y!=-1 else True)
            yield dict(normal=x,tangent=y,**record(rr[:,selected].sum(axis=1)))


def main(root,out,cache):
    cache.mkdir(parents=True,exist_ok=True)
    tables={n:[] for n in (32,64,128)}
    for t,raw in allowed(root):
        J=jacobian(raw,128)
        for n in tables:
            tables[n].append(rates(resize(raw,n),resize(J,n)))
        if t%100==99:
            print(t+1,flush=True)
    rows=[]
    directions=[]
    for n,q in tables.items():
        q=np.array(q)
        np.save(cache/f"rates-{n}.npy",q)
        for label,selection in (("early",slice(10,255)),("late",slice(255,500)),
                                ("all",slice(10,500))):
            for x in zoom(q,selection):
                if x["tangent"]==-1:
                    rows.append(dict(n=n,window=label,**x))
                elif label=="all":
                    directions.append(dict(n=n,**x))
        print(n,"mean dZ and dE",q[10:,2:4].sum(axis=(2,3)).mean(axis=0),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"budget.csv",rows)
    save(out/"directions.csv",directions)


if __name__=="__main__":
    p=ArgumentParser()
    for k in ("root","out","cache"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
