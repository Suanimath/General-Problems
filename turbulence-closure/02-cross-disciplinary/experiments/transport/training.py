"""Offline: estimate missing-shell transfer from Case1-train only, no time evolution."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"edge"))
from transfer import jacobian,rates,zoom,save,resize,ft,inv,grid
from fields import case_samples
from run_kf import digest

SHA="36bf3ba9c87ac50cca1f636beaa4b19a23a4db6581c52004f904c87e217e6383"
SIZES=(32,64,128)


def samples(dns):
    if digest(dns/"Case1-train.mat")!=SHA:
        raise ValueError("expected only the public Case 1 training archive")
    for i,v in case_samples(dns,1,"train",range(100)):
        w=resize(ft(v),1024)
        w[0,0]=0.
        yield i,w


def main(dns,out,cache):
    out.mkdir(exist_ok=True,parents=True)
    cache.mkdir(exist_ok=True,parents=True)
    t=perf_counter()
    stats=[]
    records={n:[] for n in SIZES}
    for i,w in samples(dns):
        full=jacobian(w,128)
        for n in SIZES:
            v=resize(w,n)
            obs=rates(v,resize(full,n))
            x,y,q,iq=grid(n)[:4]
            ux,uy=inv(1j*np.stack([y*iq,-x*iq])*v)
            speed=np.sqrt(ux**2+uy**2)
            stats.append(dict(n=n,index=i,raw_id=hashlib.sha256(w.tobytes()).hexdigest(),
                  rms_w=np.sqrt(obs[0].sum()),rms_v=np.sqrt(np.mean(speed**2)),
                  max_v=np.max(speed),dZ=obs[2].sum(),dE=obs[3].sum()))
            records[n].append(obs)
        if i%10==9:
            print(i+1,round(perf_counter()-t,2),flush=True)
    save(out/"states.csv",stats)
    rows=[]
    for n in SIZES:
        a=np.array(records[n])
        np.save(cache/f"rates-{n}.npy",a,allow_pickle=False)
        for name,select in (("early",slice(0,50)),("late",slice(50,100)),("all",slice(None))):
            for r in zoom(a,select):
                if r["tangent"]==-1:
                    rows.append(dict(n=n,window=name,**r))
    save(out/"transfer.csv",rows)
    print("total_s",perf_counter()-t,flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    for arg in ("dns","out","cache"):
        p.add_argument(arg,type=Path)
    main(**vars(p.parse_args()))
