"""Six- and twenty-interval stability pilots on the first validation series."""
import argparse
import numpy as np
from pathlib import Path
from batch import Batch
from envelope import Protected
from run_kf import lowpass,save
from development import validation
from pilot_gpu import metrics


def solve(root,out):
    n=64
    ids=tuple(range(0,480,16))
    rows=[]
    ref=np.stack([[lowpass(validation(root,i+h),n) for i in ids] for h in range(21)])
    for k in (32,40,48):
        for m,prot in (("ngm6","radial"),("jh","radial"),("fast","plain"),("fast","radial"),
                       ("fast","spectral"),("jh","spectral"),("ngm6","spectral"),
                       ("balance","spectral")):
            g=Protected(n,m,len(ids),k,protect=prot)
            raw,obs,t=g.run(ref[0],20)
            if np.any(obs[:,20]>1.e-10):
                raise ArithmeticError("admissibility")
            if k==32 and m=="fast" and prot=="radial":
                p=Batch(n,m,len(ids),k)
                x,o,_=p.run(ref[0],6)
                delta=np.linalg.norm(x[-1]-raw[6])/np.linalg.norm(x[-1])
                print("common radial, six intervals",delta,flush=True)
                if delta>1.e-7:
                    raise ArithmeticError("inconsistent radial control")
                p.close()
            fail=int(np.sum(obs[:,5]!=0))
            row=dict(n=n,k=k,m=m,protection=prot,failed=fail,projects=int(obs[:,7].sum()),
                     min_factor=obs[:,8].min(),inj_violation=obs[:,20].max(),**t)
            if not fail:
                row.update(metrics(raw,ref))
            print(k,m,prot,fail,row["projects"],*(round(row.get(f,999),4) for f in
                  ("min_factor","omega","log","pooled_log","E","Z","device_s")),flush=True)
            rows.append(row)
            keys=dict.fromkeys(k for r in rows for k in r)
            save(out,[{**keys,**r} for r in rows])
            g.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","out"):
        p.add_argument(k,type=Path)
    solve(**vars(p.parse_args()))
