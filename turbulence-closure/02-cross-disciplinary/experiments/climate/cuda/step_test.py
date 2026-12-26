"""Development timing, step-size and width sensitivity, validation series 0 only."""
import argparse
from pathlib import Path
import numpy as np
from batch import Batch,grid,work
from development import validation
from run_kf import lowpass,save
from pilot_gpu import metrics


def run(root,out):
    rows=[]
    ids=range(0,480,16)
    for n in (32,64):
        base=np.array([[lowpass(validation(root,i+h),n) for i in ids] for h in range(7)])
        for cells in (2.,3.):
            ref=base*grid(n)[-1]**((cells/2)**2-1.)
            methods=(("fast","line","balance","jh","visible","ngm6") if cells==2.
                     else ("ngm4","ngm6","fast","jh"))
            for k in ((2*n,n,3*n//4,n//2) if cells==2. else (2*n,n)):
                rng=np.random.default_rng(9721+n*10+int(cells)*1000+k)
                plans={m:Batch(n,m,len(ids),k,cells=cells) for m in methods}
                paths={m:[ref[0]] for m in methods}
                rates={m:[] for m in methods}
                for i in range(3):
                    for m in rng.permutation(methods):
                        y,o,t=plans[m].run(ref[0] if not i else None,2)
                        rates[m].append(t["device_s"])
                        paths[m].extend(y[1:])
                for m in methods:
                    sim=plans[m]
                    o=sim.obs.get()
                    sim.close()
                    alive=o[:,5]==0
                    one=dict(n=n,cells=int(cells),k=k,model=m,failed=int((~alive).sum()),
                             projects=int(o[:,7].sum()),min_factor=o[:,8].min(),
                             fft_units=work(m,n)*k,device_s=sum(rates[m]),
                             ratio_jh=np.median(np.array(rates[m])/rates["jh"]))
                    if alive.all():
                        one.update(metrics(np.array(paths[m]),ref))
                    rows.append(one)
                    print(n,cells,k,m,one["failed"],one["projects"],
                          *(round(one.get(f,999.),4) for f in ("device_s","ratio_jh",
                            "omega","log","pooled_log")),flush=True)
                keys=dict.fromkeys(k for r in rows for k in r)
                save(out,[{**keys,**r} for r in rows])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
