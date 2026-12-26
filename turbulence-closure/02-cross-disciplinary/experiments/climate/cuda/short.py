"""GPU forecast with one initial frame per case, no future observations."""
import argparse
from pathlib import Path
from time import perf_counter
import numpy as np
from batch import work,functions,H
from device_io import KD,publish,manifest,inputs,build,diagnostics
from run_kf import open_record,array_id,save,SEED,ORIGINS,digest
from short_protocol import BLOCKS,schedule,sequence,key


def run(root,out,cache):
    x,sha=open_record(root)
    t0=perf_counter()
    functions()
    info=manifest(out,cache,sha,[Path(__file__),KD/"short_protocol.py",KD/"PLAN.md",
                  KD/"GPU.md"],dict(seed=SEED,blocks=BLOCKS,origins=ORIGINS,
                  initial_load_s=perf_counter()-t0))
    print(info["machine"],flush=True)
    tracks=[]
    times=[]
    setup=[]
    for n,k in BLOCKS:
        methods,indices,nf=schedule(n,k)
        plans={}
        for m in methods:
            p,s=build(n=n,model=m,batch=len(indices),k=k)
            plans[m]=p
            setup.append(dict(n=n,steps=k,model=m,batch=len(indices),**s))
        save(out/"short_setup.csv",setup)
        for j,origin in enumerate(ORIGINS):
            w,hashes,t_read=inputs(x,indices,origin,n)
            initial=array_id(w)
            data={m:[] for m in methods}
            monitors={}
            for t in range(nf):
                for pos,m in enumerate(sequence(n,k,j,t)):
                    y,o,r=plans[m].run(w if t==0 else None,1)
                    if t and not np.array_equal(data[m][-1],y[0]):
                        raise ValueError("continuation failed")
                    if not t:
                        if np.linalg.norm(y[0]-w)>1.e-14*np.linalg.norm(w):
                            raise ValueError("wrong starting state")
                        data[m].append(w)
                    data[m].append(y[1])
                    monitors[m]=o
                    times.append(dict(n=n,steps=k,origin=origin,t=t+1,slot=pos,model=m,
                                 batch=len(indices),dt=H/k,fft_units=work(m,n)*k*len(indices),
                                 input_s=t_read if not t else 0.,**r))
                print(n,k,origin,t+1,"of",nf,flush=True)
            if array_id(w)!=initial:
                raise RuntimeError("initial state changed")
            for m in methods:
                pred=np.stack(data[m],axis=1)
                tag=key(n,k,origin,m)
                np.save(cache/f"{tag}.npy",pred,allow_pickle=False)
                for p,i in enumerate(indices):
                    stats=diagnostics(monitors[m][p],k*nf)
                    tracks.append(dict(n=n,steps=k,origin=origin,model=m,trajectory=i,frames=nf,
                        raw=hashes[p][0],input=hashes[p][1],pred=array_id(pred[p]),**stats))
            save(out/"short_tracks.csv",tracks)
            save(out/"short_times.csv",times)
        for p in plans.values():
            p.close()
    files=("run.json","short_setup.csv","short_tracks.csv","short_times.csv")
    publish(out/"predictions.json",{k:digest(out/k) for k in files})
    print("sealed",len(tracks),"failures",sum(r["failed_step"]>0 for r in tracks),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("root","out","cache"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
