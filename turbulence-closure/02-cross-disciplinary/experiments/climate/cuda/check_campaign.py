"""Small validation-only check of all solver types, including hidden histories."""
from dataclasses import replace
from pathlib import Path
import argparse
import tempfile
import numpy as np
from campaign import (case,schedule,make,block,save_state,
                      restore,compile_modules,save)
from development import validation
from run_kf import lowpass,grid


def validate(root,out):
    compile_modules()
    rows=[]
    with tempfile.TemporaryDirectory() as scratch:
        cache=Path(scratch)
        for key in ("steady64","stress64","wide32"):
            c=replace(case(key),block=1)
            x=np.array([lowpass(validation(root,i),c.n) for i in (250,0)])
            x*=grid(c.n)[-1]**((c.cells/2)**2-1.)
            for tag,j in schedule(c).items():
                # A fresh solver restores precisely the required state.
                p,_=make(c,j,len(x))
                start,o,_=block(p,x,c,j)
                sha=save_state(p,cache,tag,1)
                y,a,_=block(p,None,c,j)
                p.close()
                q,_=make(c,j,len(x))
                restore(q,cache,tag,c,1,sha)
                z,b,_=block(q,None,c,j)
                q.close()
                d=np.linalg.norm(start[0]-x)/np.linalg.norm(x)
                if (d>1.e-14 or not np.array_equal(y,z) or
                        not np.array_equal(y[0],start[-1]) or
                        not np.array_equal(a[:,:11],b[:,:11]) or
                        not np.isfinite(z).all()):
                    raise ValueError((key,tag,"restart or projection"))
                rows.append(dict(key=key,tag=tag,start=d,restart=True,member_failures=int(
                           (b[:,5]>0).sum())))
                print(key,tag,d,rows[-1]["member_failures"],flush=True)
    save(out,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    validate(**vars(p.parse_args()))
