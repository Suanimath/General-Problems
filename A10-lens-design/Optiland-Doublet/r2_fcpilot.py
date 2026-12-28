"""Small host parity check of the finite-colour parameterization."""
from r2_fcscan import allpairs,proposal,choose,physical,G
from base import measure
import numpy as np
import json,sys
from pathlib import Path


def pilot():
    rng=np.random.RandomState(2135)
    pairs=allpairs()
    data=[]
    for rev in (0,1):
        for pattern in (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,26,27,28,29):
            i=pairs[rng.randint(len(pairs),size=16000)]
            if rev:i=i[:,::-1]
            g=G[i]
            x=proposal(np,rng,rev,pattern,len(i))
            z,h=physical(np,g,x)
            ok,slot=choose(np,x,z,h,g,pattern)
            q=np.flatnonzero(ok)
            examples=[]
            for j in q[:8]:
                r,v,y=measure(z[j],i[j],slot[j],1,0.)
                if y[9]==0.:continue
                assert np.max(abs(y[:4]-h[j,:4]))<1.e-11
                assert abs(abs(y[10])-abs(h[j,8]))<1.e-7
                examples.append(r)
            print(rev,pattern,len(q),min(examples,default=-1))
            data.append([rev,pattern,len(q),len(examples)])
    Path("runs/r2_fcpilot.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=='__main__':pilot()
