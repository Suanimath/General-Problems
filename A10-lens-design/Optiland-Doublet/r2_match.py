"""Equal nonlinear optimization rounds for all three methods. No per-design early stop."""
from gpu import cp,optimize
from endpoint_seeds import memory
import numpy as np
import time

if __name__=="__main__":
    with np.load('models/r2holdout.npz') as q:
        Z,I,S=q['z'],q['i'],q['s']
    rows=[]
    start=time.monotonic()
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],'dtype',Z.dtype,'n',len(Z))
    for a in range(0,len(Z),768):
        ix=slice(a,a+768)
        z,i,s=Z[ix],I[ix],S[ix]
        x,c=optimize(z,i,s,[(8,.24,12)],eps=.00001,ret=True)
        y,v=optimize(x,i,s,[(1,.8,24),(2,3.,21)],eps=.00001,ret=True)
        rows.append((y,c,v))
        print("block",a,"median",np.median(c),np.median(v),"s",round(time.monotonic()-start,2))
        memory("matched")
    z,c,v=map(np.concatenate,zip(*rows))
    np.savez("models/r2matched.npz",z=z,short=c,long=v)
