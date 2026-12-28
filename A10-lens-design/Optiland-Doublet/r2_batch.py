"""Build branches of the exact-Petzval initializers using the GPU."""
import sys
import r2_seeds as producer
from endpoint_seeds import memory
from pathlib import Path
import numpy as np


def run(tag, rev, repeats, seed):
    groups=[]
    for branch in range(1,6):
        fname=tag+"p"+str(branch)
        producer.run(fname,rev,-10*branch,0,repeats,seed+branch)
        if not Path('models/'+fname+'.npz').exists():
            continue
        with np.load('models/'+fname+'.npz') as src:
            Z,I,S,C,H=[src[k] for k in ('z','i','s','c','h')]
        P=H[:,4]-H[:,3]
        print("branch",branch,"median P",np.median(P),"range",P.min(),P.max())
        if branch==1: assert max(abs(P))<1.e-8
        if branch==4: assert max(abs(P-.007777844818487194))<1.e-8
        rank=np.argsort(C)
        q=np.unique(np.r_[rank[:1260],*[rank[S[rank]==j][:122] for j in np.unique(S)]])
        groups.append((Z[q],I[q],S[q],C[q],H[q],np.full(len(q),branch)))
        memory("group")
    z,i,s,c,h,t=map(np.concatenate,zip(*groups))
    np.savez("models/"+tag+".npz",z=z,i=i,s=s,c=c,h=h,source=t)
    print("overall",len(c),"P best",np.min(c))


if __name__=="__main__":
    run(sys.argv[1],*map(int,sys.argv[2:]))
