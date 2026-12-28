"""GPU scan of the analytical achromat manifold. Each pass uses all 1,124,250 pairs."""
from base import N,V,names
from project import allpairs
from r2_wave import terms,rms
from duty import pace
from endpoint_seeds import memory
from pathlib import Path
import numpy as np
import cupy as cp
import sys,time
mod=cp.RawModule(code=Path("r2_gen.cu").read_text(),options=('--std=c++17',))
spec=cp.asarray(np.column_stack((N,V)))


def get(B,off,P,rng,style,forced):
    pace(cp)
    cost=cp.empty(B)
    slot=cp.empty(B,dtype=cp.int32)
    z=cp.empty((B,9))
    h=cp.empty((B,10))
    rnd=rng.random_sample((B,6))
    mod.get_function("generate")(((B+127)//128,),(128,),
        (spec,P,rnd,np.int32(B),np.int32(len(P)),np.int64(off),
         np.int32(style),np.int32(forced),z,slot,cost,h))
    valid=cp.flatnonzero(slot>=0)
    sel=valid[cp.argsort(cost[valid])[:384]]
    return z[sel].get(),P[sel+off].get(),slot[sel].get(),cost[sel].get(),h[sel].get(),len(valid)


def run(name,rev,style,forced,repeat,seed):
    start=time.monotonic()
    pair=allpairs()
    if rev:pair=pair[:,::-1]
    pair=cp.ascontiguousarray(cp.asarray(pair,dtype=cp.int32))
    rng=cp.random.RandomState(seed)
    batches=[]
    print("GPU",cp.cuda.runtime.getDeviceProperties(0)['name'],"reverse",rev,"pairs",len(pair))
    count=0
    for r in range(repeat):
        batch=[]
        for k in range(0,len(pair),131072):
            *row,valid=get(min(len(pair)-k,131072),k,pair,rng,(style if style>=0 else (-style//10)*10+r%6),forced)
            count+=valid
            if valid:batch.append(row)
        if batch:
            v=list(map(np.concatenate,zip(*batch)))
            rank=np.argsort(v[3])[:1024]
            batches.append([a[rank]for a in v])
            print("round",r,"best",v[3][rank[0]],"total_valid",count,
                  "elapsed",round(time.monotonic()-start,2))
        if r%4==0:memory(r)
    if not batches:
        print("no admissible first-order seeds")
        return
    z,i,s,c,h=map(np.concatenate,zip(*batches))
    errors=[]
    for j in range(0,len(z),max(1,len(z)//60)):
        S,P,T=terms(z[j],i[j],h[j,0])
        l=100.+z[j,8]
        errors.append(abs(np.linalg.norm(rms(S,l))-c[j]))
        if s[j]==4:
            a,b=h[j,5:7];f=z[j,7]
            check=((1.-f)*a*T[1]+f*b*T[2])/((1.-f)*a+f*b)
            assert abs(check-h[j,0])<1.e-7
    print("Fermat cpu/gpu tests",len(errors),"max abs um",max(errors))
    assert max(errors)<2.e-6
    print("selected",len(z),"out of",repeat*len(pair),"admissible",count)
    for slot in np.unique(s):
        J=np.flatnonzero(s==slot)
        k=J[c[J].argmin()]
        print("slot",slot,"num",len(J),"min",c[k],*[names[x]for x in i[k]],
              "t",np.round(z[k,3:6]*10,5),"P",h[k,4]-h[k,3])
    np.savez("models/"+name+".npz",z=z,i=i,s=s,c=c,h=h,total=repeat*len(pair),count=count)
    memory("done")


if __name__=='__main__':
    run(sys.argv[1],*map(int,sys.argv[2:]))
