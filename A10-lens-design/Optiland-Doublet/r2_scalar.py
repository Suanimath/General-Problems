"""Single-thread parity test and fallback of the Fermat candidate generator."""
from base import N,V,names
from project import allpairs
from r2_wave import terms,rms
from endpoint_seeds import memory
from pathlib import Path
import ctypes as ct
import numpy as np
import sys,time


def get(B,off,P,rng,style,forced,weights=None):
    cost=np.empty(B)
    slot=np.empty(B,dtype=np.int32)
    z=np.empty((B,9))
    h=np.empty((B,10))
    rnd=rng.random((B,6)) if weights is None else weights
    assert P.dtype==np.int32 and P.flags.c_contiguous
    def ptr(x):return x.ctypes.data
    lib.batch(ptr(spec),ptr(P),ptr(rnd),B,len(P),off,style,forced,
              ptr(z),ptr(slot),ptr(cost),ptr(h))
    valid=np.flatnonzero(slot>=0)
    sel=valid[np.argsort(cost[valid])[:384]]
    return z[sel],P[sel+off],slot[sel],cost[sel],h[sel],len(valid)


spec=np.column_stack((N,V))
lib=ct.CDLL('./r2cpu.so')
ptr=ct.c_void_p
lib.batch.argtypes=[ptr]*3+[ct.c_int]*2+[ct.c_longlong]+[ct.c_int]*2+[ptr]*4
lib.batch.restype=None


def run(name,rev,style,forced,repeat,seed):
    start=time.monotonic()
    pair=allpairs()
    if rev:pair=pair[:,::-1]
    pair=np.ascontiguousarray(pair,dtype=np.int32)
    rng=np.random.default_rng(seed)
    batches=[]
    print("scalar CPU","reverse",rev,"pairs",len(pair))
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
    print("Fermat C++/Python tests",len(errors),"max abs um",max(errors))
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
