"""Serial center-and-check solver for finalists or an unavailable GPU."""
from base import G,grid,names,save,measure,load
from endpoint_seeds import memory
import numpy as np
import ctypes as ct
from pathlib import Path
import time,sys

lib=ct.CDLL('./r2lm.so')
I,D,P=ct.c_int,ct.c_double,ct.c_void_p
lib.refine_all.argtypes=[I,P,P,P,P,I,I,I,D,D,D,P]
lib.refine_all.restype=None


def stage(z,i,s,k,steps,mu,eps=1.e-5,limit=1.e7):
    z=np.ascontiguousarray(z,dtype=np.float64).copy()
    g=np.ascontiguousarray(G[i],dtype=np.float64)
    s=np.ascontiguousarray(s,dtype=np.int32)
    nodes,it=grid(k)
    assert z.shape==(len(s),9) and g.shape==(len(s),2,3)
    assert len(nodes)<=72
    out=np.empty(len(s))
    lib.refine_all(len(s),z.ctypes.data,g.ctypes.data,s.ctypes.data,nodes.ctypes.data,
                   len(nodes),it,steps,mu,eps,limit,out.ctypes.data)
    return z,out


def run(src,dest,lo=0,hi=None):
    clock=time.monotonic()
    raw=np.load(Path('models')/(src+'.npz'))
    sl=slice(lo,hi)
    z,i,s=[raw[t][sl]for t in ('z','i','s')]
    for k,steps,mu,limit,nkeep in [(12,0,.06,1.e7,1536),(12,18,.074,140.,640),
                    (8,24,.31,70.,240),(1,25,.9,20.,88),(2,24,2.,8.,30),(3,24,7.,6.,12)]:
        z,c=stage(z,i,s,k,steps,mu,limit=limit)
        order=np.argsort(c)
        print('step',k,steps,len(z),np.quantile(c,[0.,.02,.2,.5]),'elapsed',
              round(time.monotonic()-clock,2))
        j=np.unique(np.r_[order[:nkeep],*[order[s[order]==slot][:nkeep//10] for slot in np.unique(s)]])
        j=j[np.argsort(c[j])]
        z,i,s,c=z[j],i[j],s[j],c[j]
    np.savez('models/'+dest+'.npz',z=z,i=i,s=s,c=c)
    for slot in np.unique(s):
        a=np.flatnonzero(s==slot)[0]
        print('slot',slot,'best',c[a],*[names[x]for x in i[a]])
    for a in range(min(3,len(s))):
        if c[a]<8.:
            save(dest+'_'+str(a),z[a],i[a],s[a],k=5,eps=1.e-5)
            print('native',a,measure(z[a],i[a],s[a],5,1.e-5)[:2],*[names[x]for x in i[a]])
    memory('native done')


if __name__=='__main__':
    run(*sys.argv[1:3],*map(int,sys.argv[3:]))
