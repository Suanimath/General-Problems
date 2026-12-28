"""Refine stratified candidates on actual polychromatic rays, FP64 only."""
from first import optimize,show,cp
from base import names,measure
from endpoint_seeds import memory
from pathlib import Path
import numpy as np
import time,sys


def refine(src,out,lo=0,hi=None):
    q=np.load(Path('models')/(src+'.npz'))
    section=slice(lo,hi)
    z,i,s=[q[v][section]for v in ('z','i','s')]
    print('GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],'seeds',len(s))
    clock=time.monotonic()
    def process(z,i,s,stages,B):
        val=[]
        for a in range(0,len(z),B):
            m=slice(a,a+B)
            x,c=optimize(z[m],i[m],s[m],stages,eps=.00005,ret=True)
            val.append((x,c))
            if a%(B*3)==0:
                print('block',a,'proxy um',np.round(np.nanquantile(c,[0.,.01,.1,.5]),7),
                      'elapsed',round(time.monotonic()-clock,2))
                memory('block')
        return list(map(np.concatenate,zip(*val)))
    def keep(z,i,s,c,top,pergroup):
        bands=np.where(z[:,3:6].sum(1)>22.,2,np.where(z[:,3:6].sum(1)<8.,1,0))
        groups=bands*100+s
        k=np.argsort(c)
        j=np.unique(np.r_[k[:top],*[k[groups[k]==t][:pergroup] for t in np.unique(groups)]])
        return z[j],i[j],s[j]
    z,c=process(z,i,s,[(12,.055,22),(8,.28,22)],2048)
    if 'source' in q:
        np.savez("models/"+out+"_coarse.npz",z=z,i=i,s=s,c=c,source=q["source"][section])
    z,i,s=keep(z,i,s,c,576,38)
    z,c=process(z,i,s,[(1,.70,33),(9,1.9,20)],768)
    z,i,s=keep(z,i,s,c,168,9)
    z,c=process(z,i,s,[(2,4.,22),(3,7.,20)],192)
    for k in np.unique(s):
        j=np.flatnonzero(s==k)
        a=j[c[j].argmin()]
        print('slot',k,'best',c[a],*[names[x]for x in i[a]],np.round(z[a,3:6]*10.,5))
    show(z,i,s,c,out,n=2,keep=len(s),eps=.00005)
    memory('done')
    print('tested',src,'elapsed',time.monotonic()-clock)


if __name__=='__main__':
    refine(*sys.argv[1:3],*map(int,sys.argv[3:]))
