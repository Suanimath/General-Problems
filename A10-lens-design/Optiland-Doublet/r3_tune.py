"""Disjoint round 3 starts. The optimizer always sees the actual catalog samples."""
from r2_extended import extend
extend()
from base import G,load,save,measure,V,names,NC,evalcpu
from gpu import optimize,cp
import numpy as np
import time,sys


def read(paths):
    bank=[]
    for path in paths:
        with np.load('models/'+path+'.npz') as a:
            bank.append([a[k]for k in ('z','i','s')])
    return [np.concatenate(x) for x in zip(*bank)]


def partition(z,i,s,c,limit,extra=16):
    j=c.argsort()
    idx=[j[:limit]]
    v=V[i[:,0]]>V[i[:,1]]
    for typ in np.unique(s):
        for flag in [False,True]:
            a=j[(s[j]==typ)&(v[j]==flag)]
            if not len(a):continue
            idx.append(a[:extra])
            # Include different glass pairs even when many starts converge
            # on the same physical solution.
            _,k=np.unique(i[a],axis=0,return_index=True)
            idx.append(a[np.sort(k)[:extra]])
    j=np.unique(np.concatenate(idx))
    j=j[c[j].argsort()]
    return z[j],i[j],s[j],c[j]


def run(tag,paths,mode=0):
    T=time.monotonic()
    z,i,s=read(paths)
    if mode==1:
        # Include the rear and interface stops. Each trial is re-aimed.
        a=np.arange(len(z))
        z=np.tile(z,(3,1));i=np.tile(i,(3,1));s=np.r_[s,np.full_like(a,11),np.full_like(a,3)]
    print('GPU',cp.cuda.runtime.getDeviceProperties(0)['name'],'starts',len(z))
    eps=.000003
    schedules=[
       ([(12,.066,25),(8,.26,17)],2048,1488,86),
       ([(1,.94,26),(9,2.1,19)],896,456,36),
       ([(2,5.,30),(3,9.,19)],256,120,20)]
    for sta,(schedule,block,keep,extra) in enumerate(schedules):
        rows=[]
        for a in range(0,len(i),block):
            sl=slice(a,a+block)
            rows.append(optimize(z[sl],i[sl],s[sl],schedule,eps=eps,ret=True))
        z,c=[np.concatenate(q) for q in zip(*rows)]
        if sta==0:np.savez('models/'+tag+'_coarse.npz',z=z,i=i,s=s,c=c)
        z,i,s,c=partition(z,i,s,c,keep,extra)
        print('stage',sta,'best',c[0],'selected',len(z),'secs',round(time.monotonic()-T,2))
    np.savez('models/'+tag+'.npz',z=z,i=i,s=s,c=c)
    for j in [0,1,2]:
        r,v,_=measure(z[j],i[j],s[j],5,eps)
        print('slot',s[j],'gpu',c[j],'native',r,'viol',v,*[names[k]for k in i[j]])


if __name__=='__main__':run(sys.argv[1],sys.argv[3:],int(sys.argv[2]))

