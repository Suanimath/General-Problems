"""Matched starts for the aperture, field, spectral and pupil continuation study."""
from r2_closure import G,N,V,measure,load,paraxial,physical,names
from r2_fcscan import choose,probe
from gpu import cp
from duty import pace
from endpoint_seeds import memory
import time,sys
import numpy as np


def basis(limit=126):
    bank=[];seen=set()
    def add(z,i,s):
        key=tuple(i)
        if s!=10 or V[i[0]]>=V[i[1]]or key in seen:return
        r,viol,state=measure(z,i,s,3,0.)
        if r>1.80 or viol>1.e-5:return
        seen.add(key)
        bank.append((r,z,i,state))
    for tag in ['plane','r2finite','r2fit180','r2fit200']+['r2flint%02d'%j for j in range(5)]+['r2pair%02d'%j for j in range(1,6)]:add(*load(tag))
    for tag in ('r2condfit','r2latentfit','r2ch','r2fcfit','r2ron0','r2orb0','r2po0'):
        with np.load('models/'+tag+'.npz')as q:
            for z,i,s in zip(q['z'],q['i'],q['s']):add(z,i,s)
    bank=sorted(bank,key=lambda u:u[0])[:limit]
    R,Z,I,states=map(np.stack,zip(*bank))
    T,g,u=states[:,4:7].T
    a,p,b,A,F=paraxial(np,G[I],T,u,g,states[:,:4])
    B=A/F
    X=np.stack((a[:,1],p[:,1]*T,g/T,u/T,F[:,0]/F[:,2]-1.,B[:,0]/B[:,2]-1.),1)
    assert np.all((X[:,0]>0.)&(X[:,1]<0.))
    print('physical anchor count',len(R),"native rms range",R.min(),R.max())
    return X,I,R


def draw(rng,X,H,style,B):
    a=cp.arange(B,dtype=cp.int64)%len(X)
    if style%4==0:a=a%min(12,len(X))
    if style%4==1:a=a%min(32,len(X))
    index=rng.randint(0,len(X),size=B)
    transfer=style in (3,5,7)
    ref=index if transfer else a
    x=X[ref].copy()
    S=[.035,.12,.29,.23,.47,.5,.93,.82][style]
    delta=cp.clip(rng.standard_normal((B,6)),-2.2,2.2)*S
    # Scale marginal height, power, gap, thickness, lateral and axial colour separately.
    x[:,0]=1.-(1.-x[:,0])*cp.exp(.54*delta[:,0])
    x[:,1]*=cp.exp(.55*delta[:,1])
    x[:,2]*=cp.exp(1.95*delta[:,2])
    x[:,3]*=cp.exp(.78*delta[:,3])
    x[:,4]+=delta[:,4]*.00045
    x[:,5]+=delta[:,5]*.00016-delta[:,4]*.00045
    if style==6:
        x[:,4:]=0.
    i=H[a]
    g=cp.asarray(G)[i]
    z,h=physical(cp,g,x)
    keep,s=choose(cp,x,z,h,g,0)
    keep&=(s==10)&(z[:,4]>=0.)
    ix=cp.flatnonzero(keep)
    v=cp.empty(len(ix))
    for start in range(0,len(ix),8192):
        pace(cp)
        sl=slice(start,start+8192)
        j=ix[sl];q=cp.ascontiguousarray(z[j])
        v[sl]=probe(q,cp.ascontiguousarray(g[j]),s[j])
        z[j]=q
    j=cp.flatnonzero(v<120.)
    if len(j)==0:return None
    o=j[cp.argsort(v[j])]
    ids=ix[o]
    return z[ids].get(),i[ids].get(),v[o].get(),a[ids].get(),ref[ids].get(),len(ix)


def study(tag,seed,per):
    X,I,R=basis()
    x=cp.asarray(X);g=cp.asarray(I);rng=cp.random.RandomState(seed)
    t=time.monotonic();B=65536
    trace=[];counts=[]
    for style in range(8):
        admitted=0;kept=0
        for q in range(8):
            pace(cp)
            data=draw(rng,x,g,style,B)
            if data is None:continue
            z,i,v,origin,ref,quantity=data
            admitted+=quantity
            # Avoid a large bank of repeated local minima for one pair.
            chosen=np.full(len(origin),False);num=np.zeros(len(X),dtype=int)
            cap=max(8,int(np.ceil(per/min(12,len(X))))+4)
            for k,p in enumerate(origin):
                if num[p]>=cap:continue
                chosen[k]=True;num[p]+=1
                if num.sum()==per:break
            idx=np.flatnonzero(chosen)
            kept+=len(idx)
            trace.append([z[idx],i[idx],v[idx],origin[idx],ref[idx],np.full(len(idx),style)])
        counts.append((style,B*8,admitted,kept))
        print(style,"admitted",admitted,"kept",kept,"sec",round(time.monotonic()-t,2))
    z,i,c,a,b,method=map(np.concatenate,zip(*trace))
    order=np.random.default_rng(seed).permutation(len(z))
    np.savez("models/"+tag+".npz",z=z[order],i=i[order],s=np.full(len(z),10),c=c[order],
       anchor=a[order],source=b[order],style=method[order],counts=np.array(counts),
       fixed_x=X,fixed_i=I,fixed_r=R)
    print('seeds',len(z),'minimum',c.min(),'maximum',c.max())
    memory("seeded")


if __name__=="__main__":study(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
