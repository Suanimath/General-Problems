"""Prespecified broad-start tests after degeneracy of local continuation."""
from r2_materialbound import REF,IREF,G,GREF,THICK,mechanical,prelim,sorted_glass,box,Q,bracket,content
from base import names,load,V
import numpy as np
import sys,time


def save(tag,z,i,style,counts):
    x=np.random.default_rng(329764).permutation(len(z))
    print(tag,'shapes',len(z),'pairs',len(np.unique(i,axis=0)),
          'low V first',int((V[i[:,0]]<V[i[:,1]]).sum()),'per source',np.bincount(style))
    np.savez("models/"+tag+".npz",z=z[x],i=i[x],s=np.full(len(z),10),style=style[x],counts=counts)


def diverse(tag):
    sources=['r2frozen','r2pg0','r2pg1','r2cg0','r2cg1','r2real0','r2real1']
    data=[];counts=[]
    for u,src in enumerate(sources):
        with np.load("models/"+src+".npz")as q:
            use=(q['s']==10)&np.isfinite(q['c'])
            print(src,len(use),int(use.sum()))
            data.append((q['z'][use],q['i'][use],np.full(use.sum(),u)))
            counts.append([u,len(use),int(use.sum()),int(use.sum())])
    z,i,style=map(np.concatenate,zip(*data))
    assert np.isfinite(z).all()
    save(tag,z,i,style,counts)


def compensated(tag):
    labels,_=sorted_glass()
    i,stats=prelim(labels,bracket(Q(1,100000)),True)
    c,t=mechanical(box(G[i[:,0],1]),box(G[i[:,1],1]),bracket(Q(0)),True)
    old=load('r2edge')[0]
    z=np.broadcast_to(old,(len(i),9)).copy()
    z[:,:3]=np.column_stack([content(u)for u in c[:3]])*100.
    for j in range(3):z[:,3+j]=content(t[j])*.1
    assert np.max(abs(z[(i==IREF).all(1)]-old))<2.e-12
    scale=100.999/(100.+old[8])
    z[:,:3]/=scale;z[:,3:7]*=scale;z[:,8]=.999
    kind=((i[:,0]==IREF[0]).astype(int)+2*(i[:,1]==IREF[1]).astype(int))
    save(tag,z,i,kind,[[0,stats['raw'],stats['fc_pass'],len(i)]])


def evaluate(prefix,modes):
    from r2_balcheck import analyze
    analyze(modes,source=prefix,prefix=prefix)


def follow(prefix,modes):
    from r2_tensor import execute
    t=time.monotonic()
    for mode in modes:
        execute(prefix,prefix+mode,mode)
        print('completed',mode,'seconds',time.monotonic()-t)


if __name__=='__main__':
    route,prefix=sys.argv[1:3]
    if route=='diverse':diverse(prefix)
    elif route=='preserve':compensated(prefix)
    elif route=='analyze':evaluate(prefix,sys.argv[3:])
    else:
        assert route=='gpu'
        follow(prefix,sys.argv[3:])
