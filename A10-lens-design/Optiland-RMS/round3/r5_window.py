"""Frozen first 40 models available in both catalog searches.
Select equal quotas without the incumbent configurations. The prior
independent Gibbs table uses the same models and the same shape map.
The CPU-side proposal stage is separate from the CUDA reranking budget.
"""
import os, sys, json, hashlib
from pathlib import Path
import numpy as np
from q4_core import G,h,catalogue,baseline,geoid,metric,save
def table(tag,count):
    parts=[];root=Path('runs/'+tag+'_parts')
    for j in range(count):
        with np.load(root/('part%04d.npz'%j))as z:
            y=z['rows']
        assert np.all(y[:,0]==j)
        parts.append(y)
    return np.vstack(parts)
def pack(tag='r5_frontA',size=320,count=40):
    from r5_real import check_input
    src='p4rawPost'
    a=dict(np.load('models/'+src+'.npz'))
    old=dict(np.load('models/p4gLeft.npz'))
    assert str(old['src'])==src
    cfg=np.column_stack([old['anchor'],np.zeros(len(old['I'])),old['rank'],old['I']])
    sets=[(cfg[cfg[:,0]<count],['Gibbs']),(table('r5_static',count),['fixed','sparse','reverse',None,'ordinary']),
          (table('r5_live',count),['reprice','ordered'])]
    out=[];labels=[];counts=[]
    skip={tuple(baseline(key)[1])for key in ('f4n1','f4c','f4gAlt')}
    for T,names in sets:
        for mode,name in enumerate(names):
            if not name:continue
            cand=T[T[:,1]==mode];seen=set();choices=[];density={}
            for j in np.argsort(cand[:,2],kind='stable'):
                key=tuple(cand[j,3:].astype(int))
                if key in seen or key in skip:continue
                k=int(cand[j,0]);seen.add(key)
                d=density.get(k,0);density[k]=d+1
                choices.append((d,len(choices),j))
            if len(choices)==0:raise ValueError(name)
            rows=cand[[j for d,i,j in sorted(choices)[:size]]]
            out.append(rows);labels.append(name);counts.append(len(choices))
    n=min(map(len,out))
    rows=np.vstack([p[:n]for p in out]);k=rows[:,0].astype(int)
    I=rows[:,3:].astype(int)
    B=np.array([[0.,-8.,0.],[80.,0.,-80.],[675.,-2250.,1575.]])
    q=(G[I]@B.T).reshape(len(I),18)-a['v'][k,25:]
    dx=np.einsum('ijk,ik->ij',a['N'][k],np.column_stack([q,np.ones(len(k))]))
    travel=np.linalg.norm(dx*metric[geoid],axis=1)
    x=a['x'][k].copy();x[:,25:]=h[I].reshape(len(k),18)
    prev=x.copy()
    x[:,geoid]+=dx*np.minimum(1.,1.8/np.maximum(travel,1.e-10))[:,None]
    block=dict(names=labels,I=I,anchor=k,x=x,prior=prev,arm=np.repeat(np.arange(len(out)),n),
        cost=rows[:,2],travel=travel,src=src)
    check_input(block)
    assert n>=50 and np.isfinite(x).all()
    file=Path('models/'+tag+'.npz')
    if file.exists():
        with np.load(file)as u:
            for j,v in block.items():assert np.array_equal(u[j],v)
    else:np.savez_compressed(file,**block)
    info=dict(src=src,name=tag,labels=labels,models=count,available=counts,n=n,distinct=len(np.unique(I,axis=0)),
        hash=hashlib.sha256(file.read_bytes()).hexdigest())
    save('runs/'+tag+'.json',info)
    print(info,flush=True)
    return n
def launch(src='r5_frontA',tag='r5_frontG'):
    assert os.environ.get('DEVICE_RMS')=='gpu'
    from r5_real import run
    n=pack(src)
    run(src,tag,str(min(n//2,95)),str(min(n//3,32)))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
