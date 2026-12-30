"""Keep the two new structural comparisons independent of old GPU jobs.
The first 40 models are already sampled by r5_window. Restrict the
discrete-material follow-up to 40:108; reject exact previously tested
anchor/material records and incumbent glass tuples at any anchor.
"""
from r5_real import *
from r5_window import table
import q4_core as qc
def remaining(tag='r5_otherA',n=310):
    a,_=data('p4rawPost')
    old,_=data('p4gLeft')
    skip={tuple(qc.baseline(k)[1])for k in ['f4c','f4gAlt','f4n1']}
    cfg=np.column_stack([old['anchor'],np.zeros(len(old['I'])),old['rank'],old['I']])
    labels=[];T=[]
    for rows,names in [(cfg,['Gibbs']), (table('r5_static',108),['fixed','sparse','reverse',None,'ordinary']),
                       (table('r5_live',108),['reprice','ordered'])]:
        for j,name in enumerate(names):
            if name is None:continue
            p=rows[(rows[:,0]>=40)&(rows[:,1]==j)]
            q=[];density={};seen=set()
            for ix in np.argsort(p[:,2],kind='stable'):
                key=tuple(p[ix,3:].astype(int))
                k=int(p[ix,0])
                if key in skip or key in seen:continue
                seen.add(key)
                z=density.get(k,0);q.append((z,len(q),ix));density[k]=z+1
            T.append(p[[i for d,_,i in sorted(q)[:n]]]);labels.append(name)
    n=min(map(len,T));assert n>0
    rows=np.vstack([u[:n]for u in T])
    I=rows[:,3:].astype(int);ix=rows[:,0].astype(int)
    B=np.array([[0.,-8.,0.],[80.,0.,-80.],[675.,-2250.,1575.]])
    p=(qc.G[I]@B.T).reshape(len(I),18)-a['v'][ix,25:]
    d=np.einsum('ijk,ik->ij',a['N'][ix],np.column_stack([p,np.ones(len(p))]))
    travel=np.linalg.norm(d*qc.metric[qc.geoid],axis=1)
    prior=a['x'][ix].copy();prior[:,25:]=qc.h[I].reshape(len(I),18)
    x=prior.copy();x[:,qc.geoid]+=d*np.minimum(1.,1.8/np.maximum(1.e-10,travel))[:,None]
    Q=dict(x=x,I=I,anchor=ix,arm=np.repeat(np.arange(len(T)),n),names=labels,prior=prior,
            travel=travel,src='p4rawPost',cost=rows[:,2])
    check_input(Q)
    path=Path('models/'+tag+'.npz')
    if not path.exists():atomic(path,**Q)
    else:
        old,_=data(tag)
        for k in Q:assert np.array_equal(old[k],Q[k])
    print(tag,n,len(np.unique(I,axis=0)),np.unique(ix).size,flush=True)

panels=['r5_aware','r5_bendA','r5_otherA']
tags=['r5_spectrumG','r5_pairG','r5_otherG']
def test():
    remaining()
    d=qc.read('models/f4n1.json');F=CPU(d,5)
    report=[]
    for src,tag in zip(panels,tags):
        a,h=data(src);check_input(a)
        y=np.array([int(F(x,1,4)is not None)for x in a['x']])
        ok=np.bincount(a['arm'],weights=y).astype(int)
        count=np.bincount(a['arm'])
        assert count.min()==count.max() and ok.min()>=24
        n=min(112,int(ok.min()*.36))
        report.append(dict(src=src,tag=tag,sha256=h,valid=ok.tolist(),size=count.tolist(),left=n,right=min(n,34)))
        print(src,count,ok,n,flush=True)
    qc.save('runs/r5_union.json',report)
def launch():
    for row in qc.read('runs/r5_union.json'):
        assert data(row['src'])[1]==row['sha256']
        p=Path('runs/'+row['tag']+'.json')
        if p.exists():
            assert qc.read(p)['hash']==row['sha256']
            continue
        run(row['src'],row['tag'],str(row['left']),str(row['right']),'joint','f4n1')
if __name__=='__main__':globals()[sys.argv[1]]()
