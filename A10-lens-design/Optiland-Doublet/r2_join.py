"""Check complete reverse-order coverage, the extension and dense-pupil finalists."""
from pathlib import Path
import json
import numpy as np
from r2_extended import extend
extra=extend()
from base import N,V,save,measure,names
from project import allpairs
from finish import solve,refine


def scan():
    P=allpairs()
    mask=np.any(np.isin(P,extra),axis=1)
    base=P[~mask];added=P[mask]
    assert len(P)==1125750 and len(base)==1124250 and len(added)==1500
    records=[];starts=[]
    for j in range(4):
        tag='r2atlas1_'+('extra' if j==3 else str(j))
        verify=added[:,::-1]if j==3 else base[j::3,::-1]
        with np.load("models/"+tag+"_coarse.npz") as q:
            assert np.array_equal(q["pair"],verify)
            assert q["steps"]==16 and q["actual_count"]==len(verify)
            assert tuple(q["anchors"])==('r2orb1_0','r2ron1_0')
            c=q['proxy']
            assert np.isfinite(c).all()
            classes=np.bincount(q["seed"],minlength=2)
            records.append(dict(tag=tag,count=len(c),coarse_min=float(np.min(c)),
                    steps=int(q['steps']),n_below_2=int(np.sum(c<2.)),source=classes.tolist()))
        with np.load("models/"+tag+".npz") as q:
            arr=[q[k]for k in ['z','i','s','c']]
            assert np.all(arr[2]==10)
            starts.append(arr)
            print(tag,len(c),arr[3][0],*[names[k]for k in arr[1][0]])
    with np.load('models/r2silicafit_coarse.npz')as src:
        rows=src['i'];slots=src['s']
        u=np.unique(rows,axis=0)
        assert len(rows)==10500 and len(u)==3000
        assert np.array_equal(u,np.unique(np.r_[added,added[:,::-1]],axis=0))
        assert np.all(np.any(np.isin(rows,extra),axis=1))
    assert sum(v['count']for v in records)==len(P)
    x,i,s,c=map(np.concatenate,zip(*starts))
    assert np.all(V[i[:,0]]>V[i[:,1]])
    assert len(np.unique(i,axis=0))==len(i)
    summary=dict(high_abbe_first=len(P),slot=10,all_rows_verified=True,
                 extra_coverage_both_orders=3000,extra_starts=10500,
                 finalists=len(c),shards=records)
    np.savez("models/r2atlasfinal.npz",z=x,i=i,s=s,c=c)
    eps=1.e-6
    best=None
    for k in np.argsort(c)[:8]:
        u=solve(x[k],i[k],10,eps=eps,full=False)
        u=refine(u,i[k],10,3,eps,nit=36)
        score,v,_=measure(u,i[k],10,4,eps)
        print("reverse",score,v,*[names[t]for t in i[k]])
        if v<1.e-8 and(best is None or score<best[0]):
            best=(score,k,u)
    val,k,u=best
    u=refine(u,i[k],10,4,eps,nit=30)
    r,v,_=measure(u,i[k],10,5,eps)
    assert v<1.e-8 and u[0]>0.
    save("r2reverse",u,i[k],10,k=5,eps=eps)
    summary['r2reverse']=dict(first=names[i[k,0]],second=names[i[k,1]],native_rms=r)
    Path('runs/r2_ordered.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':scan()
