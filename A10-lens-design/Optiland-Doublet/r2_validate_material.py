"""Paired, deterministic material checks excluded from each anchor's model-selected list."""
import numpy as np
from r2_curvature import hessian, SG, SM, spectral, schur, allpairs, transport, N,V,names
from base import measure
from pathlib import Path
import json
import time
import sys


def codes(q):return q[:,0].astype(np.int64)*100000+q[:,1]


def assemble(count):
    seeds=np.random.default_rng(2761881)
    raw=allpairs()
    with np.load("models/r2schur.npz") as q:
        search=q["i"];tags=q["source"]
    archive=[]
    excluded=set()
    for tag in ('plane','r2orb0_0','r2orb1_0','alt11'):
        z,i,s,h,C,g,H,R=hessian(tag)
        rev=V[i[0]]>V[i[1]]
        pairs=raw[:,::-1]if rev else raw
        # Neighborhood selection is geometry-blind and does not use a score,
        # Hessian or any old material-response fit.
        distance=np.zeros(len(raw))
        for start in range(0,len(raw),32768):
            sl=slice(start,start+32768)
            q=(spectral(pairs[sl])-h)/SM
            distance[sl]=np.sum(q*q,axis=1)
        order=np.argpartition(distance,32768)[:32768]
        order=order[np.argsort(distance[order])]
        pool=pairs[order]
        omit=set(codes(search[tags==tag]))|excluded|set(codes(i[None]))
        use=np.array([j for j,code in enumerate(codes(pool)) if code not in omit])
        chosen=seeds.choice(use,size=count,replace=False)
        ii=pool[chosen].copy()
        excluded.update(codes(ii))
        d=(spectral(ii)-h)/SM
        trials=[]
        for method in range(3):
            x=np.tile(z,(count,1))
            if method>0:
                M,a,U,_=schur(H if method==1 else H+R,g)
                pred=C+2.*(d@a)+np.sum((d@M)*d,axis=1)
                x[:,:7]+=(d@U.T)*SG
            else:pred=np.full(len(x),C)
            x=transport(x,N[ii],N[i])
            trials.append((x,ii,np.full(count,s),np.full(count,tag),pred,np.full(count,method)))
        archive+=trials
        print(tag,'pool',len(use),'selected',count,'distance2',np.quantile((d*d).sum(1),[0,.5,1.]))
    z,i,s,anchor,pred,method=map(np.concatenate,zip(*archive))
    np.savez('models/r2holdout.npz',z=z,i=i,s=s,anchor=anchor,pred=pred,method=method)


def summarize():
    with np.load('models/r2holdout.npz')as src:
        tags=src['anchor'];k=src['method'];pred=src['pred'];I=src['i'];S=src['s']
    with np.load('models/r2matched.npz')as src:
        Z=src['z'];short=src['short'];long=src['long']
    records=[]
    for tag in np.unique(tags):
        ix=np.where(tags==tag)[0].reshape(3,-1)
        assert np.all(I[ix]==I[ix[0]]) and np.all(k[ix]==np.arange(3)[:,None])
        # Use the neutral retuning as reference, independent of both predictors.
        neutral=ix[0]
        actual=[];viol=[]
        for j in neutral:
            u,v,_=measure(Z[j],I[j],S[j],3,0.)
            actual.append(u*u);viol.append(v)
        actual=np.array(actual);viol=np.array(viol)
        valid=np.isfinite(actual)&(actual<9.)&(viol<1.e-6)
        finite=np.isfinite(actual)&(actual<9.)
        def accuracy(label,mask):
            if np.sum(mask)==0:return dict(label=label,size=0)
            y=actual[mask];p=pred[ix[1:,mask]]
            loss=np.abs(p-y)
            def top(j,t):
                rank=np.argsort(p[j])[:t]
                return float(np.sqrt(np.min(y[rank])))
            return dict(label=label,size=int(mask.sum()),
               median_error_um2=np.median(loss,axis=1).tolist(),
               fraction_second_order_better=float(np.mean(loss[1]<loss[0])),
               lowest_rms_um=float(np.sqrt(y.min())),
               top8_best_um=[top(j,8) for j in range(2)])
        def optimization(score):
            X=score[ix]
            return dict(n_under_3um=np.sum(X<3.,axis=1).tolist(),
                        median_um=np.median(X,axis=1).tolist(),
                        q10_um=np.quantile(X,.1,axis=1).tolist(),
                        fraction_second_order_better=float(np.mean(X[2]<X[1])))
        r=dict(anchor=tag,n=len(neutral),prediction=[accuracy("native_violation_lt_1e-6",valid),
                    accuracy("finite_under_3um",finite)],
               short=optimization(short),long=optimization(long))
        records.append(r);print(r)
    doc=dict(errors_order=["Gauss-Newton","full Hessian"],
             optimization_order=["transport only","Gauss-Newton","full Hessian"],by_anchor=records)
    Path("runs/r2_holdout.json").write_text(json.dumps(doc,indent=2)+"\n")


if __name__=='__main__':
    if sys.argv[1]=='check':summarize()
    else:assemble(int(sys.argv[1]))
