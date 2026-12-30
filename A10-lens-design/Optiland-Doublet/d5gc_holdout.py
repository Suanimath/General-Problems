"""Frozen diagnosis of doublet proposals on the selected r3fit90 archive.

No post-optimization label is used to fit a ranking rule. The archive
reflects prior selection and has correlated repeated materials. The observed
rank correlations and regrets are descriptive, not held-out SOTA claims.
"""
import sys,time,json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from r2_extended import extend
extend()
from base import G,V,unique,names
from d5gc_chart import key_data
import d5gc_meter as mt
from d5gc_proposals import pools
import d5gc_block as joint
import d5gc_crossmap as cross
import d5gc_tensor as tensor
from d5gc_buch import contrast,gc_prediction,scalar_modes,reference574
from d5gc_thin import profile
from d5gc_source import digest
from d5gc_expert import simple

def archive():
    file=Path('runs/d5gc_split.json')
    source=json.loads(file.read_bytes())
    by={}
    for a in source['entries']:
        k=a['key']
        if not k.startswith('r3fit90'):continue
        assert digest(Path('models/'+k+'.report.json').read_bytes())==a['digest']
        ids=tuple(names.index(x)for x in a['ids'])
        # Map an exact spectral duplicate to the same representative.
        pair=tuple(int(unique[np.flatnonzero(np.all(G[unique]==G[h],1))[0]])for h in ids)
        if pair not in by or a['locked']<by[pair]['locked']:by[pair]=a
    return digest(file.read_bytes()),by
def weights(P,seed,n=512):
    rng=np.random.default_rng(seed)
    # Independent front and rear material weights. This is a sensitivity
    # check on observed ranks, not a sampling-distribution theorem.
    w=np.ones((n,len(P)))
    for seq in P.T:
        rows,idx=np.unique(seq,return_inverse=True)
        w*=rng.exponential(size=(n,len(rows)))[:,idx]
    return np.vstack([np.ones(len(P))/len(P),w/w.sum(1)[:,None]])
def cor(a,b,w):
    u=rankdata(a).astype(float);v=rankdata(b).astype(float)
    p=u[None]-(w@u)[:,None];q=v[None]-(w@v)[:,None]
    return np.sum(w*p*q,1)/np.sqrt(np.sum(w*p*p,1)*np.sum(w*q*q,1))
def summarize(P,y,predict,seed):
    W=weights(P,seed)
    m=sorted(range(len(y)),key=lambda i:y[i])
    output={}
    for mode,values in predict.items():
        ord=np.argsort(values,kind='stable')
        ranks=np.empty(len(y),int);ranks[ord]=np.arange(1,len(y)+1)
        r=cor(values,y,W)
        output[mode]=dict(spearman=r[0],reweight_iqr=np.quantile(r[1:],[.25,.5,.75]).tolist(),
               top_rank=int(ranks[m[0]]),ranks_of_top5=ranks[m[:5]].tolist(),
               best_in_prefix={str(n):float(np.min(y[ord[:n]]))for n in [1,3,5,10]})
    return output
def replay(t,P,groups,mixed):
    r=cross.prepare(t,groups,mixed=mixed,rank=16)
    def ix(j):
        d={int(k):q for q,k in enumerate(r['ids'][j])}
        return np.array([d.get(k,-1)for k in P[:,j]])
    I,J=ix(0),ix(1);valid=(I>=0)&(J>=0)
    probes=np.zeros(len(P),bool)
    if mixed:
        probes=np.isin(I,cross.samples(r['A']))&np.isin(J,cross.samples(r['B']))
    val=np.full(len(P),np.nan)
    value,_=cross.recover(r,I[valid],J[valid])
    val[valid]=value
    return val,probes,r['details']
def study(key,idx,source,seed):
    t=key_data(key);t['key']=key
    groups=pools(unique,t['i'],seed,0)
    P=np.array([k for k in source if k!=tuple(t['i']) and k[0] in groups[0]and k[1] in groups[1]])
    y=np.array([source[tuple(k)]['locked']for k in P])
    x,_,X=replay(t,P,groups,False)
    xx,probes,XX=replay(t,P,groups,True)
    t,rays=joint.load_frame(t)
    score={
      'trad':scalar_modes(P,'trad'),
      'angle574':scalar_modes(P,'angle574',reference574()),
      'buch_thick':contrast(t,P),
      'axis_with_lateral':profile(P,t['f']),
      'raw_projected':gc_prediction(t,P),
      'shape_linear':joint.regression(t,P,False)[0],
      'shape_nonlinear':joint.regression(t,P,True)[0],
      'single_side':x,'mixed':xx}
    keep=np.logical_and.reduce([np.isfinite(v)for v in score.values()])
    different=np.all(P!=t['i'][None],axis=1)
    scope={'all_nonanchor':keep,'both_changed':keep&different,'outside_cross_probes':keep&different&~probes}
    data={}
    for name,sel in scope.items():
        if sum(sel)<6:continue
        R=P[sel];Y=y[sel]
        row=R[np.argmin(Y)];a=source[tuple(row)]
        rec=summarize(R,Y,{k:v[sel]for k,v in score.items()},seed+idx)
        data[name]=dict(n=int(sum(sel)),best_key=a['key'],best=float(np.min(Y)),ranking=rec)
        print(key,name,int(sum(sel)),a['key'],[(k,round(v['spearman'],3),v['top_rank'])for k,v in rec.items()],flush=True)
    return dict(key=key,source_count=len(source),in_domain=len(P),groups=list(map(len,groups)),
      cross_probes=int(sum(probes)),probe_costs=[X,XX],frame_rays=rays,scope=data,
      candidates=[dict(key=source[tuple(P[j])]['key'],pair=[names[k]for k in P[j]],y=y[j],
                cross_probe=bool(probes[j]),proxy={k:v[j] for k,v in score.items()})for j in np.flatnonzero(keep)])
def run(tag='d5gc_holdout'):
    start=time.process_time();src,by=archive()
    mt.read(True)
    seed=22511
    data=[study(k,j,by,seed)for j,k in enumerate(['r3fit90172','r3fit90103','d5_bestApex'])]
    result=dict(src=src,seed=seed,script=digest(Path(__file__).read_bytes()),arms=data,
          counters=mt.read(),seconds=time.process_time()-start)
    Path('runs/'+tag+'.json').write_text(json.dumps(result,indent=1,default=simple,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
