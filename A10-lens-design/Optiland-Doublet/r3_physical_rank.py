"""Retrospective full-pool diagnostics. This does not time a live race."""
from r3_physical_eval import data_file
from r3_glass import *


def rank(tag,cap=4096):
    d0=read('runs/'+tag+'_000.json')
    N=d0['count'];M=len(d0['schedule']);stride=d0['stride']
    hist=np.empty((N,M,2));sc=np.empty(N);v=np.empty(N)
    valid=np.zeros(N,bool)
    P=np.empty((N,2),np.int32);seen=np.zeros(N,bool)
    docs=[];nslots=0;seeds=[]
    for r in range(stride):
        d,a=data_file(tag+'_%03d'%r);u=a['index']
        assert not seen[u].any() and np.array_equal(u,np.arange(r,N,stride))
        assert all(d[k]==d0[k]for k in ('key','rule','pairs','kernel','schedule','count'))
        seen[u]=True;P[u]=a['pair'];sc[u]=a['score'];v[u]=a['violation'];valid[u]=a['valid']
        hist[u]=a['tracking'][:,:,:2]
        docs.append(d);nslots+=d['n']*(d['weighted_rays']+d['terminal_ray_slots'])
        a.close()
    assert seen.all() and hashlib.sha256(P.tobytes()).hexdigest()==d0['pairs']
    ref=np.flatnonzero((P==load('r3focus')[1]).all(1))
    order=np.where(valid,sc+np.maximum(v,0.)**2*1.e4,np.inf)
    valid_cost=np.where((v<=0.)&valid,sc,np.inf)
    idx=np.argsort(order,kind='stable');oracle=np.argsort(valid_cost,kind='stable')
    truth=oracle[:cap]
    assert np.isfinite(valid_cost[truth]).all()
    stages=[]
    for j,sched in enumerate(d0['schedule']):
        b=np.argsort(hist[:,j,0],kind='stable')
        inv=np.empty_like(b);inv[b]=np.arange(1,len(b)+1)
        item=dict(step=sum(s[0]for s in d0['schedule'][:j+1]),grid=sched[1],ref_rank=inv[ref].tolist(),
                  top_valid_ranks=inv[truth[:10]].tolist(),best_proxy=float(hist[b[0],j,0]/400.),counts=[])
        for k in (16,64,256,512,2048,8192,65536):
            chosen=b[:k]
            vec=dict(cap=k,refined_valid=int((valid_cost[chosen]<np.inf).sum()),
                     top10=int((inv[truth[:10]]<=k).sum()),top100=int((inv[truth[:100]]<=k).sum()),
                     top4096=int((inv[truth[:4096]]<=k).sum()),best=(float(np.min(valid_cost[chosen]))
                         if np.isfinite(valid_cost[chosen]).any() else None))
            item['counts'].append(vec)
        print('step',item['step'],'reference',item['ref_rank'],'top10',item['top_valid_ranks'])
        stages.append(item)
    def row(k):
        return dict(index=int(k),ids=[names[j]for j in P[k]],score=float(sc[k]),violation=float(v[k]))
    ranked=[row(k)for k in oracle[:30]]
    obj=dict(tag=tag,total=N,slots=int(nslots),reference=[row(k)for k in ref],
        feasible=int(np.isfinite(valid_cost).sum()),dense_feasible=ranked,dense_merit=[row(k)for k in idx[:20]],
        dense_relaxed=[row(k)for k in np.argsort(sc)[:20]],schedule=stages,
        threshold_histogram=np.sum([d['fractions']for d in docs],axis=0).tolist())
    print('best',ranked[0],'next',ranked[1],obj['threshold_histogram'])
    Path('runs/'+tag+'_rank.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':rank(sys.argv[1])

