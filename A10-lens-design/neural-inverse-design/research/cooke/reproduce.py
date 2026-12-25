from upstream import make,check,REV,ll
from common import BASE,save,read,Guard
from time import perf_counter
import numpy as np
def reproduce():
    check()
    out=BASE/'data/C00'
    guard=Guard(out)
    opt=make()
    if not (out/'starts.json').exists():
        rng=np.random.default_rng(1)
        starts=[]
        n=0
        while len(starts)<200:
            n+=1
            x=rng.uniform(-.1,.1,size=5)
            if ll.traces(opt,x): starts.append(x)
            guard.tick(len(starts),400)
        save(out/'starts.json',dict(draws=n,starts=starts,seconds=perf_counter()-guard.start))
    starts=read(out/'starts.json')
    runs=[]
    for i,x in enumerate(starts['starts']):
        file=out/f'run{i:03}.json'
        if not file.exists():
            t=perf_counter()
            r=ll.local_search(opt,x,max_iterations=150)
            row=r._asdict()
            if not np.isfinite(r.merit): row['merit']=None
            save(file,dict(run=row,seconds=perf_counter()-t))
        row=read(file)['run']
        for k in ('x','start'): row[k]=np.array(row[k])
        if row['merit'] is None: row['merit']=np.inf
        runs.append(ll.LocalRun(**row))
        guard.tick(201+i,400)
        if i%20==19: print('done',i+1,flush=True)
    clusters=ll.cluster_minima(runs,opt)
    ref=clusters[0].merit
    hit=np.array([r.merit<=ref*1.001 for r in runs])
    calls=np.array([r.evaluations for r in runs])
    rng=np.random.default_rng(7)
    costs=[]
    for i in range(2000):
        j=rng.permutation(len(runs))
        costs.append(np.cumsum(calls[j])[np.flatnonzero(hit[j])[0]])
    summary=dict(**guard.metadata,upstream=REV,seed=1,draws=starts['draws'],hit=hit.sum(),
             interior=sum(not c.at_bound for c in clusters),bound=sum(c.count for c in clusters if c.at_bound),
             failed=sum(not np.isfinite(r.merit) for r in runs),best=ref,target=ref*1.001,
             nfev=calls.sum(),mean=calls.mean(),median_permuted=np.median(costs),
             total_s=sum(read(out/f'run{i:03}.json')['seconds'] for i in range(200))+starts['seconds'])
    print(summary)
    save(out/'summary.json',summary)
    save(out/'clusters.json',[c._asdict() for c in clusters])
if __name__=='__main__': reproduce()
