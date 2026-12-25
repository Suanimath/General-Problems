"""C14. Confirmatory analysis and real-stop secondary checks, without re-selection."""
import numpy as np
from time import perf_counter
from statistics11 import logp,holm,describe,paired,med_ci,diff_ci,wilson,binom
from confirm import HERE,chosen,N,Guard,read,save,asdict,make,Spec
from heldout import jobs
from physical import check_candidate
from statistics12 import reasons
from collections import Counter
import csv
physical_names=('short','light','fifth','ring_mixed','reference')
def powers():
    m=np.arange(N+1);crit=binom.ppf(1-.05/28,m,.5)
    out=[]
    for q,d in [(.05,.02),(.1,.03)]:
        p=.5+d/(2*q)
        val=binom.pmf(m,N,q)@(binom.sf(crit,m,p)+binom.cdf(m-crit-1,m,p))
        out.append(dict(discordance=q,delta=d,power=val))
    return out
def per_group(records,group,tests,guard):
    z='AB'[group]
    names=list(chosen())
    rng=np.random.default_rng([20261225,1453,group])
    assert all(r['group']==group and r['i']==i for i,r in enumerate(records)) and len(records)==N
    R=np.array([r['ref']['J'] for r in records],dtype=float)
    valid=np.isfinite(R)
    outputs={};V={};W={};C={};H={};S={}
    for k in names:
        rows=[r['output'][k] for r in records]
        v=np.array([r['public'] if r['valid'] else np.inf for r in rows])
        w=np.median([r['warm_ns'] for r in rows],axis=1)/1000
        c=np.array([r['cold_ns'] for r in rows])/1000
        V[k]=v;W[k]=w;C[k]=c;H[k]=valid&(v<=1.001*R);S[k]=valid&(v<=1.0001*R)
        outputs[k]=dict(n=N,hit=H[k].sum(),strict=S[k].sum(),wilson=wilson(H[k].sum(),N),
            strict_wilson=wilson(S[k].sum(),N),failed=(~np.isfinite(v)).sum(),merit=describe(v),
            relative_excess=describe(v/R-1),below_ref=np.flatnonzero(v<R*(1.-1.e-5)),
            mismatched=[i for i,r in enumerate(rows) if r['valid'] and not r['agree']],
            warm_us=describe(w),cold_us=describe(c),
            cost={t:describe([r[t] for r in rows]) for t in ['dual','plain','accepted','trials','invalid']})
    cmp={}
    pairs=[('fifth','ring_mixed'),('fifth','ladder'),('short','ring_mixed'),
           ('light','ring_mixed'),('same_start','ring_mixed'),('short','ladder'),('short','no_fifth')]
    for j,(a,b) in enumerate(pairs):
        h=diff_ci(H[a],H[b],rng);s=diff_ci(S[a],S[b],rng)
        m,_=paired(V[a],V[b])
        pair=dict(hit=h,strict=s,merit=m)
        for tag,T in [('warm',W),('cold',C)]:
            faster=int((T[a]<T[b]).sum());slower=int((T[a]>T[b]).sum())
            v=100*(1-T[a]/T[b])
            pair[tag]=dict(faster=faster,slower=slower,tied=N-faster-slower,
                            pct_saved=describe(v),median_interval=med_ci(v,rng))
        if j<4:
            tests.append(dict(group=z,metric='hit',method=a,control=b,log10_p=logp(h['plus'],h['minus'])))
        if j==2:
            tests.append(dict(group=z,metric='strict',method=a,control=b,log10_p=logp(s['plus'],s['minus'])))
        if j in [2,3]:
            q=pair['warm']
            tests.append(dict(group=z,metric='warm',method=a,control=b,log10_p=logp(q['faster'],q['slower'])))
        cmp[a+'_vs_'+b]=pair
        guard.tick(group*7+j+1,14)
    with (HERE/f'cases{z}.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['group','id','reference',*names])
        for i in range(N):w.writerow([z,i,R[i] if valid[i] else None]+[V[k][i] if np.isfinite(V[k][i]) else None for k in names])
    return dict(n=N,invalid_reference=np.flatnonzero(~valid),
        initial_invalid=[i for i,r in enumerate(records) if not r['initial']['valid']],
        ref_seconds=sum(r['ref']['ref_ns'] for r in records)*1.e-9,
        time=sum(r['ns'] for r in records)*1.e-9,methods=outputs,comparisons=cmp)
def analyze():
    guard=Guard(HERE/'stats')
    r=[[],[]]
    for row in jobs(HERE):r[row['group']].append(row)
    tests=[]
    groups={z:per_group(r[g],g,tests,guard) for g,z in enumerate('AB')}
    assert len(tests)==14
    holm(tests)
    save(HERE/'stats/summary.json',dict(groups=groups,tests=tests,power=powers()))
    for g,d in groups.items():
        print(g,'no ref',len(d['invalid_reference']))
        for k,u in d['methods'].items():
            print(k,u['hit'],u['strict'],u['failed'],len(u['mismatched']),round(u['warm_us']['median'],1),round(u['cold_us']['median'],1))
    for t in tests:print(*(t[k] for k in ('group','metric','method','control')),round(t['log10_holm_p'],3))
def physical():
    out=HERE/'physical';guard=Guard(out);counts=0;data=[[],[]]
    for b in range(8):
        for row in read(HERE/f'batch{b:04}.json'):
            i,g=row['i'],row['group']
            path=out/f'{g}-{i:02}.json'
            if not path.exists():
                s=Spec(**row['spec'])
                opt=make(**asdict(s))
                res={}
                t=perf_counter()
                for k in physical_names:
                    if k=='reference':
                        idx=row['ref']['best_id']
                        if idx is None:
                            res[k]=dict(ok=False,issue='no reference')
                            continue
                        x=row['ref']['runs'][idx]['x']
                    else:x=row['output'][k]['x']
                    res[k]=check_candidate(opt,s,x)
                save(path,dict(group=g,index=i,results=res,seconds=perf_counter()-t))
            data[g].append(read(path))
            counts+=1
            guard.tick(counts,128)
    summary={}
    for g,z in enumerate('AB'):
        rows=data[g];assert len(rows)==64
        a={}
        for k in physical_names:
            r=[d['results'][k] for d in rows]
            ok=[j for j in r if j['ok']]
            pairs=[(p,d['results']['ring_mixed']) for p,d in zip(r,rows)
                   if p['ok'] and d['results']['ring_mixed']['ok']]
            keys=['mean_rms','worst_rms','mean_area','edge_area','min_gap','relative_area']
            a[k]=dict(n=64,ok=len(ok),issues=Counter(v for y in r for v in reasons(y)),
                  guarded=sum(y['min_gap']>=.1 for y in ok),overall={h:describe([y[h] for y in ok]) for h in keys},
                  paired=len(pairs),pct_change_vs_ring={h:describe([100*(p[h]/q[h]-1) for p,q in pairs]) for h in keys},
                  jointly=sum(p['mean_rms']<q['mean_rms'] and p['worst_rms']<q['worst_rms'] and
                            p['mean_area']>=.995*q['mean_area'] and p['edge_area']>=.995*q['edge_area'] for p,q in pairs))
        summary[z]=dict(methods=a,seconds=sum(d['seconds'] for d in rows))
        print(z,[(k,v['ok'],v['jointly']) for k,v in a.items()])
    save(out/'summary.json',summary)
if __name__=='__main__':analyze();physical()
