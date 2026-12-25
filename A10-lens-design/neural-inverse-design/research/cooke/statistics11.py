"""C11 per-task summaries, exact paired tests, BC-unadjusted percentile CIs and Holm."""
from collections import Counter
import math,csv
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom,norm
from heldout import N,ROOT,TIMED,jobs,plans,BUDGET
from common import save,Guard
from time import perf_counter
ALPHA=.05
REPLICATES=10000
def logp(a,b):
    n=int(a+b)
    if n==0:return 0.
    return float(min(0.,np.log(2.)+logsumexp(binom.logpmf(np.arange(int(min(a,b))+1),n,.5)))/np.log(10.))
def holm(tests):
    highest=-np.inf
    for n,row in zip(range(len(tests),0,-1),sorted(tests,key=lambda x:x['log10_p'])):
        highest=max(highest,min(0.,row['log10_p']+np.log10(n)))
        row['log10_holm_p']=float(highest)
        row['reject_05']=bool(highest<np.log10(.05))
def power(n,q,diff):
    m=np.arange(n+1)
    reject=binom.ppf(1-ALPHA/12,m,.5)
    p=.5+.5*diff/q
    return binom.pmf(m,n,q)@(binom.sf(reject,m,p)+binom.cdf(m-reject-1,m,p))
def wilson(a,n):
    if n<=0:return None
    m=a/n;z=norm.ppf(.975)
    c=(m+z*z/(2*n))/(1+z*z/n)
    w=z*np.sqrt(m*(1-m)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0.,c-w),min(1.,c+w)]
def describe(x):
    x=np.array(x,float)
    x=x[np.isfinite(x)]
    if not len(x):return dict(n=0)
    return dict(n=len(x),mean=x.mean(),median=np.median(x),std=x.std(ddof=1) if len(x)>1 else None,
                p10=np.quantile(x,.1),p90=np.quantile(x,.9),p99=np.quantile(x,.99),maximum=x.max(),minimum=x.min())
def diff_ci(a,b,rng):
    # Equivalent to a paired iid bootstrap of the {-1,0,+1} differences.
    delta=np.asarray(a,dtype=int)-np.asarray(b,dtype=int)
    counts=np.bincount(1+delta,minlength=3)
    n=len(a)
    z=rng.multinomial(n,counts/n,size=REPLICATES)
    vals=(z[:,2]-z[:,0])/n
    return dict(delta=delta.mean(),interval=np.quantile(vals,[.025,.975]),
                plus=counts[2],minus=counts[0],tie=counts[1])
def med_ci(v,rng):
    v=np.array(v)
    if len(v)==0:return None
    result=[]
    for i in range(0,REPLICATES,100):
        y=v[rng.integers(len(v),size=(100,len(v)))]
        result.extend(np.median(y,axis=1))
    return np.quantile(result,[.025,.975])
def paired(a,b):
    wins=a<b; losses=b<a
    finite=np.isfinite(a)&np.isfinite(b)
    tie=np.zeros(len(a),bool)
    tie[finite]=abs(a[finite]-b[finite])<=1.e-10*np.maximum(a[finite],b[finite])
    wins[tie]=losses[tie]=False
    u=wins.sum();v=losses.sum()
    deltas=100*(1-a[finite]/b[finite])
    return dict(won=u,lost=v,tie=len(a)-u-v,non_tie_wilson=wilson(u,u+v),
                pct_reduction=describe(deltas),delta_J=describe((b[finite]-a[finite]))),deltas

def one_group(records,group,tests,guard):
    assert len(records)==N and all(i==v['i'] and v['group']==group for i,v in enumerate(records))
    label='AB'[group]
    rng=np.random.default_rng([20261225,1110,group])
    ref=np.array([r['ref']['J'] for r in records],float)
    finite=np.isfinite(ref)
    assert np.all(ref[finite]>0)
    names=list(plans())
    V={};H={};results={}; times={}; raw=[]
    for k,name in enumerate(names):
        L=[r['output'][name] for r in records]
        v=np.array([r['public'] if r['valid'] else np.inf for r in L])
        assert np.all(v>0)
        V[name]=v
        hit=finite&(v<=1.001*ref);H[name]=hit
        rel=v/ref-1
        costs={}
        for j in ('dual','plain','steps','accepted','trials','invalid'):
            costs[j]=describe([r[j] for r in L])
        assert max(costs['dual']['maximum'],costs['plain']['maximum'])<=BUDGET
        row=dict(n=N,success=hit.sum(),rate=hit.mean(),wilson=wilson(hit.sum(),N),
            strict=(finite&(v<=1.0001*ref)).sum(),final_failure=(~np.isfinite(v)).sum(),
            public_valid_cpp_disagrees=[i for i,r in enumerate(L) if r['valid'] and not r['agree']],
            below_reference_1e_5=np.flatnonzero(rel< -1.e-5),merit=describe(v),regret=describe(rel),
            capped_log10=describe(np.where(finite,np.log10(np.clip(rel,1.e-8,1.)),0.)),
            cost=costs,score_us=describe([r['score_ns']/1000 for r in L]))
        if name in TIMED:
            times[name]=dict(warm=np.median([r['warm_ns'] for r in L],axis=1)/1000,
                             cold=np.array([r['cold_ns'] for r in L])/1000)
            row['time_us']={k:describe(q) for k,q in times[name].items()}
        results[name]=row
    for i,r in enumerate(records):
        raw.append([label,i,int(r['initial']['valid']),ref[i] if finite[i] else None]+
                   [V[k][i] if np.isfinite(V[k][i]) else None for k in names])
    with (ROOT/f'cases{label}.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['group','case','initial_valid','reference',*names]);w.writerows(raw)
    cmp={}
    for j,k in enumerate(names):
        if k=='ladder':continue
        hit=diff_ci(H['ladder'],H[k],rng)
        vals,ratio=paired(V['ladder'],V[k])
        if k in ('full','ring_mixed'):
            tests.append(dict(group=label,metric='success',against=k,log10_p=logp(hit['plus'],hit['minus'])))
        if k=='ring_mixed':
            tests.append(dict(group=label,metric='merit',against=k,log10_p=logp(vals['won'],vals['lost'])))
        pair=dict(success=hit,merit=vals)
        if k in TIMED:
            pair['merit']['median_pct_interval']=med_ci(ratio,rng)
            for t in ('warm','cold'):
                speed=times[k][t]/times['ladder'][t]
                pair[t]=dict(ratio=describe(speed),median_interval=med_ci(speed,rng))
        cmp[k]=pair
        guard.tick(group*len(names)+j+1,len(names)*2)
    quality={};abn=[]
    for i,r in enumerate(records):
        abnormal=[name for name in names if r['output'][name]['valid'] and not r['output'][name]['agree']]
        if abnormal:abn.append([i,abnormal])
    refs=[run for r in records for run in r['ref']['runs']]
    summary=dict(n=N,invalid_reference=np.flatnonzero(~finite),initial_invalid=[r['i'] for r in records if not r['initial']['valid']],
      reference_merit=describe(ref),reference_inconsistent=sum('check' in r and r['check']['valid'] and not r['check']['agree'] for r in refs),
      reference_dual=sum(r['dual'] for r in refs),reference_plain=sum(r['plain'] for r in refs),
      reference_seconds=sum(r['ref']['ref_ns'] for r in records)*1e-9,elapsed_s=sum(r['ns'] for r in records)*1e-9,
      prepare_all_us=describe([r['prepare_all_ns']/1000 for r in records]),mismatch_cases=abn,methods=results,vs=cmp)
    return summary
def main():
    guard=Guard(ROOT/'statistics')
    groups=[[],[]]
    for r in jobs():groups[r['group']].append(r)
    tests=[]
    both={name:one_group(z,g,tests,guard) for g,(name,z) in enumerate(zip('AB',groups))}
    assert len(tests)==6
    holm(tests)
    pp=[dict(q=q,difference=d,power=power(N,q,d)) for q,d in [(1.,.1),(.05,.02),(.08,.02),(.1,.03)]]
    save(ROOT/'statistics/summary.json',dict(tests=tests,groups=both,replicates=REPLICATES,power=pp))
    for g in 'AB':
        z=both[g]
        print(g, 'unscored',len(z['invalid_reference']),'initial invalid',len(z['initial_invalid']),
              'mismatched',len(z['mismatch_cases']),flush=True)
        for k,h in z['methods'].items():print(k,h['success'],h['strict'],h['final_failure'],round(h['regret']['median'],7),flush=True)
    print(tests)
    guard.tick(32,32,True)
if __name__=='__main__':main()
