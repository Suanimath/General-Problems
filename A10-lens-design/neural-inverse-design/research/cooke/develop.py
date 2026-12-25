"""C09. Public development set and equal-budget controller tests."""
import numpy as np
from paths import Engine,Plan,start,devspec,bank,Spec
from common import BASE,Guard,read,save
from upstream import make,residual,check
from dataclasses import asdict
from time import perf_counter
from collections import Counter

def reference(e,x,extra=True):
    """Separate multi-start upper bound, no use of trial solutions."""
    m=e.models['F']
    starts=[x,x*.8,x*1.15,np.zeros(5)]
    if extra:
        for multiplier in (.65,.9,1.1,1.25):
            starts.append(x*np.array([multiplier,1.,multiplier,multiplier,1.]))
    runs=[]
    for z in starts:
        result=e.run(z,Plan('F'*60),60*122,100*122)
        p=m.phi(result['x'])
        if np.isfinite(p):
            runs.append(dict(**result,phi=p))
    if not runs: return None
    return min(runs,key=lambda r:r['phi'])

def scoring(E,initial,plans,budget,stat=None):
    vals=np.empty((len(E),len(plans)))
    used=np.empty((*vals.shape,2))
    acts=[plan.fill(E[0].keys) for plan in plans]
    result=np.empty(12)
    for i,(e,x) in enumerate(zip(E,initial)):
        m=e.models['F']
        for j,p in enumerate(plans):
            e.call(x,acts[j],budget,budget,p,result)
            vals[i,j]=m.phi(result[:5])
            used[i,j]=result[5:7]
        if stat: stat.tick(i+1,len(E))
    return vals,used

def metrics(vals,target):
    regret=vals/target[:,None]-1.
    logloss=np.log10(np.clip(regret,1.e-8,1.))
    return dict(hit=(regret<=.001).sum(axis=0),median=np.median(regret,axis=0),
                p75=np.quantile(np.clip(regret,-1.,10.),.75,axis=0),mean_log=np.mean(logloss,axis=0),
                fail=(~np.isfinite(regret)).sum(axis=0))
def development():
    check()
    out=BASE/'data/C09'
    guard=Guard(out)
    rules=bank()
    schemes=['FFF','WWWW','TTTTTTTTTTTTTTTT','DDDDDDDDDD','QQQQQQQQQ','HHHHHH','PPPPPPPPP',
             'QQQFF','QQQQQQF','TTQQQQQF','TTQQFWW','HHHHF','DDDDDDDF','HHHWW','DDDDWW',
             'QQQQQWW','PPPPPWW','TTTTTTTTTWW','TTTTTFF','UUUUUFF','IIIIIFF','TDDQQQF']
    plans=[Plan(s) for s in schemes]
    E=[];initial=[];refs=[];audit=[]
    for i in range(112):
        spec=devspec(i)
        x=start(spec)
        e=Engine(spec,rules)
        m=e.models['F']
        rr=reference(e,x)
        r0=m.phi(x)
        row=dict(i=i,spec=asdict(spec),start=x,initial=r0 if np.isfinite(r0) else None,ref=rr)
        if rr is not None:
            E.append(e);initial.append(x);refs.append(rr['phi'])
            opt=make(**asdict(spec))
            r=residual(opt,rr['x'])
            row.update(external=r@r)
            # Test C++ controller pre/post costs for the first four probes.
            if i<4:
                for plan in plans:
                    y=e.run(x,plan,366,history=True)
                    last=x
                    for t,h in enumerate(y['history']):
                        g=e.models[plan.path[t]]
                        assert np.isclose(g.phi(h[:5]),h[7],rtol=1e-10)
                        assert np.isclose(g.phi(last),h[6],rtol=1e-10)
                        last=h[:5]
        audit.append(row)
        guard.tick(i+1,224)
    save(out/'tasks.json',audit)
    print(len(E),'valid initial',sum(v['initial'] is not None for v in audit),'mismatch',
        sum(abs(v['external']/v['ref']['phi']-1)>1.e-8 for v in audit if v['ref'] is not None))
    vals,used=scoring(E,initial,plans,366,guard)
    stats=metrics(vals,np.array(refs))
    rows=[dict(plan=asdict(plan),**{k:v[j] for k,v in stats.items()},dual=used[:,j,0].mean(),
               plain=used[:,j,1].mean()) for j,plan in enumerate(plans)]
    for r in sorted(rows,key=lambda r:-r['hit']):
        print(f"{r['plan']['path']:17s} {r['hit']:3d} {r['median']:.3g} {r['p75']:.3g} {r['mean_log']:.3g} {r['fail']}")
    save(out/'dev.json',dict(**guard.metadata,rows=rows,values=[[p if np.isfinite(p) else None for p in r] for r in vals],costs=used))
    guard.tick(224,224,True)
if __name__=='__main__':development()
