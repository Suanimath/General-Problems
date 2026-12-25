"""C11 frozen paired experiment. No optimization has access to reference scores."""
import argparse
from math import ceil
from time import perf_counter_ns as clock
from dataclasses import asdict
from collections import defaultdict,Counter
import numpy as np
from common import BASE,read,save,Guard
from paths import Spec,Engine,extended,Plan,start,DEVGLASS,devspec
from upstream import check,make,residual
from model import Model,make_rule
OTHER=[
    ('N-BAK1','N-SF2','N-BAK4'),('N-PSK53A','N-SF5','N-SK4'),
    ('N-SK4','N-SF8','N-LAK22'),('N-LAK22','N-F2','N-SK16'),
    ('N-K5','N-F2','N-K5'),('N-SSK8','N-SF10','N-SSK8'),('N-LAK9','N-SF5','N-LAK9')]
TIMED=['full','ring_mixed','no_fifth','ladder']
N=2048
ROOT=BASE/'data/C11'
BUDGET=366
def task(group,i):
    rng=np.random.default_rng([20261225,1101,group,i])
    if group==0:
        f=rng.uniform(42.,65.);fn=rng.uniform(3.6,6.5);h=rng.uniform(13.,25.)
        t=tuple(np.array(Spec().t)*f/50*rng.uniform(.8,1.2,6))
        glasses=DEVGLASS[rng.integers(7)]
    else:
        f=rng.uniform(40.,70.);fn=rng.uniform(3.1,6.8);h=rng.uniform(12.,27.)
        t=tuple(np.array(Spec().t)*f/50*rng.uniform(.7,1.3,6))
        glasses=OTHER[rng.integers(7)]
    return Spec(f,fn,h,*glasses,t=t)
def plans():
    selected=read(BASE/'data/C10/tune/best.json')
    return {k:Plan(**{h:d[h] for h in ('path','mu','rate','floor')}) for k,d in selected.items()}
def ref_starts(x):
    return [x,.8*x,1.15*x,np.zeros(5)]+[x*np.array([a,1.,a,a,1.]) for a in (.65,.9,1.1,1.25)]
def val_or_none(x):
    return float(x) if np.isfinite(x) else None
def audit(opt,control,x):
    t=clock()
    try:
        if np.any(abs(np.array(x))>.1):raise ValueError('outside box')
        r=residual(opt,x)
        J=float(r@r)
        good=bool(r.size==324 and np.isfinite(J) and np.max(abs(r))<999.)
    except (ValueError,RuntimeError,ArithmeticError,ZeroDivisionError,np.linalg.LinAlgError):
        J=np.inf;good=False
    ns=clock()-t
    score=control.phi(x)
    agree=bool(np.isfinite(score) and abs(J-score)<=1.e-8*max(1.,J))
    return dict(public=val_or_none(J),valid=good,cpp=val_or_none(score),agree=agree,score_ns=ns)
def reference(e,opt,control,x):
    t=clock();candidates=[]
    p=Plan('F'*80)
    for j,z in enumerate(ref_starts(x)):
        q=e.run(z,p,80*122,120*122)
        v=e.models['F'].phi(q['x'])
        candidates.append(dict(id=j,**q,merit=val_or_none(v)))
    best=None
    for q in sorted(candidates,key=lambda v:v['merit'] if v['merit'] is not None else np.inf):
        q['check']=audit(opt,control,q['x'])
        if q['check']['valid'] and q['check']['agree']:
            best=q
            break
    return dict(runs=candidates,best_id=best['id'] if best else None,
        J=best['check']['public'] if best else None,ref_ns=clock()-t)
def timing(e,rules,X,P,rng):
    stat={key:dict(warm_ns=[],cold_ns=0) for key in TIMED}
    actions={k:P[k].fill(e.keys) for k in TIMED}
    out=np.empty(12)
    for _ in range(5):
        for k in rng.permutation(TIMED):
            p=P[k];a=actions[k]
            t=clock()
            e.call(X,a,BUDGET,BUDGET,p,out)
            stat[k]['warm_ns'].append(clock()-t)
    for k in rng.permutation(TIMED):
        p=P[k]
        t=clock()
        local=Engine(e.spec,{s:rules[s] for s in dict.fromkeys(p.path)})
        run=local.run(X,p,BUDGET)
        stat[k]['cold_ns']=clock()-t
        stat[k]['cold_x']=run['x']
    return stat
def evaluate(spec,index,group,rules,P):
    begin=clock()
    rng=np.random.default_rng([20261225,1137,group if group>=0 else 9,index])
    x=start(spec)
    t=clock()
    e=Engine(spec,rules)
    prepared=clock()-t
    control=Model(spec,make_rule(True))
    opt=make(**asdict(spec))
    result={}; costs=timing(e,rules,x,P,rng)
    for name in rng.permutation(list(P)):
        p=P[name]
        r=e.run(x,p,BUDGET)
        if max(r['dual'],r['plain'])>BUDGET:raise AssertionError('budget')
        if name in costs:
            if not np.array_equal(costs[name].pop('cold_x'),r['x']):raise AssertionError('nondeterminism')
            r.update(costs[name])
        result[name]=dict(**r,**audit(opt,control,r['x']))
    ref=reference(e,opt,control,x)
    result={key:result[key] for key in P}
    return dict(group=group,i=index,spec=asdict(spec),x0=x,initial=audit(opt,control,x),ref=ref,
                output=result,prepare_all_ns=prepared,ns=clock()-begin)
def smoke():
    check();P=plans();rules=extended()
    for i,s in enumerate([Spec(),devspec(0),devspec(38),devspec(52),devspec(94)]):
        r=evaluate(s,i,-1,rules,P)
        print(i,round(r['ns']/1e9,4),r['ref']['J'],[(k,v['valid'],round(v['public'] or 0,4),v['agree']) for k,v in r['output'].items() if k in TIMED])
        for v in r['output'].values():
            if v['valid']:assert v['agree']
def jobs(folder=ROOT):
    for b in sorted(folder.glob('batch*.json')):
        yield from read(b)
def launch():
    check()
    guard=Guard(ROOT)
    t=clock()
    rules=extended();P=plans()
    prep=clock()-t
    batch=16
    completed=0
    for a in range(0,N,batch):
        for group in [0,1]:
            p=ROOT/f'batch{2*(a//batch)+group:04}.json'
            if not p.exists():
                rows=[]
                for i in range(a,min(a+batch,N)):
                    rows.append(evaluate(task(group,i),i,group,rules,P))
                    guard.tick(completed+len(rows),2*N)
                save(p,rows)
            completed+=batch
            if completed%256==0:print('completed',completed,'elapsed_s',round((clock()-t)/1.e9,1),flush=True)
            guard.tick(completed,2*N)
    save(ROOT/'metadata.json',dict(**guard.metadata,rounded_budget=BUDGET,table_ns=prep,n=N,
            schemes={k:asdict(p) for k,p in P.items()},elapsed_last_launch_ns=clock()-t))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',action='store_true',help='Run the frozen evaluation only after protocol commit')
    if p.parse_args().run:launch()
    else:smoke()
