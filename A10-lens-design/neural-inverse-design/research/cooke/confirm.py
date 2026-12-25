"""C14 replication and resource-reduced variants on fresh instances."""
from heldout import (N,Guard,BASE,OTHER,DEVGLASS,BUDGET,Model,make_rule,make,asdict,reference,
       extended,start,plans,Plan,Spec,Engine,check,clock,read,save,audit,devspec)
import numpy as np
from argparse import ArgumentParser
HERE=BASE/'data/C14'
def fresh(group,i):
    rng=np.random.default_rng([20261225,1407,group,i])
    lo,hi,fa,fb,ha,hb,ta,tb,gl=(
       (42.,65.,3.6,6.5,13.,25.,.8,1.2,DEVGLASS) if group==0 else
       (40.,70.,3.1,6.8,12.,27.,.7,1.3,OTHER))
    f=rng.uniform(lo,hi);fn=rng.uniform(fa,fb);h=rng.uniform(ha,hb)
    t=tuple(np.array(Spec().t)*f/50*rng.uniform(ta,tb,6))
    return Spec(f,fn,h,*gl[rng.integers(7)],t=t)
def chosen():
    p=plans()
    return dict(**{k:p[k] for k in ('full','ring_mixed','ladder','no_fifth','fifth')},
        short=Plan('T'*6+'QQQZ',.01,.6),light=Plan('T'*7+'QQQQ',.01,.6),
        same_start=Plan('TTTTTQQQQQ',.03,1./3))
def record(spec,group,i,rules,P):
    t=clock()
    x=start(spec)
    rng=np.random.default_rng([20261225,1432,group,i])
    engine=Engine(spec,rules)
    opt=make(**asdict(spec))
    control=Model(spec,make_rule(True))
    timing={}
    keys=list(P)
    acts={k:p.fill(engine.keys) for k,p in P.items()}
    result=np.empty(12)
    for k in rng.permutation(keys):
        y=engine.run(x,P[k],BUDGET)
        assert y['dual']<=BUDGET and y['plain']<=BUDGET
        timing[k]=dict(**y,warm_ns=[])
    for repeat in range(7):
        for k in rng.permutation(keys):
            action,p=acts[k],P[k]
            begin=clock()
            engine.call(x,action,BUDGET,BUDGET,p,result)
            took=clock()-begin
            timing[k]['warm_ns'].append(took)
            assert np.array_equal(timing[k]['x'],result[:5])
    for k in rng.permutation(keys):
        p=P[k]
        begin=clock()
        partial=Engine(spec,{s:rules[s] for s in dict.fromkeys(p.path)})
        solution=partial.run(x,p,BUDGET)
        timing[k]['cold_ns']=clock()-begin
        assert np.array_equal(timing[k]['x'],solution['x'])
    results={}
    for k in rng.permutation(keys):
        y=timing[k]
        results[k]=dict(**y,**audit(opt,control,y['x']))
    baseline=reference(engine,opt,control,x)
    return dict(group=group,i=i,spec=asdict(spec),x0=x,initial=audit(opt,control,x),ref=baseline,
                output={k:results[k] for k in keys},ns=clock()-t)
def run(official):
    check()
    rules=extended()
    P=chosen()
    if not official:
        for i,s in enumerate((Spec(),devspec(31),devspec(94))):
            r=record(s,0,i,rules,P)
            print(i,r['ns']/1.e9,[(k,q['dual'],q['plain'],q['agree']) for k,q in r['output'].items()])
        return
    guard=Guard(HERE)
    t=clock()
    completed=0
    for b in range(N//16):
        for g in range(2):
            p=HERE/f'batch{2*b+g:04}.json'
            if not p.exists():
                data=[]
                for i in range(16*b,16*(b+1)):
                    data.append(record(fresh(g,i),g,i,rules,P))
                    guard.tick(completed+len(data),2*N)
                save(p,data)
            completed+=16
            if completed%256==0:print('C14',completed,round((clock()-t)*1.e-9,1),flush=True)
            guard.tick(completed,2*N)
    save(HERE/'metadata.json',dict(**guard.metadata,n=N,cap=BUDGET,plans={k:asdict(p) for k,p in P.items()},
                                    elapsed_s=(clock()-t)*1e-9))
if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--run',action='store_true')
    run(parser.parse_args().run)
