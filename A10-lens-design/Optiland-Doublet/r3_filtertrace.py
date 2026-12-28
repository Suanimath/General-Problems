"""Retrospective diagnosis of glass loss, without changing the frozen comparison.

Count realised and possible inclusions of one material per direction, chosen
as the modal winner over *all* arms after scoring. Uniform probabilities are
conditional on each fixed root population. They are not success probabilities.
"""
import json,sys,math
from collections import Counter
from pathlib import Path
import numpy as np
import r3_neighbor_eval as ev
from r3_neighbor import select,filehash,readfile,fingerprint,checkbytes
from base import names


def miss(n,k,draw):
    assert 0<=draw<=n and 0<=k<=n
    if k>n-draw:return 0.
    return math.prod((n-draw-j)/(n-j)for j in range(k))


def stats(pool,N):
    c=np.bincount(pool,minlength=12321)
    guaranteed=0
    for r in range(1,9):
        if np.minimum(c,r).sum()<=N:guaranteed=r
    return c,guaranteed


def run(label='r3n8',tag='r3filtertrace'):
    def source(key):
        return 'runs/'+label+key+'.json'
    plan=readfile(source('_plan'));record=readfile(source('_report'))
    assert filehash(source('_plan'))==record['plan'] and plan['sources']==fingerprint()
    samples=[]
    for row in plan['rows']:
        a=readfile(source('_audit_'+row['key']))
        assert row==a['input']['trial']
        samples.append((row,a))
    results=[]
    for side in (0,1):
        trials=[(t,s)for t,s in samples if int(t['key'][-3])==side]
        hist=Counter(tuple(item['winner']['glass'])for t,a in trials for item in a['results'])
        (glass,wins),(_,runner)=hist.most_common(2)
        assert wins>runner and sum(hist.values())==64
        detail=[]
        for trial,data in trials:
            key=trial['key'];seed=trial['seed']
            p,sets=ev.path(key[-3:],seed)
            target,=[j for j,(x,y)in enumerate(p)if(names[x],names[y])==glass]
            for item in data['results']:
                arm=item['arm']
                info,a=sets[int(arm>=2)]
                ii=select(a,arm,seed)
                src=Path('runs/'+label+str(arm)+'_'+key+'.npz')
                assert filehash(src)==data['input']['files'][src.name]==item['file']
                assert info['pool']==readfile(src.with_suffix('.json'))['pool']
                N=len(a['index']);n=len(ii)
                c,r=stats(a['index'],n)
                assert N==item['candidates']and n==item['positions'] and max(c)<=8
                with np.load(src)as z:
                    ids=z['index']
                    assert np.array_equal(ids,a['index'][ii])
                    assert np.array_equal(z['number'],a['number'][ii])
                    chosen=np.bincount(ids,minlength=len(c))
                    if arm==3:
                        assert np.all(chosen>=np.minimum(c,r))
                        assert np.all(chosen<=np.minimum(c,r+1))
                    keep=z['stage'if arm==0 else'kept2']
                    finalists=keep[z['sel']]
                    assert np.array_equal(p[ids[finalists]],z['pair'])
                    stages=[int(c[target]),int(chosen[target]),int(sum(ids[keep]==target)),
                            int(sum(ids[finalists]==target)),int(ids[finalists[0]]==target)]
                    assert all(x>=y for x,y in zip(stages,stages[1:]))
                    assert bool(stages[-1])==(tuple(item['winner']['glass'])==glass)
                    moved=(z['number'][finalists[0]]>=4 and arm>=2)
                    assert bool(moved)==item['from_transfer']
                    assert int(np.count_nonzero(c))==item['breadth']
                detail.append(dict(arm=arm,key=key,N=N,n=n,stages=stages,guaranteed_layers=r,
                    guaranteed_for_target=int(min(r,c[target])),expected_miss_uniform=miss(N,int(c[target]),n),
                    transferred_win=bool(moved and stages[-1]),pool=checkbytes(a['index'])))
        summary=[]
        for arm in range(4):
            group=[g for g in detail if g['arm']==arm]
            assert len(group)==16
            arr=np.asarray([g['stages']for g in group])
            out=dict(arm=arm,retained_trials=(arr>0).sum(0).tolist(),retained_rays=arr.sum(0).tolist(),
                uniform_expected_miss=math.fsum(g['expected_miss_uniform']for g in group),
                layers=sorted(Counter(g['guaranteed_layers']for g in group).items()),
                guaranteed_tickets=sum(g['guaranteed_for_target']for g in group),
                transferred_win=sum(g['transferred_win']for g in group))
            print(side,arm,out['retained_trials'],out['retained_rays'],out['layers'],round(out['uniform_expected_miss'],3))
            summary.append(out)
        results.append(dict(side=side,glass=glass,wins=wins,summary=summary,details=detail))
    doc=dict(plan=record['plan'],selection='retrospective modal winner across all four arms per orientation',
             stages=['projected','selected','dense','terminal','winner'],results=results)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

