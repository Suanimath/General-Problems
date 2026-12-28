"""Localise losses in the new six-way comparison using recorded indices only."""
from r3_balance import path,h,get,put,refs,plan,arm
from r3_gapwindow import reference
from base import load,names
import numpy as np,sys

def run(label='r3balance'):
    p=plan(label)
    deck=reference()
    pair=load('r3limit')[1]
    j,=np.nonzero(np.all(deck==pair,axis=1))[0]
    n=int(j)
    what=[names[x]for x in pair]
    report=get(label+'_report')
    assert report['plan']==h(path(label+'_plan'))
    rows=[]
    for row in p['rows']:
        key=row['key'];base=refs(label,row)
        audit=get(label+'_audit_'+key)
        assert base==audit['base']
        stages=[];pools=[]
        for m,armdata in enumerate(audit['items']):
            tag=label+str(m)+'_'+key
            d=get(tag)
            pools.append(d['pool'])
            with np.load(path(tag).with_suffix('.npz'))as a:
                idx=a['index'];a0=a['kept0'];a1=a['kept1'];a2=a['kept2'];last=a2[a['sel']]
                candidates=[idx,idx[a0],idx[a1],idx[a2],idx[last],idx[last[:1]]]
                selected=[int((q==n).sum())for q in candidates]
                assert all(x>=y for x,y in zip(selected,selected[1:]))
                assert bool(selected[-1])==(armdata['winner']['glass']==what)
                assert bool(selected[-1])==(armdata['winner']['score']<p['threshold'])
                assert d['unique']==len(np.unique(idx))
                if m in (1,5):assert d['unique']==d['breadth']
                stages.append(selected)
        assert pools[0]==pools[1] and len(set(pools[2:]))==1
        for m,v in enumerate(stages):
            inpool=stages[1 if m<2 else 5][0]>0
            assert inpool or not v[0]
        rows.append(dict(key=key,stages=stages,root_available=[stages[k][0]>0 for k in (1,5)]))
    totals=[]
    for m in range(6):
        arr=np.array([x['stages'][m] for x in rows])
        counts=(arr>0).sum(0).tolist()
        possible=sum(row['root_available'][int(m>=2)] for row in rows)
        misses=[x['key']for x in rows if not x['stages'][m][-1]]
        assert counts[-1]==report['stats'][m]['hits']
        rec=dict(method=m,pool_available=possible,present=counts,number=arr.sum(0).tolist(),misses=misses)
        print(m,possible,counts,misses)
        totals.append(rec)
    out=dict(plan=report['plan'],report=h(path(label+'_report')),material=what,
             interpretation='After the competition runs. Pool presence follows from the complete-coverage arms with the same pool hash.',
             stages=['selected','after_1','after_2','dense','terminal','winner'],summary=totals,rows=rows)
    put(label+'_trace',out)

if __name__=='__main__':run(*sys.argv[1:])

