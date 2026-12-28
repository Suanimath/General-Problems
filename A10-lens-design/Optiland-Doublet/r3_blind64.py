"""Prospective paired confirmation. No shape, identity or past score as input.

Only the low-Abbe-first orientation and large breadth schedule are used.
Both algorithms spend a failed first evaluation as part of their budget.
Use a fresh prefix when recomputing. Controls are rerun from the catalogue.
"""
from pathlib import Path
from types import SimpleNamespace
from math import comb
import random,itertools,sys,json
import numpy as np
import r3_balance as ab
import r3_aircontact as contact

def signed():
    return dict(contact.source(),**{k:ab.h(k)for k in ('r3_blind64.py','r3_refract_eval.py','gpu.py','base.py')})

def freeze(name='r3v64'):
    used={23567}
    for label in ('r3race','r3n8','r3balance'):
        doc=ab.get(label+'_plan')
        used.update(a['seed']for a in doc.get('rows',doc.get('trials',[])))
    rng=random.Random(637208412)
    settings=[str(i)+'0'+str(a)+str(b)for i,a,b in itertools.product(range(8),range(2),range(4))]
    rng.shuffle(settings)
    orders={}
    for key in sorted(set(k[-3:]for k in settings)):
        s=['ab','ba']*4;rng.shuffle(s);orders[key]=s
    seeds=rng.sample(range(4000000,2075000000),len(settings))
    assert not used.intersection(seeds)
    trials=[dict(key=key,seed=seed,order=orders[key[-3:]].pop())for key,seed in zip(settings,seeds)]
    assert all(not v for v in orders.values())
    p=dict(rows=trials,source=signed(),root_count=98568,steps=12,slots=6479784,threshold=.00430065,margin=1.e-9,
        EFL=100.999997,orientation=0,initial_pool=7164,method='Reference r3balance arm 5 vs first-failure reset r3air',
        primary='Paired change in the number of locked scores strictly below the threshold. Count a short projection pool as a miss for both. No replacement.',
        secondary='Mean and minimum locked scores among complete pairs. Pairwise score tie margin. Exact two-sided McNemar conditional tail on hits, descriptive only. Wall time not a target.',
        diagnostics='Independently rerun every arm, fixed CPU verifier, GPU FP64, check changed candidates and shared rays. Same seeds within a pair.')
    for suffix in ('','a','b'):
        tag=name+suffix+'_plan'
        if ab.path(tag).exists():assert ab.get(tag)==p
        else:ab.put(tag,p)
    print(name,ab.h(ab.path(name+'_plan')),len(p['rows']))

def plan(name):
    p=ab.get(name+'_plan');digest=ab.h(ab.path(name+'_plan'))
    assert signed()==p['source'] and len(p['rows'])==64
    assert all(ab.h(ab.path(name+s+'_plan'))==digest for s in 'ab')
    return p,digest

def files(name,row):
    saved=ab.get(name+'_'+row['key'])
    assert saved['trial']==row
    assert len(saved['files'])==(2 if saved['short']else 4)
    for f,t in saved['files'].items():assert ab.h(Path('runs')/f)==t
    return saved

class Shortage(Exception):
    def __init__(self,meta):self.meta=meta

def run(name='r3v64',start='0',end='64'):
    import r3_neighbor_gpu as g
    p,digest=plan(name)
    model,aux=contact.setup()
    def supply(*args):
        cat,z,stats=g.propose(*args)
        if len(z['index'])<p['initial_pool']:raise Shortage(stats)
        return cat,z,stats
    runners={s:SimpleNamespace(cp=g.cp,propose=supply,funnel=x.funnel)for s,x in [('a',g),('b',model)]}
    for m in 'ab':aux.clear();ab.device_trial(runners[m],5,'000',23567)
    print('warm')
    for row in p['rows'][int(start):int(end)]:
        k=row['key'];manifest=name+'_'+k
        if ab.path(manifest).exists():
            files(name,row);print('reuse',k);continue
        batch={};omitted=[]
        for s in row['order']:
            aux.clear()
            try:
                x,d=ab.device_trial(runners[s],5,k[-3:],row['seed'])
                if s=='b':x.update(aux)
            except Shortage as cut:
                omitted.append(s);d=cut.meta;x={}
            batch[s]=(x,d)
        a,c=batch['a'];b,e=batch['b']
        assert c['pool']==e['pool'] and c['trials']==e['trials']==p['root_count']
        if omitted:
            assert len(omitted)==2 and c['candidates']==e['candidates']<7164
        else:
            for key in ('value','index','number','param','length'):assert np.array_equal(a[key],b[key])
            altered=b['refract'][:,1]>0
            assert np.all(a['loss0'][altered]==1.e21)
            assert np.array_equal(a['loss0'][~altered],b['loss0'][~altered])
            assert c['parts']==e['parts']and sum(e['parts'])==p['slots'] and c['device']==e['device']
        refs={}
        for s,(x,d)in batch.items():
            tag=name+s+'5_'+k;dest=ab.path(tag)
            if not omitted:
                f=dest.with_suffix('.npz');np.savez_compressed(f,**x)
                d['file']=refs[f.name]=ab.h(f)
            d.update(plan=digest,letter=s)
            ab.put(tag,d);refs[dest.name]=ab.h(dest)
        ab.put(manifest,dict(trial=row,files=refs,short=bool(omitted)))
        print(k,c['candidates'],c.get('best'),e.get('best'),int(altered.sum())if not omitted else 'short')

def audit(name='r3v64',start='0',end='64'):
    import r3_neighbor_eval as ev
    from r3_refract_eval import predict
    from base import G
    p,digest=plan(name)
    for row in p['rows'][int(start):int(end)]:
        base=files(name,row);key=row['key'];dest=name+'_audit_'+key
        if ab.path(dest).exists():
            assert ab.get(dest)['input']==base;continue
        cat,sets=ev.path(key[-3:],row['seed'])
        if base['short']:
            assert sets[1][0]['candidates']<p['initial_pool']
            ab.put(dest,dict(input=base,complete=False));continue
        items=[];data=[]
        for s in 'ab':
            target=name+s+'5_'+key;meta=ab.get(target)
            assert meta['letter']==s and meta['plan']==digest
            with np.load(ab.path(target).with_suffix('.npz'))as a:data.append({k:a[k]for k in a.files})
            items.append(ab.review(name+s,row,5,sets[1],cat))
        a,b=data
        for attr in ('index','number','param','length','value'):assert np.array_equal(a[attr],b[attr])
        mask=b['refract'][:,1]>0
        assert np.all(a['loss0'][mask]==1.e21)and np.all(b['refract'][mask,0]==1.e21)
        assert np.array_equal(a['loss0'][~mask],b['loss0'][~mask])
        y=predict(a['value'][mask,:9],G[cat[a['index'][mask]]],'air')
        expected=y[:,1:3]
        gap=float(np.max(abs(b['refract'][mask,2:]-expected)/(1+abs(expected)),initial=0.))
        assert gap<1.e-11
        selected=b['kept2'][b['sel'][0]]
        returned=int((mask&(b['loss0']<1.e15)).sum())
        ab.put(dest,dict(input=base,complete=True,items=items,changed=int(mask.sum()),returned=returned,
                         error=gap,from_reset=bool(mask[selected])))
        print(key,items[0]['winner']['score'],items[1]['winner']['score'],int(mask.sum()),returned,bool(mask[selected]))

def report(name='r3v64'):
    p,digest=plan(name);rows=[];refs={};absent=[];arm_order=[]
    for row in p['rows']:
        key=row['key'];entry=name+'_audit_'+key;d=ab.get(entry)
        refs[entry]=ab.h(ab.path(entry))
        assert d['input']==files(name,row)
        if not d['complete']:
            assert d['input']['short']
            absent.append(key)
            continue
        rows.append(d)
        arm_order.append(key)
    assert len(rows)+len(absent)==64
    flat=[r for t in rows for r in t['items']]
    dev={t['device']for t in flat}
    assert len(dev)==1
    x=np.array([[r['winner']['score']for r in t['items']]for t in rows])
    good=x<p['threshold'];diff=x[:,1]-x[:,0];tol=p['margin']
    gained=[k for k,(a,b)in zip(arm_order,good)if b and not a]
    lost=[k for k,(a,b)in zip(arm_order,good)if a and not b]
    n=len(gained)+len(lost)
    tail=min(1.,2.*sum(comb(n,j)for j in range(min(len(gained),len(lost))+1))/2**n)
    doc=dict(plan=digest,device=dev.pop(),audits=refs,complete=len(rows),short=absent,
        hits=good.sum(0).tolist(),gained=gained,lost=lost,paired_tail=tail,
        mean=x.mean(0).tolist(),worst=x.max(0).tolist(),best=x.min(0).tolist(),
        better=int((diff<-tol).sum()),tied=int((abs(diff)<=tol).sum()),worse=int((diff>tol).sum()),
        change=float(1-x[:,1].mean()/x[:,0].mean()),from_reset=sum(t['from_reset']for t in rows),
        initial_altered=sum(t['changed']for t in rows),initial_returned=sum(t['returned']for t in rows),
        nvalidated=len(flat),checked=sum(t['checked']for t in flat),max_geometry_error=max(t['error']for t in rows),
        max_difference=max(abs(t['winner']['delta'])for t in flat))
    ab.put(name+'_report',doc)
    print(doc['complete'],doc['hits'],doc['mean'],gained,lost,tail,doc['from_reset'])

if __name__=='__main__':
    dict(freeze=freeze,run=run,audit=audit,report=report)[sys.argv[1]](*sys.argv[2:])

