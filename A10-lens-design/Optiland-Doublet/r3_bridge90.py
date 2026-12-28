"""Reconcile the two disjoint survivor lists at equal per-pair search cost.

Each pair receives 12 starts from its own source at its actual subdivision
depth. The two sources have different depths. This is a matched comparison
of local fitting, not a matched test of generating the cells.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from r3_rearfair import select,catalog,names,read

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(name,obj):
    Path('runs/'+name+'.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def prepare(dst='r3matched90'):
    P=catalog();q=12
    wide=read('runs/r3diverse.json');cell=read('runs/r3fixedset0_64.json')
    pilot=read('runs/r3reskew2.json')
    assert wide['quota']==q and wide['groups']==83 and pilot['completed']==24
    assert cell['refid']==474506 and pilot['reference']==cell['reference']=='r3focus'
    assert cell['threshold']==pilot['threshold']
    assert wide['file']==digest('runs/r3diverse.npz')
    assert wide['sha256']==cell['sha256']==digest('runs/r3fixedset0_64.npz')
    cases=[];idx=[];points=[];provenance=[];sources=[]
    for name in ('r3fixedset0_64','r3reskew2'):
        path=Path('runs/'+name+'.npz')
        with np.load(path)as a:
            ids=a['ids'];X=a['boxes'];groups=np.unique(ids)
            assert np.array_equal(a['pairs'],P[ids])and len(ids)==len(X)and np.isfinite(X).all()
            assert np.all(X[:,:,0]<=X[:,:,1]) and np.all(X[:,3,0]>0)
        sources.append(dict(source=name,hash=digest(path),groups=len(groups),boxes=len(X)))
        for k in groups:
            subset=np.flatnonzero(ids==k)
            u,x=select(X[subset],q,int(35234+k))
            group='reference'if k==cell['refid']else('pilot'if name=='r3reskew2'else'full')
            cases.append(dict(id=int(k),group=len(subset),distinct_source=len(np.unique(u)),
                quota=q,glass=[names[i]for i in P[k]],source=name,cohort=group))
            points.append(x);idx.append(ids[subset[u]]);provenance.append(subset[u])
    I=np.concatenate(idx);Y=np.repeat(np.concatenate(points)[:,:,None],2,axis=2);J=np.concatenate(provenance)
    assert len(np.unique(I))==len(cases)==90 and len(Y)==len(J)==len(I)==1080
    assert [d['id']for d in cases[:83]]==[d['id']for d in wide['cases']]
    assert [d['id']for d in cases[83:]]==[369005,474506,479301,484978,633391,641501,673130]
    with np.load('runs/r3diverse.npz')as w:
        for k,v in [('ids',I),('boxes',Y),('source_index',J)]:assert np.array_equal(w[k],v[:996])
    out=Path('runs/'+dst+'.npz')
    np.savez_compressed(out,ids=I,pairs=P[I],boxes=Y,source_index=J)
    save(dst,dict(sources=sources,groups=len(cases),quota=q,proposals=len(I),file=digest(out),cases=cases))
    print(sources,len(I),len(cases))

def report(label='r3fit90'):
    data=read('runs/'+label+'.json')
    plan=read('runs/'+data['source']+'.json')
    assert plan['file']==digest('runs/'+data['source']+'.npz')
    rows=read('runs/'+label+'_locked.json')
    other=read('runs/r3widefit_locked.json')
    old=read('runs/r3rearfit_locked.json')
    base=read('models/r3limit.report.json')['score']
    assert data['stages']==read('runs/r3widefit.json')['stages']==read('runs/r3rearfit.json')['stages']
    assert data['device']==read('runs/r3widefit.json')['device']==read('runs/r3rearfit.json')['device']
    refit={}
    with np.load('runs/r3widefit.npz')as x,np.load('runs/'+label+'.npz')as y:
        for key in x:
            u=x[key];v=y[key][:len(u)]
            assert u.shape==v.shape and u.dtype==v.dtype
            same=np.array_equal(u,v,equal_nan=True)
            refit[key]=bool(same)
            if key in ('raw','ids','p','s'):assert same
    def scores(rows):
        s={(r['id'],r['arm']):r['validation']for r in rows if r['validation']['eligible']}
        assert len(s)==sum(r['validation']['eligible']for r in rows)
        return s
    r=scores(rows);prev=scores(other);pilot=scores(old)
    diffs=[abs(prev[k]['score']-r[k]['score'])for k in prev if k in r]
    assert len(prev)==166 and len(pilot)==14
    stats=dict(source=data['source'],local=base,device=data['device'],updates=sum(x[2]for x in data['stages']),
               winners=len(rows),eligible=len(r),repeat_arrays=refit,repeat_eligible=len(diffs),
               max_repeat_score_delta=max(diffs),groups={})
    for g in ('pilot','full','reference','alternatives'):
        keys=[x['id']for x in plan['cases']if x['cohort']==g or(g=='alternatives'and x['cohort']!='reference')]
        results=dict(pairs=len(keys))
        for a in ('fixed','free'):
            valid=[(r[k,a]['score'],k)for k in keys if(k,a)in r]
            s,k=min(valid);w=r[k,a]
            results[a]=dict(eligible=len(valid),mean=float(np.mean([v[0]for v in valid])),
                top_id=k,model=w['key'],top=s,gap_percent=100*(s/base-1),independent=w['independent'],
                glass=w['glass'],rms_um=w['rms_um'])
            if g=='pilot':results[a]['historical_best']=min(pilot[i,a]['score']for i in keys)
        delta=[r[k,'free']['score']-r[k,'fixed']['score']for k in keys if(k,'free')in r and(k,'fixed')in r]
        results.update(paired=len(delta),improved=sum(d<0. for d in delta),median_delta=float(np.median(delta)))
        stats['groups'][g]=results
        print(g,len(keys),len(delta),results['improved'],results['fixed']['top'],results['free']['top'])
    stats['max_independent_delta']=max(abs(v['delta'])for v in r.values())
    print('repeat',len(diffs),max(diffs),'independent',stats['max_independent_delta'])
    save(label+'_comparison',stats)

if __name__=='__main__':
    if sys.argv[1:2]==['report']:report(*sys.argv[2:])
    else:prepare(*sys.argv[1:])
