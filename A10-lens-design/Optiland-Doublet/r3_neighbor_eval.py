"""Replay the proposal path on the host and measure the locked optical outcome."""
import r3_neighbor as nb
import r3_pivot as pv
from r3_glass import *
from r3_outcome import certify
from base import measure,grid


def path(code,seed):
    side,law,mode=map(int,code)
    P=pv.reference()
    if side:P=P[:,::-1].copy()
    M=len(P);assert M==12321
    spectra=G[P]
    pp=pv.qmc.Sobol(12,seed=seed+side).random_base2(3)
    off=np.random.default_rng(17*seed+side).random((M,12))
    idx=np.tile(np.arange(M,dtype=np.int32),4)
    rank=np.repeat(np.arange(4,dtype=np.int32),M)
    records=[];states=[]
    for block in (0,1,2):
        if block<2:
            u=(pp[4*block:4*block+4,None,:]+off).reshape(-1,12)
            u-=np.floor(u)
            src=pv.choice(u,side,law)
            J=None
        else:
            pilot=records[0]
            donors=nb.neighbours(spectra,pilot['index'],pilot['number'])
            assert np.all(pilot['number'][donors]==rank)and np.all(pilot['index'][donors]!=idx)
            # Independently check a subsample of the closest distinct spectra.
            a=nb.coordinates(spectra)
            for j in np.arange(0,len(donors),127):
                i=idx[j];v=donors[j]
                use=(pilot['number']==rank[j])&(pilot['index']!=i)
                distances=np.sum((a[pilot['index']]-a[i])**2,axis=1)
                assert distances[v]<=np.min(distances[use])+1.e-15
            src=pilot['param'][donors]
            J=pilot['length'][donors]
        z,L,c,flag,_=pv.pivot(spectra[idx],src,np.ascontiguousarray(u[:,8:]),mode,12,length=J)
        ok=flag==1
        states.append(flag)
        records.append(dict(param=z[ok],length=L[ok],value=c[ok],index=idx[ok],
             number=(rank+4*(block!=0))[ok]))
    sets=[]
    for j in (1,2):
        hist=np.bincount(np.r_[states[0],states[j]]+4,minlength=6)
        a={k:np.concatenate([records[0][k],records[j][k]]) for k in nb.KEYS}
        assert hist[-1]==len(a['index']) and hist.sum()==98568
        stat=dict(pool=nb.checkbytes(np.stack([a['number'],a['index']])),candidates=int(hist[-1]),
            breadth=int(len(np.unique(a['index']))),first_draw=len(records[0]['index']),histogram=hist.tolist())
        if j==2:
            stat.update(donors=nb.checkbytes(donors),flags=nb.checkbytes(states[2]))
        sets.append((stat,a))
    return P,sets


def scan(keys):
    for code in keys.split(','):
        P,sets=path(code,nb.SEED)
        print(code,[(k,d['first_draw'],d['candidates'],d['breadth'],d['histogram'])for k,(d,a)in enumerate(sets)])
        for arm in range(4):
            d,u=sets[int(arm>=2)]
            ix=nb.select(u,arm,nb.SEED)
            assert len(ix)==(1024 if arm==0 else nb.SIZES[arm][0])
            assert sum(nb.slots(arm))==6479784
            if arm==3:assert d['breadth']==len(np.unique(u['index'][ix]))


def replay(label,trial,arm,P,pool,device):
    stats,original=pool
    side,law,mode=map(int,trial['key'][-3:])
    seed=trial['seed']
    key=label+str(arm)+'_'+trial['key']
    f=Path('runs/'+key+'.npz')
    d=read(f.with_suffix('.json'))
    assert d['file']==nb.filehash(f) and d['arm']==arm
    for k,v in dict(stats,**nb.history(side,law,mode,seed)).items():assert d[k]==v,(k,d[k],v)
    assert d['trials']==98568 and d['device']==device
    assert d['pairs']==nb.checkbytes(P)
    assert d['optical']==read('runs/r3quotaCheck.json')['identity']
    ids=nb.select(original,arm,seed)
    with np.load(f)as u:a={k:u[k]for k in u.files}
    ray_err=0.
    for k in nb.KEYS:
        if k in ('number','index'):assert np.array_equal(a[k],original[k][ids])
        else:ray_err=max(ray_err,float(np.max(np.abs(a[k]-original[k][ids])/(1.+abs(a[k])))))
    assert ray_err<2.e-7 and len(ids)==d['shortlist']
    assert len(np.unique(a['index']))==d['unique']
    if arm==3:assert d['unique']==stats['breadth']
    if arm==0:
        rank=np.argsort(a['cost'],kind='stable')[:128]
        assert np.array_equal(rank,a['stage'])
        b=8
        assert len(a['cost'])==1024 and d['first']==128
        assert d['polish']==[[2,4.,10],[3,20.,10],[4,500.,8],[5,4000.,6]]
        term=9*(sum(11*h*len(grid(k)[0])for k,_,h in d['polish'])+515)
        parts=[1024*81,128*(19*81+34*180),128*9270,8*term]
        scores=(a['r']/20.)**2
        good=np.isfinite(scores+a['viol'])
    else:
        n,m,r,h,b=nb.SIZES[arm]
        assert d['limits']==list(nb.SIZES[arm])
        rank=np.arange(n)
        for j,new in enumerate((m,r,h)):
            cost=a['loss'+str(j)]
            assert len(cost)==len(rank)
            rank=rank[np.argsort(cost,kind='stable')[:new]]
            assert np.array_equal(rank,a['kept'+str(j)])
        parts=[n*228,m*1080,r*1260,h*9270,b*42168]
        scores=a['score'];good=a['valid']
    assert parts==nb.slots(arm)==d['parts']and sum(parts)==6479784
    merit=np.where(a['live'],a['merit']+np.maximum(0.,a['v'])**2*1.e4,np.inf)
    assert np.array_equal(np.sort(a['sel']),np.sort(np.argsort(merit,kind='stable')[:b]))
    winner=rank[a['sel']]
    assert np.array_equal(P[a['index'][winner]],a['pair'])
    assert np.max(abs(a['z'][:,8]-.999997))<2.e-9
    eligible=good&(a['viol']<=0.)
    assert eligible[0] and eligible.sum()==d['eligible'] and scores[0]==scores[eligible].min()
    assert abs(scores[0]-d['best'])<1.e-12
    test=[]
    for j in np.flatnonzero(good):
        value,viol,_=measure(a['z'][j],a['pair'][j],10,5,0.)
        test.append(max(abs((value/20.)**2-scores[j])/(1.+scores[j]),abs(viol-a['viol'][j])/(1.+abs(viol))))
    assert max(test)<2.e-6
    w=certify(key+'_locked',a['z'][0],a['pair'][0],10,100.999997)
    assert w['eligible']and abs(w['score']-d['best'])<1.e-8
    return dict(arm=arm,winner=w,seconds=d['seconds'],side=side,proposals=98568,slots=sum(parts),
         positions=len(ids),ray_error=ray_err,checked=len(test),optical_error=max(test),
         candidates=stats['candidates'],breadth=stats['breadth'],unique=d['unique'],
         from_transfer=bool(a['number'][winner[0]]>=4 and arm>=2),file=d['file'])


def run(label,begin='0',end='32',pilot=False):
    if pilot:
        seq=[dict(key=k,seed=23567,order='0123')for k in begin.split(',')]
    else:
        plan=read('runs/'+label+'_plan.json')
        assert plan['sources']==nb.fingerprint()
        seq=plan['rows'][int(begin):int(end)]
    for row in seq:
        key=row['key']
        meta=read('runs/'+label+'_'+key+'.json')
        assert meta['trial']==row
        for k,h in meta['files'].items():assert nb.filehash('runs/'+k)==h
        path0=Path('runs/'+label+'_audit_'+key+'.json')
        if path0.exists():
            assert read(path0)['input']==meta
            print(key,'reuse')
            continue
        P,sets=path(key[-3:],row['seed'])
        device=read('runs/r3bank7_000.json')['device']
        results=[replay(label,row,a,P,sets[int(a>=2)],device) for a in range(4)]
        print(key,*[round(r['winner']['score'],12)for r in results])
        path0.write_text(json.dumps(dict(input=meta,results=results,device=device),indent=2,allow_nan=False)+'\n')


def report(label):
    plan=read('runs/'+label+'_plan.json')
    assert plan['sources']==nb.fingerprint()
    trials=[]
    for row in plan['rows']:
        key=row['key']
        r=read('runs/'+label+'_audit_'+key+'.json')
        assert r['input']['trial']==row and [v['arm']for v in r['results']]==list(range(4))
        trials.append(r)
    assert len(trials)==32 and len(set(r['device']for r in trials))==1
    summary=[]
    for side in (0,1):
        vv=[r['results']for r in trials if r['results'][0]['side']==side]
        assert len(vv)==16
        x=np.array([[v['winner']['score']for v in g]for g in vv])
        t=np.array([[v['seconds']for v in g]for g in vv])
        hit=x<plan['threshold']
        counts=np.array([[v['unique']for v in g]for g in vv])
        item=dict(side=side,mean=x.mean(0).tolist(),median=np.median(x,axis=0).tolist(),
              hit=hit.sum(0).tolist(),timed=(hit&(t<=plan['cutoff'])).sum(0).tolist(),
              time_median=np.median(t,axis=0).tolist(),min=x.min(0).tolist(),max=x.max(0).tolist(),
              pair_coverage=counts.mean(0).tolist(),compare=[])
        for i,j in itertools.combinations(range(4),2):
            diff=x[:,j]-x[:,i]
            item['compare'].append(dict(a=i,b=j,drop=float(1-x[:,j].mean()/x[:,i].mean()),
              better=int((diff<-plan['margin']).sum()),worse=int((diff>plan['margin']).sum())))
        print(side,item['mean'],item['hit'],item['timed'],item['time_median'])
        summary.append(item)
    allrows=[r for t in trials for r in t['results']]
    record=dict(plan=nb.filehash('runs/'+label+'_plan.json'),summary=summary,
       device=trials[0]['device'],verified=len(allrows),checked=sum(r['checked']for r in allrows),
       roots=sum(r['positions']for r in allrows),max_delta=max(abs(r['winner']['delta'])for r in allrows),
       max_ray_error=max(r['ray_error']for r in allrows),max_optical_error=max(r['optical_error']for r in allrows))
    Path('runs/'+label+'_report.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='scan':scan(sys.argv[2])
    elif sys.argv[1]=='pilot':run(sys.argv[2],sys.argv[3],pilot=True)
    elif sys.argv[1]=='report':report(sys.argv[2])
    else:run(*sys.argv[1:])

