"""Host verification, dense re-evaluation and original locked scoring for focus ablations."""
from r3_glass import *
from r3_gapwindow import reference
from r3_outcome import certify
from base import measure
from hashlib import sha256


def review(head):
    f=Path('runs/'+head+'.npz')
    d=read(f.with_suffix('.json'))
    assert d['file']==sha256(f.read_bytes()).hexdigest()
    q=read('runs/r3projGpu.json')
    assert d['kernel']==q['kernel'] and d['device']==q['gpu']
    src=Path('runs/'+d['input']+'.npz')
    a=read(src.with_suffix('.json'))
    assert a['file']==d['source']==sha256(src.read_bytes()).hexdigest()
    assert a['budget']==d['budget'] and d['budget']['total']==25919136
    assert d['schedule']==a['budget']['end']
    assert d['budget']['slots'][-1]==112*(12*234+10*513+8*3120+2*9*515)
    with np.load(f)as v:z={k:v[k]for k in v.files}
    with np.load(src)as v:
        e=np.where(v['live'],v['merit']+np.maximum(0.,v['v'])**2*1.e4,np.inf)
        sel=np.argsort(e,kind='stable')[:112]
        assert np.array_equal(sel,z['sel'])and np.array_equal(z['pre'],v['dense'][sel])
        p=reference()
        if a['order']:p=p[:,::-1].copy()
        idx=v['index'][v['stage'][v['dense_index'][sel]]]
        assert np.array_equal(z['pair'],p[idx])
        for k,w in [('z0','z'),('r0','score'),('h0','viol')]:
            assert np.array_equal(z[k][np.argsort(sel)],v[w][np.argsort(v['sel'])])
    result=[]
    for u in d['arms']:
        arm=str(u['a']);X=z['z'+arm];r=z['r'+arm];h=z['h'+arm]
        ok=z['ok'+arm];good=ok&(h<=0.)
        j=int(np.argmin(np.where(good,r,np.inf)))
        assert u['winner']==j and good.sum()==u['valid']and u['best']==r[j]
        history=z['history'+arm]
        assert history.shape==(8,112) and (np.diff(history,axis=0)<=0.).all()
        assert int(z['changes'+arm].sum())==u['memory_updates']
        if u['a']<2:assert u['memory_updates']==0
        errors=[]
        for it in np.flatnonzero(ok):
            rr,v,_=measure(X[it],z['pair'][it],10,5,0.)
            errors.append([abs((rr/20.)**2-r[it])/(1.+r[it]),abs(v-h[it])/(1.+abs(v))])
        err=np.max(errors,axis=0);assert np.max(err)<2.e-7
        w=certify(head+'_a'+arm,X[j],z['pair'][j],10)
        assert w['eligible'] and abs(w['score']-u['best'])<1.e-8
        other=z['ok0']&(z['h0']<=0.)&good
        gain=(z['r0']-r)[other]
        stats=dict(count=int(other.sum()),better=int(sum(gain>1.e-10)),worse=int(sum(gain<-1.e-10)),
              equal=int(sum(abs(gain)<=1.e-10)),median=float(np.median(gain)),best=float(np.max(gain)),
              maximum_loss=float(-np.min(gain)))
        entry=dict(arm=u['a'],side=a['order'],head=head,winner=w,checked=len(errors),error=err.tolist(),
            updates=u['memory_updates'],rejected=u['rejected'],input=d['source'],file=d['file'],
            seconds=u['seconds'],initial_shape=int(z['sel'][j]),stats=stats)
        if arm=='0':
            ref=read('models/'+d['input']+'_locked.report.json')
            assert ref['score']==w['score']
            baseline=ref['score']
        entry['difference']=w['score']-baseline
        result.append(entry)
        print(head,arm,w['score'],entry['difference'],u['memory_updates'])
    return result


def run(label='r3slope',codes='all'):
    seq=['%d%d%d'%(i,j,k)for i in range(2)for j in range(2)for k in range(4)]
    if codes!='all':seq=codes.split(',')
    allrows=[]
    for k in seq:
        n=label+'_'+k;f=Path('runs/'+n+'_grade.json')
        if f.exists():
            r=read(f)
            assert all(x['file']==sha256(Path('runs/'+n+'.npz').read_bytes()).hexdigest()for x in r)
        else:
            r=review(n)
            f.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
        allrows.extend(r)
    if codes!='all':return
    results=[]
    for j in range(4):
        for side in range(2):
            v=[x for x in allrows if x['arm']==j and x['side']==side]
            assert len(v)==8
            sc=np.array([x['winner']['score']for x in v])
            results.append(dict(side=side,arm=j,best=float(np.min(sc)),worst=float(np.max(sc)),
                 mean=float(np.mean(sc)),mean_delta=float(np.mean([x['difference']for x in v])),
                 steps=sum(x['updates']for x in v),total_s=sum(x['seconds']for x in v),
                 paired={n:sum(x['stats'][n]for x in v)for n in ('count','better','worse','equal')}))
            print(results[-1])
    data=dict(verified=len(allrows),checked=sum(x['checked']for x in allrows),results=results,entries=allrows,
         max_error=max(abs(x['winner']['delta'])for x in allrows))
    Path('runs/'+label+'_audit.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

