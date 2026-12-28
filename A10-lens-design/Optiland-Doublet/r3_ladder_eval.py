"""Check dense quotas and every decision before evaluating the 4 x 16 winners."""
from r3_glass import *
from r3_outcome import certify
from base import measure
from hashlib import sha256
from r3_gapwindow import reference


def audit(head):
    path=Path('runs/'+head+'.npz')
    d=read(path.with_suffix('.json'))
    assert d['file']==sha256(path.read_bytes()).hexdigest()
    f=Path('runs/'+d['input']+'.npz')
    entry=read(f.with_suffix('.json'))
    assert entry['file']==d['source']==sha256(f.read_bytes()).hexdigest()
    assert entry['kernel']==d['kernel'] and entry['device']==d['device']
    assert d['budget']==entry['budget']and entry['budget']['total']==25919136
    P=reference()
    if entry['order']:P=P[:,::-1].copy()
    assert entry['pairs']==sha256(P.tobytes()).hexdigest()
    with np.load(path)as h:a={k:h[k]for k in h.files}
    with np.load(f)as v:
        cost=np.where(v['live'],v['merit']+np.maximum(0.,v['v'])**2*1.e4,np.inf)
        sel=np.argsort(cost,kind='stable')[:112]
        assert np.array_equal(sel,a['sel'])
        assert np.array_equal(a['pair'],P[v['index'][v['stage'][v['dense_index'][sel]]]])
        for k,b in [('pre','dense'),('v','v'),('c','merit'),('live','live')]:
            assert np.array_equal(a[k],v[b][sel])
        inv=np.argsort(v['sel'])
        for k,b in [('z','z'),('r','score'),('v','viol'),('ok','valid')]:
            assert np.array_equal(a['p0_'+k][np.argsort(sel)],v[b][inv])
    results=[]
    for t in d['trials']:
        arm=t['method'];pre='p'+str(arm)+'_'
        B={k[len(pre):]:v for k,v in a.items()if k.startswith(pre)}
        ids=np.arange(112)
        slots=0
        for j,(n,l)in enumerate([(112,4),(24,8),(8,14)]if arm%2 else[(112,7)]):
            assert np.array_equal(ids[:n],B['keys'+str(j)])
            assert len(B['merit'+str(j)])==n
            ids=ids[np.argsort(B['merit'+str(j)],kind='stable')]
            slots+=len(ids)*(1+l)*3120
        assert slots==896*3120
        assert slots+112*(12*234+10*513+9270)==d['budget']['slots'][-1]
        X,r,v,ok,fall=[B[k]for k in ('z','r','v','ok','fall')]
        good=ok&(v<=0.)
        assert int(good.sum())==t['count'] and int(fall.sum())==t['reverted']
        assert np.all(abs(X[~fall,8]-(1.-(2.e-10 if arm>=2 else 3.e-6)))<5.e-12)
        assert np.array_equal(a['pre'][fall],X[fall])
        win=t['index']
        assert win==int(np.argmin(np.where(good,r,np.inf)))and r[win]==t['score']
        checked=[]
        for i in np.flatnonzero(ok):
            rms,z,_=measure(X[i],a['pair'][i],10,5,0.)
            checked.append(max(abs((rms/20.)**2-r[i])/(1.+r[i]),abs(z-v[i])/(1.+abs(z))))
        assert max(checked)<2.e-7
        tag=head+'_a'+str(arm)
        winner=certify(tag,X[win],a['pair'][win],10)
        assert winner['eligible'] and abs(winner['score']-t['score'])<1.e-8
        if arm==0:assert winner['score']==read('models/'+d['input']+'_locked.report.json')['score']
        print(head,arm,winner['score'],winner['EFL'],win)
        results.append(dict(head=head,method=arm,side=entry['order'],selection=win,winner=winner,file=d['file'],
               checked=len(checked),max_error=max(checked),seconds=t['seconds']))
    return results


def run(label='r3ladder',codes='all'):
    seq=['%d%d%d'%(i,j,k)for i in range(2)for j in range(2)for k in range(4)]
    if codes!='all':seq=codes.split(',')
    cases=[]
    for k in seq:
        name=label+'_'+k
        f=Path('runs/'+name+'_grade.json')
        if f.exists():
            rows=read(f)
            assert len(rows)==4 and all(t['file']==sha256(Path('runs/'+name+'.npz').read_bytes()).hexdigest()for t in rows)
        else:
            rows=audit(name)
            f.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
        cases+=rows
    if codes!='all':return
    groups=[]
    for u in range(4):
        for s in (0,1):
            v=[t['winner']for t in cases if t['side']==s and t['method']==u]
            x=[q['score']for q in v]
            best=min(v,key=lambda q:q['score'])
            r=dict(method=u,side=s,count=len(x),best=best['score'],key=best['key'],mean=float(np.mean(x)),
                worst=max(x),displayed_ties=sum(round(w,10)==round(.0043005728929725135,10)for w in x))
            print(r);groups.append(r)
    doc=dict(cases=cases,summary=groups,checked=sum(t['checked']for t in cases),
            max_independent=max(abs(t['winner']['delta'])for t in cases))
    Path('runs/'+label+'_audit.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

