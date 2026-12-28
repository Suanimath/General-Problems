"""Audit staged correction and compare to the matching uniform quarter run."""
from r3_ladder_eval import *
import r3_ladder_eval as full
from types import FunctionType


def audit(head):
    p=Path('runs/'+head+'.npz');d=read(p.with_suffix('.json'))
    f=Path('runs/'+d['input']+'.npz');r=read(f.with_suffix('.json'))
    assert d['file']==sha256(p.read_bytes()).hexdigest()
    assert r['file']==d['source']==sha256(f.read_bytes()).hexdigest()
    assert r['identity']['physics']==d['kernel']and d['device']==r['device']
    assert r['setting']=='4n'and r['parts']==d['budget']['slots']and sum(r['parts'])==6479784
    P=reference()
    if r['order']:P=P[:,::-1].copy()
    assert sha256(P.tobytes()).hexdigest()==r['pairs']
    with np.load(p)as u:a={k:u[k]for k in u.files}
    with np.load(f)as u:
        sel=np.argsort(np.where(u['live'],u['merit']+np.maximum(0.,u['v'])**2*1.e4,np.inf),kind='stable')[:16]
        assert np.array_equal(a['sel'],sel)and np.array_equal(a['pair'],P[u['index'][u['kept2'][sel]]])
        for k,q in [('pre','dense'),('c','merit'),('v','v'),('live','live')]:
            assert np.array_equal(a[k],u[q][sel])
        inv=np.argsort(u['sel'])
        for k,q in [('z','z'),('r','score'),('v','viol'),('ok','valid')]:
            assert np.array_equal(a['p0_'+k][np.argsort(sel)],u[q][inv],equal_nan=True)
    rows=[]
    for t in d['trials']:
        h=t['method'];pre='p'+str(h)+'_'
        data={k[len(pre):]:v for k,v in a.items()if k.startswith(pre)}
        order=np.arange(16);count=0
        for i,(m,n)in enumerate([(16,2),(4,6),(1,51)] if h%2 else [(16,7)]):
            assert np.array_equal(data['keys'+str(i)],order[:m])
            loss=data['merit'+str(i)]
            assert loss.shape==(m,)
            order=order[:m][np.argsort(loss,kind='stable')]
            count+=m*(1+n)
        assert count==128
        assert count*3120+16*(12*234+10*513+9270)==r['parts'][-1]
        X,loss,violation,valid,fall=[data[k]for k in ('z','r','v','ok','fall')]
        good=valid&(violation<=0.)
        assert good.sum()==t['count']and fall.sum()==t['reverted']
        assert np.all(abs(X[~fall,8]-(1.-(2.e-10 if h>=2 else 3.e-6)))<5.e-12)
        assert np.array_equal(X[fall],a['pre'][fall])
        w=t['index']
        assert int(np.argmin(np.where(good,loss,np.inf)))==w and t['score']==loss[w]
        err=[]
        for i in np.flatnonzero(valid):
            v,b,_=measure(X[i],a['pair'][i],10,5,0.)
            err.append(max(abs((v/20.)**2-loss[i])/(1.+loss[i]),abs(b-violation[i])/(1.+abs(b))))
        assert max(err)<2.e-7
        win=certify(head+'_a'+str(h),X[w],a['pair'][w],10)
        assert win['eligible']and abs(t['score']-win['score'])<1.e-8
        if h==0:assert win['score']==read('models/'+d['input']+'_locked.report.json')['score']
        rows.append(dict(head=head,method=h,side=r['order'],selection=w,winner=win,file=d['file'],
                  checked=len(err),max_error=max(err),seconds=t['seconds']))
        print(head,h,win['score'],len(err),w)
    return rows


run=FunctionType(full.run.__code__,dict(full.run.__globals__,audit=audit),'run',('r3quarter','all'))


if __name__=='__main__':run(*sys.argv[1:])

