"""Compare four final corrections on exactly the same pre-ranking results.

Selection uses only the 512 input candidates, recomputed before we touch the
original final arrays. No new glass pruning or termination rule is introduced.
"""
from r3_projective_gpu import *
from r3_focusbank import FINAL
from r3_gapwindow import reference


def reconstruct(prefix,code):
    p=Path('runs/'+prefix+'_'+code+'.npz')
    d=read(p.with_suffix('.json'))
    assert d['file']==sha256(p.read_bytes()).hexdigest()
    P=reference()
    if d['order']:P=P[:,::-1].copy()
    assert sha256(P.tobytes()).hexdigest()==d['pairs']
    with np.load(p)as a:
        z,c,v,good=[a[t]for t in ('dense','merit','v','live')]
        costs=np.where(good,c+np.maximum(0.,v)**2*1.e4,np.inf)
        sel=np.argsort(costs,kind='stable')[:112]
        ids=a['index'][a['stage'][a['dense_index'][sel]]]
        assert np.isfinite(costs[sel]).all()
        x=z[sel].copy()
        g=P[ids]
        return d,dict(sel=sel,pre=x,pair=g,c=c[sel],v=v[sel],live=good[sel])


def last(Y,g,arm,meta):
    q,j,*args=FINAL[-1];assert (q,j)==(0,7)
    a=Y.copy()
    t=time.monotonic()
    state,m=flow(a,g,j,q,*args,arm,True)
    z,r,h,ok=full_gpu(a,meta['pair'])
    end=time.monotonic()
    vals=state.get()
    fallback=meta['live']&(meta['v']<=0.)&((~ok)|(h>0.)|(r>meta['c']))
    z[fallback]=meta['pre'][fallback];h[fallback]=meta['v'][fallback]
    r[fallback]=meta['c'][fallback];ok[fallback]=True
    qualified=ok&(h<=0.)
    assert qualified.any()and np.all(abs(z[:,8]-.999997)<2.e-9)
    index=np.argsort(np.where(qualified,r,np.inf),kind='stable')
    i=int(index[0])
    record=dict(a=arm,winner=i,best=float(r[i]),valid=int(qualified.sum()),seconds=end-t,
        memory_updates=int(vals[:,94].sum()),changed=int((vals[:,94]>0).sum()),
        rejected=int(vals[:,52].sum()),reverted=int(fallback.sum()))
    return dict(z=z,r=r,h=h,ok=ok,history=m.get(),changes=vals[:,94],fallback=fallback),record


def run(label='r3slope',prefix='r3bank5',codes='all'):
    test=read('runs/r3projGpu.json')
    assert test['kernel']==sha256(source().encode()).hexdigest()
    assert test['fast']==sha256(fp.source().encode()).hexdigest()
    seq=['%d%d%d'%(i,j,k)for i in range(2)for j in range(2)for k in range(4)]
    if codes!='all':seq=codes.split(',')
    for j,code in enumerate(seq):
        head=label+'_'+code;path=Path('runs/'+head+'.npz')
        src,meta=reconstruct(prefix,code)
        assert src['device']==test['gpu']==cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        assert src['budget']['polished']==112
        if path.with_suffix('.json').exists():
            item=read(path.with_suffix('.json'))
            assert item['kernel']==test['kernel'] and item['source']==src['file'] and item['file']==sha256(path.read_bytes()).hexdigest()
            print('reuse',head);continue
        t=time.monotonic()
        Y=cp.asarray(meta['pre']);g=cp.asarray(G[meta['pair']])
        for grid,jj,*args in FINAL[:-1]:fp.flow(Y,g,jj,grid,*args)
        meta['start']=Y.get()
        doc=dict(code=code,source=src['file'],kernel=test['kernel'],input=prefix+'_'+code,
            device=test['gpu'],prep=time.monotonic()-t,arms=[],schedule=FINAL,budget=src['budget'])
        arms={}
        for arm in np.roll([0,1,2,3],j%4):
            data,r=last(Y,g,int(arm),meta)
            arms[int(arm)]=r
            for k,v in data.items():meta[k+str(arm)]=v
            print(head,arm,r['best'],r['memory_updates'],r['valid'],round(r['seconds'],3))
        doc['arms']=[arms[k]for k in range(4)]
        # Only now load the original post-optimization arrays and compare.
        with np.load('runs/'+prefix+'_'+code+'.npz')as base:
            where=np.argsort(meta['sel'])[np.searchsorted(np.sort(meta['sel']),base['sel'])]
            assert np.array_equal(meta['sel'][where],base['sel'])
            for k,b in (('z','z'),('r','score'),('ok','valid'),('h','viol')):
                assert np.array_equal(meta[k+'0'][where],base[b],equal_nan=True),k
        np.savez_compressed(path,**meta)
        doc['file']=sha256(path.read_bytes()).hexdigest()
        path.with_suffix('.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

