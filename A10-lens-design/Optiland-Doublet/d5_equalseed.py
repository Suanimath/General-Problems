"""Budget-matched continuation after proposal ranking. Report proposal costs separately."""
from d5_chordcam import *
def equal(src='d5_sagAll',tag='d5_sagEqual',quota='96',mode='4',expected='7',sides=''):
    srcfile=Path('models/'+src+'.npz')
    u=json.loads(Path('runs/'+src+'.json').read_text())
    assert hashlib.sha256(srcfile.read_bytes()).hexdigest()==u['digest']
    assert tag.startswith('d5') and not Path('models/'+tag+'.npz').exists()
    a=np.load(srcfile)
    groups=np.unique(a['group']) if not sides else np.array([int(s)for s in sides.split(',')])
    assert len(groups)==int(expected)
    q=int(quota);mode=int(mode)
    ix=np.column_stack([np.flatnonzero(a['group']==i)[:q] for i in groups]).ravel()
    assert len(ix)==q*len(groups)
    X=a['z'][ix].copy(order='C');I=a['I'][ix];S=a['s'][ix].astype(np.int32);labels=a['group'][ix]
    assert not np.any(S==4)
    if host:solver=fitcpu;machine='CPU single worker'
    else:
        from d5_chordgpu import fitgpu,dev
        solver=fitgpu;machine=dev()
    tic=time.monotonic()
    info=dict(source=src,digest=u['digest'],mode=modes[mode],device=machine,precision='FP64',quota=q,
              stages=[],ranked=[],grid='half azimuth, symmetric',per_start=0,per_arm=0)
    ledger=dict(origin=ix,I=I,s=S,group=labels)
    for j,(n,m,k,mu,d,_) in enumerate(paired):
        R,t,c=solver(X,I,S,n,m,k,mu,d,1.e-5 if j<2 else 1.e-6,mode)
        assert np.all(t[:,30]==9*k+1) and np.all(np.isfinite(R))
        ranks=np.argsort(R,kind='stable')
        info['stages'].append(dict(grid=[n,m],limit=k,min=float(min(R)),calls=int(t[:,30].sum()),
            elapsed=time.monotonic()-tic,best_by_group=[float(R[labels==id].min()) for id in groups]))
        info['per_start']+=9*k+1;info['per_arm']+=q*(9*k+1)
        print(tag,j,len(X),sum(R<.005),min(R),info['per_arm'],flush=True)
        ledger['stage'+str(j)]=np.column_stack([R,t[:,26:31],c])
        np.savez_compressed('runs/'+tag+'_ledger.npz',**ledger)
        np.savez_compressed('models/'+tag+'_tmp.npz',z=X[ranks],I=I[ranks],s=S[ranks],cost=R[ranks],meta=t[ranks],idx=ix[ranks],group=labels[ranks])
        Path('models/'+tag+'_tmp.npz').replace('models/'+tag+'.npz')
    for g in groups:
        group=ranks[labels[ranks]==g]
        b=group[0];source=u['runs'][g]
        check=fit.assess(X[ranks],I[ranks],S[ranks],np.flatnonzero(labels[ranks]==g),5)
        r=dict(id=int(g),mode=source['mode'],key=source['key'],proposal=source.get('counts'),first=source.get('best'),
               calls=info['per_arm'],below005=int(sum(R[group]<.005)),min=float(R[b]),pair=[names[t]for t in I[b]],
               slot=int(S[b]),checks=check,distinct=len(np.unique(I[group],axis=0)))
        info['ranked'].append(r)
        print(g,source['mode'],r['min'],r['pair'],r['below005'],check[0]['score'] if check else None,flush=True)
    info['elapsed']=time.monotonic()-tic
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':equal(*sys.argv[1:])
