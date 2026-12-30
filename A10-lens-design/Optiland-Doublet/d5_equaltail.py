"""CPU-only restart or blockwise continuation for d5_equalseed.
Earlier grids are replayed from the last verified checkpoint at no cost.
The elapsed value in joined output is only the final assembly pass.
"""
from d5_chordcam import *
import d5_equalseed as eq
def resume(src,tag,prev='-',quota='48',mode='4',expected='22',sides='',chunk='48'):
    assert host and tag.startswith('d5_')
    prev='' if prev=='-' else prev
    assert tag!=prev and not Path('runs/'+tag+'.json').exists()
    cfg=dict(source=src,tag=tag,prev=prev,quota=quota,mode=mode,expected=expected,sides=sides)
    folder=Path('runs')/(tag+'_blocks');folder.mkdir(exist_ok=True)
    checkpoint=Path('models/'+tag+'.npz')
    if checkpoint.exists():
        assert (folder/'config.json').is_file() and json.loads((folder/'config.json').read_text())==cfg
        checkpoint.replace(folder/'joined_previous.npz')
    (folder/'config.json').write_text(json.dumps(cfg,indent=1))
    sig=hashlib.sha256(cpusource().encode()+json.dumps(cfg).encode()+G.tobytes()).hexdigest()
    start=0;base=0;hist=[]
    source=np.load('models/'+src+'.npz')
    groups=np.unique(source['group']) if not sides else np.array([int(s)for s in sides.split(',')])
    ix=np.column_stack([np.flatnonzero(source['group']==i)[:int(quota)]for i in groups]).ravel()
    if prev:
        old=np.load('runs/'+prev+'_ledger.npz')
        model=np.load('models/'+prev+'.npz')
        assert np.array_equal(old['origin'],ix)
        assert np.array_equal(model['idx'][np.argsort(model['idx'])],np.sort(ix))
        order=np.argsort(model['idx'])[np.argsort(np.argsort(ix))]
        assert np.array_equal(model['idx'][order],ix)
        for field in ['I','s','group']:assert np.array_equal(model[field][order],old[field])
        start=sum('stage'+str(k)in old for k in range(len(paired)))
        assert np.array_equal(model['cost'][order],old['stage'+str(start-1)][:,0])
        assert np.array_equal(model['meta'][order,26:31],old['stage'+str(start-1)][:,1:6])
    step=0
    def block(X,I,S,n,m,k,mu,d,eps,variant):
        nonlocal step,base
        j=step;step+=1
        assert tuple(paired[j][:5])==(n,m,k,mu,d)
        if j<start:
            obs=old['stage'+str(j)];t=np.zeros((len(X),32))
            assert np.array_equal(I,old['I'])and np.array_equal(S,old['s'])
            t[:,26:31]=obs[:,1:6]
            if j==start-1:
                X[:]=model['z'][order];t[:]=model['meta'][order]
            base+=len(X)*(9*k+1)
            return obs[:,0],t,obs[:,6:].astype(np.int32)
        cost=np.empty(len(X));meta=np.empty((len(X),32));count=np.empty((len(X),8),np.int32)
        size=int(chunk)
        for b in range(0,len(X),size):
            sl=slice(b,b+size);v=X[sl]
            u=folder/('stage%d_%07d.npz'%(j,b))
            key=hashlib.sha256(sig.encode()+str((b,j,n,m,k,mu,d,eps,variant)).encode()+v.tobytes()
                       +I[sl].tobytes()+S[sl].tobytes()+nodes(n,m).tobytes()).hexdigest()
            if u.exists():
                with np.load(u)as a:
                    assert str(a['input'])==key
                    cost[sl],meta[sl],count[sl],v[:]=[a[name]for name in ('cost','meta','count','z')]
            else:
                cost[sl],meta[sl],count[sl]=fitcpu(v,I[sl],S[sl],n,m,k,mu,d,eps,variant)
                tmp=u.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,z=v,cost=cost[sl],meta=meta[sl],count=count[sl],input=key)
                tmp.replace(u)
            assert np.all(meta[sl,30]==9*k+1)
            hist.append([str(u),hashlib.sha256(u.read_bytes()).hexdigest()])
        return cost,meta,count
    fn=eq.fitcpu
    try:
        eq.fitcpu=block
        eq.equal(src,tag,quota,mode,expected,sides)
    finally:eq.fitcpu=fn
    p=Path('runs/'+tag+'.json')
    desc=json.loads(p.read_text())
    assert desc['per_arm']*len(groups)==sum(i['calls']for i in desc['stages'])
    desc.update(resume=cfg,reused_grids=start,previous_calls=base,manifest=hist,
                elapsed_scope='final pass only',fitter_signature=sig)
    p.write_text(json.dumps(desc,indent=1)+'\n')
if __name__=='__main__':resume(*sys.argv[1:])
