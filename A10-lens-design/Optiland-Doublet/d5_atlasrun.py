"""GPUQ worker. One reservation, successive stages and independent
checkpoints. No nested calls to gpuq and no additional CUDA processes."""
from d5_fcsearch import *
import d5_fit as fit
from d4_native import names
def equal(src,tag,cap=112,minimum=64):
    assert not host
    plans=fit.paired
    cfg=json.loads(Path('runs/'+src+'.json').read_text())
    d=np.load('models/'+src+'.npz')
    assert cfg['digest']==hashlib.sha256(Path('models/'+src+'.npz').read_bytes()).hexdigest()
    samples={int(k):np.flatnonzero(d['group']==k) for k in np.unique(d['group'])}
    counts={k:len(v)for k,v in samples.items()}
    keys=[k for k,v in counts.items() if v>=minimum]
    assert keys
    quota=min(cap,min(counts[k]for k in keys))
    sel=np.column_stack([samples[k][:quota]for k in keys]).ravel()
    X=d['z'][sel].copy();I=d['I'][sel];S=d['s'][sel];group=d['group'][sel]
    assert len(sel)==len(keys)*quota and not np.any(S==4)
    rec=dict(src=src,digest=cfg['digest'],keys=keys,quota=quota,counts=counts,
         calls_per_model=0,precision='FP64',gpu=fit.gpu.cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),stages=[])
    tic=time.monotonic();log={}
    print('equal fit',src,len(X),len(keys),quota,flush=True)
    for j,(n,m,steps,mu,damp,unused) in enumerate(plans):
        eps=max(2.e-7,1.e-5*10**(-max(0,j-1)))
        R,h=fit.batch(X,I,S,n,m,steps,mu,damp,eps)
        assert np.all(h[:,30]==(9*steps+1)),np.unique(h[:,30])
        rec['calls_per_model']+=9*steps+1
        log['part'+str(j)]=np.column_stack([sel,group,R,h[:,26:31]])
        ix=np.argsort(R,kind='stable')
        rec['stages'].append(dict(n=n,m=m,steps=steps,calls=int(h[:,30].sum()),winner=float(R[ix[0]]),
             elapsed=time.monotonic()-tic))
        print('stage',j,len(X),rec['stages'][-1],flush=True)
        np.savez_compressed('runs/'+tag+'_ledger.npz',**log)
        tmp=Path('models/'+tag+'_stage.npz')
        np.savez_compressed(tmp,z=X[ix],I=I[ix],s=S[ix],idx=sel[ix],group=group[ix],cost=R[ix],meta=h[ix],done=j+1)
        tmp.replace('models/'+tag+'.npz')
    wins=[]
    for k in keys:
        ids=ix[group[ix]==k];a=ids[0]
        row=cfg['runs'][k]
        assert len(ids)==quota and row['group']==k
        wins.append(dict(group=k,key=row['key'],method=row['mode'],row=int(np.flatnonzero(ix==a)[0]),
                count=quota,calls=quota*rec['calls_per_model'],best=float(R[a]),slack=float(h[a,27]),
                below_005=int(sum(R[ids]<.005)),pair=[names[v]for v in I[a]],slot=int(S[a])))
    rec['arms']=wins
    rec['checks']=fit.assess(X[ix],I[ix],S[ix],[r['row']for r in wins],len(wins))
    rec['elapsed']=time.monotonic()-tic
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
    print('per arm',rec['calls_per_model']*quota,'best',min(row['best']for row in wins),flush=True)
def atlas(tag='d5_atlasG',anchors='d5_bestApex,mix2',reserve='280',sample='0',quota='112',methods='direct,first,exact,lat,cubic,red,blue,zero'):
    assert not host
    assert tag.startswith('d5_') and not Path('models/'+tag+'.npz').exists()
    trial_fc(tag+'Test','11000')
    sweep_fc(tag,anchors,sample,reserve,'9741',methods,'-1','1','0')
    equal(tag,tag+'Equal',int(quota))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
