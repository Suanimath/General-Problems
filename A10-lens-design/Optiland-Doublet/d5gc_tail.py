"""Guarded single-core resumption for d5_equalseed.equal under d5gc_ tags.
Hashes both the kernel and each stage input. Invalidated or partial blocks
cannot be reused as a completed stage. No CUDA dependency.
"""
from d5_chordcam import *
import d5_equalseed as eq

def resume(src,tag,quota,mode,expected,sides,chunk=32):
    assert host and src.startswith('d5gc_') and tag.startswith('d5gc_')
    record=Path('runs/'+tag+'.json')
    assert tag!=src and not record.exists()
    d=Path('runs/'+tag+'_blocks');d.mkdir(exist_ok=True)
    source=Path('models/'+src+'.npz')
    cfg=dict(src=src,source_digest=hashlib.sha256(source.read_bytes()).hexdigest(),
             quota=quota,mode=mode,expected=expected,sides=sides,chunk=chunk,
             solver=hashlib.sha256(cpusource().encode()+G.tobytes()).hexdigest())
    ck=d/'config.json'
    if ck.exists():assert json.loads(ck.read_bytes())==cfg
    else:ck.write_text(json.dumps(cfg,indent=2)+'\n')
    previous=Path('models/'+tag+'.npz')
    if previous.exists():previous.replace(d/'previous_pass.npz')
    stage=[];hist=[]
    raw=eq.fitcpu
    def block(X,I,S,n,m,k,mu,damp,eps,variant):
        j=len(stage);assert tuple(paired[j][:5])==(n,m,k,mu,damp)
        stage.append([n,m,k])
        settings=(ck.read_bytes()+repr([n,m,k,mu,damp,eps,variant,j]).encode()+nodes(n,m).tobytes())
        a=np.empty(len(X));b=np.empty((len(X),32));c=np.empty((len(X),8),np.int32)
        for start in range(0,len(X),chunk):
            sl=slice(start,start+chunk);p=d/('stage%02d_%08d.npz'%(j,start))
            f=hashlib.sha256(settings+X[sl].tobytes()+I[sl].tobytes()+S[sl].tobytes()).hexdigest()
            if p.exists():
                with np.load(p)as r:
                    assert str(r['key'])==f
                    a[sl],b[sl],c[sl],X[sl]=[r[v]for v in ('a','b','c','x')]
            else:
                tic=time.process_time()
                a[sl],b[sl],c[sl]=raw(X[sl],I[sl],S[sl],n,m,k,mu,damp,eps,variant)
                dt=time.process_time()-tic
                tmp=p.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,key=f,a=a[sl],b=b[sl],c=c[sl],x=X[sl],cpu_seconds=dt)
                tmp.replace(p)
            assert np.all(b[sl,30]==9*k+1)
            with np.load(p)as r:sec=float(r['cpu_seconds'])
            hist.append([str(p),hashlib.sha256(p.read_bytes()).hexdigest(),sec])
        return a,b,c
    try:
        eq.fitcpu=block
        eq.equal(src,tag,quota,mode,expected,sides)
    finally:eq.fitcpu=raw
    desc=json.loads(record.read_bytes())
    assert desc['per_arm']*int(expected)==sum(s['calls']for s in desc['stages'])
    desc.update(uninterrupted_wall=False,fit_cpu_seconds=sum(h[2]for h in hist),blocks=hist,
                config=cfg,elapsed_note='Wall clock measures the final process only, including thermal pauses.')
    record.write_text(json.dumps(desc,indent=1)+'\n')
