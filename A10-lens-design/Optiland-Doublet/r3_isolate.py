"""Test discovery with exactly one earlier prescription in a fresh directory.

Only the initial lens, numerical glass data and standalone source are copied.
The original competition package and any other model are absent. No exterior
file is used to specify the pair, evaluate the endpoint or decide the degree.
"""
from pathlib import Path
import os,sys,subprocess,tempfile,shutil,json,hashlib


def run(anchor,name):
    from r3_implicit import train,loadmap,Profile,UNITS,coordinates,move
    from r3_residual import fit,Ranker,cp
    from r3_direction import directional
    from base import G,names,load,V
    from project import allpairs
    import numpy as np,time
    start=time.monotonic()
    fs=100.9999999998
    assert [p.name for p in Path('models').glob('*.json')]==[anchor+'.json']
    allowed=sorted(str(t) for t in Path('.').rglob('*') if t.is_file())
    manifest={t:hashlib.sha256(Path(t).read_bytes()).hexdigest()for t in allowed}
    tag='local'
    train(anchor,tag,4,3)
    model=loadmap(tag)
    R,Z,stats=fit(tag,model)
    P=allpairs()
    if V[model['ref'][0]]>V[model['ref'][1]]:P=P[:,::-1]
    P=P.astype(np.int32,order='C')
    ranker=Ranker(model,R)
    score=ranker.score(P)
    assert np.all(np.isfinite(score))
    # Freeze the minimizer of the predicted image norm. This is the only
    # selection. Even the winner has not been sent through the real tracer.
    order=np.argsort(score,kind='stable')
    target=P[order[0]];a=G[target]
    print('chosen',target,[names[k]for k in target])
    known=load(anchor)[1]
    print('shared identities',len(np.intersect1d(target,known)))
    u0=coordinates(G[known])
    u1=coordinates(a)
    diff=(u1-u0)/UNITS
    n=max(1,int(np.ceil(np.linalg.norm(diff)/.55)))
    v=diff/n
    profile=Profile(anchor,4,cp,focal_length=fs)
    entries=[];endpoints=[];perturb=[]
    for j in range(n):
        center=u0+UNITS*v*j
        profile.u0=center
        init=profile.initialize()
        k=12 if j==n-1 else 5
        series0=[profile.x0,v@profile.coef[1]]
        seq=[]
        for radius,count in [(.72,28),(.61,32)]:
            a0=series0.copy()
            for l in range(2,k+1):
                delta,_=directional(profile,v,a0,l,radius,count)
                a0.append(delta)
            seq.append(np.array(a0))
        diff0=np.max(abs(seq[0]-seq[1]),axis=1)
        modelx=np.cumsum(seq[0],axis=0)
        print('segment',j+1,'degree',k,'norm',np.linalg.norm(v),'max contour diff',max(diff0))
        profile.x0=modelx[-1].copy()
        assert np.all(np.isfinite(modelx))
        entries.append(dict(segment=j+1,center_fraction=j/n,degree=k,checks=init,
            latest_sampling_fraction=(j+.72)/n,term_norm=np.max(abs(seq[0]),axis=1).tolist(),
            contour_check=diff0.tolist()))
        endpoints.append(profile.x0)
        if j==n-1:perturb=seq
    # Only algebra from here. Export numerical coordinates, never score
    # the selected design inside this experiment.
    w,_=move(modelx,np.tile(a,(len(modelx),1,1)),profile.n,np)
    z=np.column_stack((w,np.full(len(w),.5),np.full(len(w),fs-100.)))
    meta=dict(anchor=anchor,source_materials=[names[k]for k in known],selected=[names[k]for k in target],
        selected_position=int(order[0]),pair_count=len(P),selected_estimate_um=float(score[order[0]]),
        pair_sha256=hashlib.sha256(P.tobytes()).hexdigest(),anchor_problem_f=fs,rank_training=stats,
        nearest_candidates=[[names[k]for k in P[h]]for h in order[:8]],segments=entries,
        continuation_labels=profile.fun.rays,rank_forward=stats['fit_rays']+stats['adjoint_rays'],
        total_forward=stats['fit_rays']+stats['adjoint_rays']+profile.fun.rays,
        reverse_labels=stats['adjoint_rays']+profile.fun.rays,elapsed=time.monotonic()-start,
        device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),inputs=manifest)
    np.savez_compressed('models/'+name+'_blind.npz',z=z,pair=target,segments=endpoints,coeff=perturb)
    Path('runs/'+name+'_blind.json').write_text(json.dumps(meta,indent=2,default=int)+'\n')
    print('forward',meta['total_forward'],'adjoint',meta['reverse_labels'],'seconds',meta['elapsed'])


def isolate(anchor,name):
    src='''base.py r2_extended.py r2_path.py r3_stationary.py r3_glass.py
        r3_adjoint.py r3_implicit.py r3_residual.py r3_exchange.py r3_transport.py
        r3_pencil.py r3_direction.py r3_isolate.py duty.py atlas.py gpu.py project.py
        model.cpp r3_transport.cu first.py glass.json excluded.json runs/r2_qualify.json'''.split()
    src.append('models/'+anchor+'.json')
    with tempfile.TemporaryDirectory(prefix='r3-discovery-')as directory:
        dst=Path(directory)
        for key in src:
            p=dst/key;p.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(key,p)
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
        # In a split Python installation NumPy and CuPy can live outside
        # site-packages. Only permit the CuPy distribution on PYTHONPATH.
        import importlib.util
        gpu_root=Path(importlib.util.find_spec('cupy').origin).parents[1].resolve()
        assert gpu_root!=Path.cwd() and not (gpu_root/'models').exists()
        env['PYTHONPATH']=str(gpu_root)
        subprocess.run([sys.executable,'-u','r3_isolate.py','inside',anchor,name],env=env,cwd=dst,check=True)
        for rel in ['models/'+name+'_blind.npz','runs/'+name+'_blind.json']:
            shutil.copyfile(dst/rel,rel)


def validate(name):
    from r3_compare import export,save,audit,G,names,np
    q=np.load('models/'+name+'_blind.npz')
    z=q['z'][-1];j=q['pair']
    info=json.loads(Path('runs/'+name+'_blind.json').read_text())
    assert info['selected']==[names[v]for v in j]
    assert all(seg['latest_sampling_fraction']<1. for seg in info['segments'])
    assert [k for k in info['inputs']if k.startswith('models/')]==['models/'+info['anchor']+'.json']
    save(name,z,j,10,5,0.)
    export(name)
    if json.loads(Path('models/'+name+'.report.json').read_text())['eligible']:audit(name)


if __name__=='__main__':
    if sys.argv[1]=='inside':run(*sys.argv[2:])
    elif sys.argv[1]=='eval':validate(sys.argv[2])
    else:isolate(*sys.argv[1:])
