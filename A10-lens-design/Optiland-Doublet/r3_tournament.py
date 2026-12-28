"""Matched glass proposal budgets. Each arm receives exactly the same
shape update kernels, trial counts and dense verification slots. Construction
and host latencies are recorded separately. No score from the full atlas is
read here, even when it exists on disk."""
from r3_physical import *
from r3_hull_replay import propose,stars,complete
from r3_glass import unique


ARMS=('joint','spread','sample','pairs')
SEED=414925
STEPS=((2,4.,10),(3,20.,10),(4,500.,8),(5,4000.,6))


def schedule_cost(a,b,dense=512):
    w=[(n+1)*9*u*v for n,(u,v),*other in SCHEDULE]
    return dict(stage1=a,stage2=b,finalists=dense,gradient_slots=(a+b)*w[0]+dense*sum(w[1:]),
              terminal_slots=dense*9270,polish_count=32,polish_schedule=STEPS)


def execute(key,tag,arm,seed=SEED,retain=512,exchange=4):
    assert arm in ARMS and retain>=32
    t=time.monotonic()
    rev=base_order(key);P=pairs(rev)
    m=np.arange(len(unique),dtype=np.int32)
    z,i,_=propose(m,arm if arm!='pairs' else 'joint',seed)
    B=exchange*(len(m)-len(z))
    if arm=='joint':
        # A content check on the selected vertex set only; no lens scores.
        d=read('runs/r3support.json');f=Path('runs/r3support.npz')
        assert d['hash']==sha256(f.read_bytes()).hexdigest()
        assert np.array_equal(np.load(f)['selected'],unique[z])
    if arm=='pairs':
        idx=np.random.default_rng(seed).choice(len(P),size=len(i)+B,replace=False).astype(np.int32)
        i=idx[:len(i)]
    prep=time.monotonic()-t
    t0=time.monotonic()
    def entry(k):
        x,g,fl=launch(key,P[k],0)
        n,grid,penalty,lam,cap=SCHEDULE[0]
        h=steps(x,g,n,grid,penalty,lam,cap)
        x=x.get()
        val=h[:,9].get()
        assert np.all(np.isfinite(val))
        return x,val
    x,y=entry(i)
    t1=time.monotonic()
    if arm=='pairs':second=idx[len(i):];anchors=np.array([],np.int32)
    else:second,anchors=stars(m,z,i,y,P,exchange)
    prep2=time.monotonic()-t1
    t2=time.monotonic()
    z1,y1=entry(second)
    t3=time.monotonic()
    idx=np.r_[i,second];V=np.r_[y,y1]
    assert len(np.unique(idx))==len(idx) and len(second)==B
    h=np.lexsort((idx,V))[:retain]
    keep=idx[h];u=cp.asarray(np.vstack((x,z1))[h])
    q=cp.asarray(G[P[keep]])
    for cfg in SCHEDULE[1:]:steps(u,q,*cfg)
    w,c,v,live=full_gpu(u,P[keep])
    assert live.sum()>=32
    merit=np.where(live,c+np.maximum(0.,v)**2*1.e4,np.inf)
    select=np.lexsort((keep,merit))[:32]
    t4=time.monotonic()
    p=P[keep[select]]
    slots=np.full(len(select),10,dtype=np.int32)
    best,r,vi=opt(w[select],p,slots,list(range(7)),STEPS,eps=3.e-6)
    assert np.isfinite(r).all()and np.isfinite(vi).all()
    sort=np.lexsort((keep[select],r+np.maximum(vi,0.)*2.e7))
    assert vi[sort[0]]<=0. and np.max(abs(best[:,8]-.999997))<2.e-10
    t5=time.monotonic()
    path=Path('runs/'+tag+'.npz')
    np.savez_compressed(path,initial=z,candidate=idx,stage1=V,centres=anchors,keep=keep,dense=w,score=c,violation=v,
        valid=live,chosen=keep[select][sort],z=best[sort],rms=r[sort],final_v=vi[sort],pair=p[sort])
    doc=dict(tag=tag,key=key,order=rev,pair_hash=digest(P),file=sha256(path.read_bytes()).hexdigest(),
        kernel=sha256(source().encode()).hexdigest(),schedule=SCHEDULE,arm=arm,seed=seed,vertices=len(z),
        budget=schedule_cost(len(i),B,retain),proposal=[prep,prep2],search=[t1-t0,t3-t2,t4-t3,t5-t4],
        elapsed=t5-t,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        successful=int((vi<=0.).sum()),best=float((r[sort[0]]/20.)**2),best_glass=[names[k]for k in p[sort[0]]])
    path.with_suffix('.json').write_text(json.dumps(doc,indent=2)+'\n')
    print(tag,arm,key,len(idx),doc['successful'],doc['best'],doc['best_glass'],round(doc['elapsed'],3))


def run(tag,*keys):
    assert keys
    module() # precompile the analytic Jacobian
    # Exercise all grid kernels once. No output of this warm-up enters
    # any comparison or feeds the choice of shape or glass.
    key=keys[0];P=pairs(base_order(key))
    i=np.tile(load(key)[1],(32,1));z,g,fl=launch(key,i)
    for n,grid,*rest in SCHEDULE:steps(z,g,2,grid,*rest)
    w,c,v,l=full_gpu(z,i)
    opt(w,i,np.full(len(i),10,np.int32),list(range(7)),[(k,mu,1)for k,mu,count in STEPS])
    for j,k in enumerate(keys):
        for a in np.roll(np.arange(len(ARMS)),j):
            arm=ARMS[a]
            label=tag+'_'+str(j)+'_'+arm
            if Path('runs/'+label+'.json').exists():
                d=read('runs/'+label+'.json')
                assert d['key']==k and d['seed']==SEED+j and d['arm']==arm and d['kernel']==sha256(source().encode()).hexdigest()
                assert d['file']==sha256(Path('runs/'+label+'.npz').read_bytes()).hexdigest()
                print(label,'reuse')
                continue
            execute(k,label,arm,SEED+j)


if __name__=='__main__':run(*sys.argv[1:])

