"""Paired search on the SAME candidates and fixed per-stage allowances.
The physical comparison run, scaled run and each auxiliary continuation
have exactly the same objective at their endpoint."""
from d5_allstop import *
from d5_stationary import ranks
from d5_fit import assess
paths={
    'direct':[(1.,1.)]*4,
    'matched':[(0.,1.),(.42,1.),(.8,1.),(1.,1.)],
    'large':[(1.24,1.),(1.14,1.),(1.06,1.),(1.,1.)],
    'hue':[(.08,.35),(.45,.6),(.85,.8),(1.,1.)],
    'strong':[(.05,2.),(.52,1.6),(.87,1.31),(1.,1.)],
    'reverse':[(.98,.05),(1.08,.45),(1.04,.85),(1.,1.)],
    'cusp':[(1.045,1.6),(1.08,.8),(.92,.78),(1.,1.)]}
test=[(2,4,25,.55,.032),(3,4,22,.9,.013),(3,6,18,2.5,.012),(5,8,42,8.,.01)]
full=[(2,4,55,.55,.032),(3,6,36,.9,.013),(4,8,28,2.5,.012),(6,10,58,8.,.01)]
def probe(x,i,s):
    # Uniform, non-continued physical endpoint, all trial points.
    R=np.full(len(x),np.inf);slack=np.full(len(x),-np.inf)
    for j in range(len(x)):
        try:
            a,g,_=ref.trace(x[j],i[j],s[j],7,12)
        except ArithmeticError:continue
        R[j]=a@a;slack[j]=g.min()
    return R,slack
def run(src='d5_stops',tag='d5_path',quota='7',mode='test',arms='direct,matched,large,hue,strong'):
    tic=time.monotonic()
    plan=globals()[mode];gpu0=os.getenv('DEVICE_RMS')=='gpu'
    base=np.load('models/'+src+'.npz')
    assert not Path('models/'+tag+'.npz').exists()
    q=int(quota);groups=base['group'].astype(int)
    sel=np.concatenate([np.flatnonzero(groups==k)[:q or None] for k in np.unique(groups)])
    X,I,S,lab=[v[sel]for v in (base['z'],base['I'],base['s'],groups)]
    arms=arms.split(',')
    assert arms[0]=='direct'
    report=dict(src=src,tag=tag,hardware='CPU 1 core' if not gpu0 else 'GPU',method='FP64',time_start=time.time(),
            input_sha256=hashlib.sha256(Path('models/'+src+'.npz').read_bytes()).hexdigest(),arms=arms,plan=plan,
            quota=q,starts=len(X),trajectories={},comparisons={})
    if gpu0:
        import cupy as cp
        report['hardware']=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
        report['duty']=float(os.environ['RMS_DUTY'])
    store=[]
    for j,branch in enumerate(arms):
        x=X.copy(order='C');log=[];tr=paths[branch]
        for l,((E,beta),(n,m,steps,mu,damp)) in enumerate(zip(tr,plan)):
            T=time.monotonic()
            rm=[];info=[]
            for h in range(0,len(x),768):
                a=slice(h,h+768)
                z,y=fit(x[a],I[a],S[a],E,beta,n,m,steps,mu,damp,
                        limit=.9,eps=1.e-6 if l>=2 else 1.e-5,on_gpu=gpu0)
                rm.extend(z);info.extend(y)
            cost=np.array(rm);y=np.array(info);rank=np.argsort(cost)
            top=rank[0]
            data=dict(E=E,beta=beta,best_cost=float(cost[top]),valid=int(sum(cost<1.e8)),slack=float(y[top,27]),
               elapsed=time.monotonic()-T,allocated=int(len(X)*(1+(9+int(4 in S))*steps)),invocations=int(y[:,30].sum()))
            print(branch,l,len(X),data['best_cost'],data['valid'],round(data['elapsed'],3),flush=True)
            log.append(data)
        R,g=probe(x,I,S)
        ok=(g>=-2.e-7)&(cost<1.e6)
        f=np.where(ok,R,np.inf)
        safe=np.where(np.isfinite(f),f,1.e20)
        best=int(np.argmin(safe))
        top=np.argsort(np.where(ok,R,cost+10.))
        d=dict(stages=log,valid=int(sum(ok)),eligible_proxy=float(safe[best]),best_index=int(sel[best]),
            cost=float(cost.min()),pair=[names[k]for k in I[best]],stop=int(S[best]),below005=int(sum(f<.005)),
            rows=assess(x,I,S,top[:8]))
        report['trajectories'][branch]=d
        if j==0:
            comp=cost.copy();ref0=f.copy()
        else:
            common=np.isfinite(f)&np.isfinite(ref0)
            report['comparisons'][branch]=dict(margin=1.e-8,valid_both=int(sum(common)),paired_wins=int(sum((f+1.e-8<ref0)&common)),
                paired_losses=int(sum((f>ref0+1.e-8)&common)),valid_this_only=int(sum(np.isfinite(f)&(~common))),
                valid_direct_only=int(sum(np.isfinite(ref0)&(~common))),cost_wins=int(sum(cost+1.e-8<comp)),cost_losses=int(sum(comp+1.e-8<cost)))
        print('physical',branch, d['eligible_proxy'],d['pair'],d['stop'],d['valid'],flush=True)
        store.append((x,I,S,lab,sel,np.full(len(I),j),cost,R,g,y))
        report['elapsed']=time.monotonic()-tic
        dest=Path('runs/'+tag+'_scratch.npz')
        data=dict(zip('z I s group idx branch cost dense slack meta'.split(),[np.concatenate(u)for u in zip(*store)]))
        np.savez_compressed(dest,**data);dest.replace('runs/'+tag+'_all.npz')
        Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
    inds=np.argsort(data['cost'])
    np.savez_compressed('models/'+tag+'.npz',**{key:y[inds]for key,y in data.items()})
if __name__=='__main__':run(*sys.argv[1:])

