"""Reprice every open lens when an element is fixed. The last two
discrete Glasses are solved by a complete Mahalanobis nearest-neighbor
join. The prefix budget is recorded, so a truncated tree cannot be
mistaken for a global result on the quadratic or on real optics.
"""
from r5_panel import *
from scipy.spatial import cKDTree
def condition(Q,X,choices):
    # Return exactly the *same* objective on a smaller product.
    fixed=np.flatnonzero(choices>=0);rem=np.flatnonzero(choices<0)
    M=np.zeros((len(Q),3*len(rem)+1))
    M[columns(rem),np.arange(3*len(rem))]=1.
    M[-1,-1]=1.
    M[columns(fixed),-1]=X[fixed,choices[fixed]].reshape(-1)
    E=M.T@Q@M
    return (E+E.T)*.5,X[rem],rem
def dual_costs(Q,X,amt=.945):
    L,y,t,lb,report=factor(Q,X,amt,True)
    out=np.empty_like(t)
    for a in range(len(X)):
        others=np.delete(np.arange(len(X)),a)
        P=decompose(L,[a,*others])[:,:3]
        residual=X[a]@(L[3*a:3*a+3]@P)-(y@P)
        out[a]=lb+t[a]+sum3(residual)
    return lb,out,report
def join(Q,X,top):
    # Keeping i, j, 1, the second block's Cholesky factor makes the
    # conditional optimum a nearest-neighbor problem in three dimensions.
    n,m=map(len,X)
    D=Q[3:6,3:6]
    B=np.linalg.cholesky(D)
    Y=X[1]@B
    M=np.column_stack([X[0],np.ones(n)])
    i=[0,1,2,6]
    W=M@Q[i,3:6]@np.linalg.inv(B.T)
    g=np.einsum('ij,ij->i',M@Q[np.ix_(i,i)],M)-sum3(W)
    # A complete first-neighbor pass gives cheap upper bounds for the
    # k best pairs. All need >1 neighbor only below that threshold.
    tree=cKDTree(Y)
    d,j=tree.query(-W,k=1)
    u=d*d+g
    z=np.argsort(u,kind='stable')[:top]
    if top<n:
        # Ties can use an arbitrary set of k first indices.
        assert np.max(u[z])<=np.partition(u,top-1)[top-1]+1.e-12
    k=min(m,top)
    if k==1:q=j[z,None];v=u[z,None]
    else:
        dist,q=tree.query(-W[z],k=k)
        v=dist*dist+g[z,None]
    a,b=np.unravel_index(np.argsort(v.ravel(),kind='stable')[:top],v.shape)
    ix=np.column_stack([z[a],q[a,b]]);val=evaluate(Q,X,ix)
    assert np.max(abs(val-v[a,b]))<1.e-8*(1.+max(val))
    return val,ix
def childrank(candidates,rem,tau,policy,priority):
    if policy=='few':
        d=candidates-candidates.min(1,keepdims=True)
        return int(np.argmin(np.exp(-np.minimum(d/tau,50.)).sum(1)))
    if policy=='high':return int(np.argmax(candidates.min(1)))
    if policy=='order':
        for a in priority:
            j=np.flatnonzero(rem==a)
            if len(j):return int(j[0])
    raise ValueError(policy)
def adaptive(Q,X,beam=16,leaves=24,top=72,amount=.94,policy='few',priority=(1,5,4,2,0,3),tau=.0006,fanout=0):
    n=len(X);branches=[(np.full(n,-1,int),-np.inf)]
    first=-np.inf;discard=np.inf;counts=[];passes=0;fallback=0
    for depth in range(n-2):
        go=[];logs=[]
        for p,(ids,prev) in enumerate(branches):
            E,Y,R=condition(Q,X,ids)
            lb,prices,info=dual_costs(E,Y,amount)
            if not depth:first=lb
            vals=np.maximum(prices,prev)
            # Re-use all parent lower bounds on every child.
            a=childrank(prices,R,tau,policy,priority)
            j=R[a];v=vals[a]
            nask=min(fanout if fanout else beam,len(v))
            for r in np.argsort(v,kind='stable')[:nask]:
                u=ids.copy();u[j]=r;go.append((u,float(v[r])))
            if nask<len(v):discard=min(discard,np.partition(v,nask)[nask])
            logs.append((lb,v.min(),j,nask))
            passes+=info['rounds']
            if info['gap']>1.e-7:fallback+=1
        go.sort(key=lambda a:a[1])
        if len(go)>beam:discard=min(discard,go[beam][1])
        branches=go[:beam]
        counts.append([len(logs),len(go),len(branches),branches[0][1],branches[-1][1],
                       np.bincount(np.asarray(logs)[:,2].astype(int),minlength=n).tolist()])
    allout=[];cs=[]
    for ix,lower in branches:
        E,Y,R=condition(Q,X,ix)
        vals,inv=join(E,Y,leaves)
        if lower>vals.min()+1.e-8:raise ValueError((lower,vals.min()))
        if leaves<len(Y[0])**2:discard=min(discard,vals.max())
        J=np.tile(ix,(len(vals),1));J[:,R]=inv
        allout.append(J);cs.append(vals)
    U=np.concatenate(allout);cost=np.concatenate(cs)
    s=np.argsort(cost,kind='stable')[:top]
    c=cost[s];r=U[s]
    err=np.max(abs(c-evaluate(Q,X,r)))
    assert err<1.e-8*(1.+max(c)) and len(np.unique(r,axis=0))==len(r)
    meta=dict(policy=policy,amount=amount,beam=beam,leaves=leaves,top=top,fanout=fanout,trace=counts,rounds=passes,
       uncertain=fallback,bound=float(first),head=float(c[0]),tail=float(c[-1]),err=float(err),
       discard=float(discard)if np.isfinite(discard)else None,complete=int(sum(c<=discard+1.e-13)))
    return r,c,meta

def test(tag='r5_small'):
    rng=np.random.default_rng(88842)
    err=[];margins=[];cases=0;timer=time.monotonic()
    for n,k in ((2,17),(3,6),(4,5),(5,4),(6,3)):
        for run in range(2):
            M=rng.normal(size=(39,n*3+1))*np.geomspace(1.e-4,1.,n*3+1)
            Q=M.T@M;X=rng.normal(size=(n,k,3))
            full=np.array(list(itertools.product(range(k),repeat=n)))
            v=evaluate(Q,X,full)
            if n>2:
                lo,d,info=dual_costs(Q,X)
                for a in range(n):
                    vals=np.array([v[full[:,a]==j].min() for j in range(k)])
                    margins.extend((vals-d[a]).tolist())
            for pol in ('few','order'):
                J,c,info=adaptive(Q,X,beam=k**(n-2),leaves=k*k,top=21,policy=pol)
                diff=np.max(abs(c-np.sort(v)[:len(c)]));err.append(float(diff))
                assert diff<2.e-8 and len(c)==info['complete']
                L,s,m=adaptive(Q,X,beam=3,leaves=4,top=11,policy=pol)
                t=m['complete']
                assert np.max(abs(s[:t]-np.sort(v)[:t]),initial=0.)<2.e-8
                cases+=1
    print('adaptive',cases,max(err),min(margins),time.monotonic()-timer,flush=True)
    assert min(margins)>-1.e-8
    a=sample();obs=[]
    for k in (0,3,16,19,104):
        Q,X=terms(a,k)
        for p in ('few','order'):
            I,c,r=adaptive(Q,X,beam=10,leaves=10,top=18,policy=p)
            r.update(anchor=k,best=qc.desc(a['library'][I[0]]));obs.append(r)
            print('anchor',k,p,c[0]**.5,r['complete'],r['uncertain'],time.monotonic()-timer,flush=True)
    qc.save('runs/'+tag+'.json',dict(seed=88842,fixtures=cases,errors=err,margin=min(margins),tests=obs))
def generation(tag='r5_live',src='p4rawPost',ksel='full',beam='18',top='96',modes='few,order'):
    a=sample(src)
    cfg=dict(tag=tag,src=src,ksel=ksel,beam=int(beam),top=int(top),modes=modes)
    cfg['sha256']=hashlib.sha256(Path(__file__).read_bytes()+Path('r5_decode.py').read_bytes()+Path('r5_panel.py').read_bytes()+filehash(src).encode()).hexdigest()
    ks=np.arange(len(a['Q'])) if ksel=='full' else np.array(list(map(int,ksel.split(','))))
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    t0=time.monotonic();data=[];meta=[]
    for j in ks:
        path=folder/('part%04d.npz'%j)
        if not path.exists():
            Q,X=terms(a,j);out=[];more=[]
            for t,policy in enumerate(modes.split(',')):
                ids,v,r=adaptive(Q,X,beam=int(beam),leaves=24,top=int(top),policy=policy,fanout=max(6,int(beam)//2))
                out.append(np.column_stack([np.full(len(v),j),np.full(len(v),t),v,a['library'][ids]]))
                r.update(k=int(j),mode=t);more.append(r)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,rows=np.vstack(out),info=json.dumps(more),cfg=json.dumps(cfg))
            tmp.replace(path)
        with np.load(path)as f:
            assert json.loads(str(f['cfg']))==cfg
            data.append(f['rows']);meta.extend(json.loads(str(f['info'])))
        if j%3==0:print('live',j,np.sqrt(np.min(data[-1][:,2])),time.monotonic()-t0,flush=True)
    pack_pool(tag,src,np.vstack(data),dict(config=cfg,results=meta))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
