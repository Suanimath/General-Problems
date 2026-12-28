"""Adaptive spectral recourse with discrete tree pricing and exact feasible means.

Optimize geometry and an actual distribution of 6-tuples. At every stage
true rays see the barycentre (a proposal only). The variance penalty is
zero exactly at one physical catalogue tuple, even for correlated shifts.
"""
from p4_forest import *
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
import clarabel as cb
import warnings

def marginal(h,lib=catalogue):
    D=V[lib]-h
    d=np.sum(D*D,axis=1)
    j=np.argmin(d)
    if d[j]<1.e-20:return np.array([lib[j]]),np.ones(1)
    scale=np.maximum(np.std(D,axis=0),1.e-4)
    A=np.column_stack([D/scale,np.ones(len(lib))]).T
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p=linprog(d,A_eq=A,b_eq=[0.,0.,0.,1.],method='highs-ds',
              options=dict(threads=1,primal_feasibility_tolerance=2.e-8,dual_feasibility_tolerance=1.e-9))
    if not p.success:raise ArithmeticError(p.message)
    j=p.x>1.e-11
    w=p.x[j];w/=w.sum()
    assert np.max(abs(w@D[j]))<2.e-7
    return np.asarray(lib)[j],w

def couple(v):
    # Quantile coupling produces a feasible support of size at most 19.
    marg=[marginal(h)for h in v[-18:].reshape(6,3)]
    C=[np.cumsum(w) for I,w in marg]
    y=np.unique(np.clip(np.hstack([0.,1.]+[c[:-1]for c in C]),0.,1.))
    u=.5*(y[:-1]+y[1:]);w=np.diff(y)
    mask=w>1.e-13
    I=np.stack([p[np.searchsorted(c,u[mask])] for c,(p,_) in zip(C,marg)],1)
    w=w[mask];w/=w.sum()
    assert max(abs(w@glass(I)-v[-18:]))<2.e-7
    return I,w


def qp_step(N,q,D,g,I,x,M,beta,eta):
    n=len(N);m=len(I);p=len(g)
    Y=glass(I)-x
    G=np.zeros((19+m+p,n+m+p))
    G[:18,:n]=-N[-18:]
    G[:18,n:n+m]=Y.T
    G[18,n:n+m]=1.
    G[19:19+m,n:n+m]=-np.eye(m)
    G[-p:,:n]=-D
    G[-p:,-p:]=-np.eye(p)/eta
    b=np.r_[np.zeros(18),1.,np.zeros(m),g]
    cost=np.r_[q,beta*quadratic(Y,M),np.zeros(p)]
    Q=np.r_[np.ones(n),np.zeros(m),np.ones(p)]
    options=config();options.tol_feas=3.e-10
    a=cb.DefaultSolver(csc_matrix(np.diag(Q)),cost,csc_matrix(G),b,
       [cb.ZeroConeT(19),cb.NonnegativeConeT(m+p)],options).solve()
    if str(a.status)not in ('Solved','AlmostSolved'):raise ArithmeticError(str(a.status))
    v=np.asarray(a.x);mu=np.asarray(a.z)
    w=np.maximum(v[n:n+m],0.)
    w/=w.sum()
    dx=N@v[:n]
    slack=b-G@v
    stat=Q*v+cost+G.T@mu
    err=max(float(abs(stat).max()),float(abs(slack[:19]).max()),float(-slack.min()),
        float(np.max(abs(mu*slack))),float(-mu[19:].min()))
    if err>2.e-6:raise ArithmeticError(str(err))
    dx[-18:]=w@Y
    return dx,w,mu,float(a.obj_val),err

def master(J,r,A,g,scale,lm,I,x,prices,beta,eta,budget=24):
    # Solve the restricted QP, then dual-price over all catalogue tuples.
    R=np.linalg.qr(np.vstack((J.T,np.diag(np.sqrt(lm)*scale))),mode='r')
    N=solve_triangular(R,np.eye(len(R)))
    q=(J@r)@N;D=A@N
    known={tuple(i)for i in I}
    hist=[];gifts=[]

    for _ in range(budget):
        S=np.asarray(sorted(known))
        d,w,mu,val,err=qp_step(N,q,D,g,S,x,prices.M,beta,eta)
        p,t,b=prices.run(x,mu[:18],beta,keep=5)
        gap=p[0]+mu[18]
        hist.append([len(S),val,err,float(gap)])
        gifts.extend([tuple(k) for k in t[:2]])
        if gap>=-2.e-8:break
        insert=[tuple(c)for c,a in zip(t,p)if a+mu[18]<gap*.30 and tuple(c)not in known][:6]
        if not insert:break
        known.update(insert)
    return d,S,w,hist,gifts

def interpolate(I,w,S,u,t):
    init={tuple(a):float(b)for a,b in zip(I,w)}
    z=(1.-t)*np.array([init.get(tuple(a),0.)for a in S])+t*u
    assert abs(z.sum()-1.)<3.e-7
    mask=z>1.e-10
    return S[mask],z[mask]/z[mask].sum()

def compress(I,w,M):
    """Caratheodory reduction in 18 mean coordinates and one cost.

    QR on a weighted support block finds changes in weights which
    preserve all 20 moments including total mass. Repeated elimination
    stabilizes mixed stages with thousands of nearly redundant columns.
    """
    if len(I)<=20:return I,w
    Y=glass(I)-np.tile(CENTER,6)
    A=np.column_stack((np.ones(len(Y)),Y,quadratic(Y,M)))
    target=w@A
    indices=np.arange(len(I))
    q=w.copy()
    while len(indices)>20:
        active=indices[:21]
        Q=np.linalg.qr(A[active],mode='complete')[0]
        d=Q[:,-1]
        positive=d>1.e-10
        ratio=q[active[positive]]/d[positive]
        k=ratio.argmin()
        q[active]-=ratio[k]*d
        q[active[positive][k]]=0.
        indices=indices[q[indices]>1.e-14]
    q=q[indices];q/=q.sum()
    assert np.max(abs(q@A[indices]-target))<2.e-9
    return I[indices],q

def value(v,I,w,M,beta,r,g,eta):
    y=glass(I)-v[-18:]
    if np.max(abs(w@y))>1.e-7:raise ArithmeticError('off hull')
    return .5*merit(r,g,eta)+beta*float(w@quadratic(y,M))

def optimize(prices,F,v,I,w,sequence,cycles=10,budget=18,eta=10.):
    c=qc.free
    assert np.array_equal(c[-18:],np.arange(25,43))
    scale=qc.metric[c]
    lm=.00012;t0=time.monotonic()
    arch=[];hist=[];counts=[0,0]
    for j,beta in enumerate(sequence):
        end=[];found=set();proposed=set()
        for it in range(cycles):
            counts[0]+=1
            z=F(optical(v),44,5)
            if z is None:raise ArithmeticError('lost anchor')
            U,K=z
            r,g=U[0],K[0];J=pullback(U,v)[c];A=pullback(K,v)[c].T
            start=value(v,I,w,prices.M,beta,r,g,eta)

            success=False
            for retry in range(5):
                try:
                    d,S,u,log,donate=master(J,r,A,g,scale,lm,I,v[-18:],prices,beta,eta,budget)
                except ArithmeticError:
                    lm*=6.
                    continue
                rec=dict(retry=retry,damp=lm,before=start,work=log,step=0.)
                end.append(rec)
                found.update(tuple(i)for i,p in zip(S,u)if p>5.e-5)
                proposed.update(donate)
                for step in [1.,.5,.2,.06]:
                    R,q=interpolate(I,w,S,u,step)
                    y=v.copy();y[c]+=step*d;y[-18:]=q@glass(R)
                    trace=F(optical(y),1,5)
                    counts[1]+=1
                    if trace is None:continue
                    L,D=trace
                    loss=value(y,R,q,prices.M,beta,L[0],D[0],eta)
                    if loss<start-1.e-12:
                        v=y
                        I,w=compress(R,q,prices.M)
                        v[-18:]=w@glass(I)
                        lm=max(1.e-8,lm*(.39 if step>.75 else 1.5))
                        success=True
                        rec.update(step=step,after=loss)
                        break
                if success:break
                lm*=5.
            if not success or start-loss<2.e-9:break
        lm=min(lm,.00012)
        L,D=F(optical(v),1,5);counts[1]+=1
        # Rank proposed pairs by *joint* Mahalanobis distance in the
        # precision used by this arm. Save distinct ordered 6-tuples.
        found.update(map(tuple,I))
        idx=np.asarray(sorted(found|proposed))
        d=quadratic(glass(idx)-v[-18:],prices.M)
        use=np.argsort(d)[:64]
        rep=quadratic(glass(I)-v[-18:],prices.M)
        arch.append((v.copy(),idx[use],d[use],I.copy(),w.copy()))
        rms=float(np.linalg.norm(L[0]))
        active=int(w.argmax())

        hist.append(dict(stage=j,beta=beta,variance=float(rep@w),rms=rms,slack=float(D[0].min()),
              mass=float(w[active]),active=len(w),real_candidate=I[active].tolist(),new=len(proposed),calls=prices.calls,
              elapsed=time.monotonic()-t0,trace=counts.copy(),steps=end))
        print(j,'beta',round(beta,7),'rms',round(rms,9),'var',round(float(rep@w),7),
            len(w),round(float(max(w)),4),prices.calls,round(time.monotonic()-t0,2),desc(I[active]),flush=True)
    return hist,arch

def run(src='p4Long:2',dst='p4MF',flavor='mi',exponent='.6',mix='.07',n='12',cycles='9',scale='1.',level='7',cap='17',origin='auto'):
    tic=time.monotonic()
    x,i=load_root(src)
    v=constrain(raw(x),product)
    I,w=couple(v)
    v[-18:]=w@glass(I)
    data=response(src if origin=='auto' else origin)
    Q,E,meta=tree(data['Q'][:-1,:-1],float(exponent),flavor,float(mix))
    price=Pricer(Q,E)
    print('tree',src,E,'flavor',flavor,'coupled',len(I),flush=True)
    seq=np.geomspace(.00009,2.,int(n))*float(scale)
    hist,A=optimize(price,rays(int(level)),v,I,w,seq,int(cycles),int(cap))
    archive={}
    for j,(u,K,d,S,p)in enumerate(A):
        loss=hist[j]['rms']**2+100.*min(hist[j]['slack'],0.)**2
        for k,g in zip(K,d):
            t=loss+.9*g
            old=archive.get(tuple(k))
            if old is None or t<old[0]:archive[tuple(k)]=(float(t),j)
    order=sorted(archive,key=lambda k:archive[k][0])
    X=np.stack([optical(a[0])for a in A]);tag=np.array([archive[k][1]for k in order])

    B=[(j,k,v)for j,a in enumerate(A)for k,v in zip(a[3],a[4])]
    stages,tuples,weights=map(np.asarray,zip(*B))
    np.savez('models/'+dst+'.npz',x=X,I=np.array([row['real_candidate'] for row in hist]),ids=order,seed=tag,
       cost=[archive[k][0]for k in order],M=Q,stage=stages,atoms=tuples,weights=weights,src=src)
    report=dict(src=src,history=hist,tree=meta,mean_count=len(I),candidates=len(order),elapsed=time.monotonic()-tic,
        price_calls=price.calls,price_seconds=price.seconds,gpu_seconds=price.gpusec,
        device=price.cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    save('runs/'+dst+'_forest.json',report)
    print('stored',dst,len(order),price.calls,price.gpusec,report['elapsed'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])

