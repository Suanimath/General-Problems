"""Six-slot spherical QP search with inequality switching at every branch.
All costs and bounds are for the local Lagrangian-SQP model only.
"""
from q4_switch import *
def build():
    subprocess.run('g++ -std=c++17 -fPIC -shared -O3 -march=native q4_pivot.cpp -o q4_pivot_core.so'.split(),check=True)
@lens.lru_cache(1)
def kernel():
    fn=ct.CDLL('./q4_pivot_core.so').q4pivot
    p=ct.c_void_p
    fn.argtypes=[p,ct.c_int,p,p,p,p,ct.c_double,p,ct.c_int,p,ct.c_int64]
    fn.restype=ct.c_int
    return fn

settings2=[(0.,0.),(0.,.0002),(.0005,.0005),(.002,.0002),(.005,.0005),(.008,.001),(.015,.001),(.024,.002),(.045,.005),
    (.002,0.),(.006,0.),(.012,0.),(.025,0.),(.05,0.),(.1,0.),(0.,.002),(0.,.005),(0.,.01),
    (.003,.002),(.006,.003),(.01,.005),(.02,.01),(.035,.02),(.05,.04),(.1,.005),(.005,.05)]
def cuts(a,unbound,rm,cat,style=2):
    if not style:return np.empty((0,42))
    ids=[21,22,15,1,28,33,38,6,30,0]
    L=np.c_[a['C'][ids],a['slack'][ids]]
    if style==1:return L
    rows=[]
    for slot in unbound:
        X=h[cat]-a['x'][25+3*slot:28+3*slot]
        X=X[np.sum(X**2,axis=1)<=rm**2+1.e-8]
        if not len(X):continue
        V=np.linalg.eigh(X.T@X)[1].T
        directions=V[:2]
        if style>=3:directions=np.vstack((V,np.eye(3)))
        for d in directions:
            u=np.zeros(42);u[23+slot*3:26+slot*3]=d
            val=X@d
            for c,sg in [(val.min(),1.),(val.max(),-1.)]:
                row=u*sg;row[-1]=1.e-9-c*sg;rows.append(row)
    return np.vstack([L,*rows])
def pieces(a,order,rm,rz,rms,settings,sign,reg,cat,style):
    F=qform(a)
    F[:23,:23]+=np.eye(23)*(.5*reg)
    L=np.c_[a['C'],a['slack']]
    v=a['mul']@L[a['act']]
    m=len(order);j=np.r_[23+split3(order),41]
    ell=np.r_[np.arange(m*3),18]
    u=np.delete(np.arange(42),j)
    P=cuts(a,[k for k in range(6)if k not in order],rm,cat,style)
    out=[]
    for alpha,beta in settings:
        if m==6 and alpha:continue
        Z=F.copy()
        Z[np.arange(41),np.arange(41)]+=np.r_[np.full(23,beta),np.full(18,alpha)]
        H=Z[np.ix_(u,u)]
        if np.linalg.eigvalsh(H)[0]<=1.e-8:continue
        U=np.linalg.cholesky(H)
        for coef in sign:
            K=Z.copy()
            K[-1]-=.5*coef*v;K[:,-1]-=.5*coef*v
            S=K[np.ix_(j,j)];B=K[np.ix_(u,j)]
            Y=np.linalg.solve(U,B)
            R=S-Y.T@Y
            Q=np.zeros((19,19));Q[np.ix_(ell,ell)]=(R+R.T)/2
            Q[-1,-1]-=alpha*rm**2+beta*rz**2+rms**2+2.e-7
            A=np.linalg.solve(U,P[:,u].T).T
            M=(P[:,j]-A@Y)
            M/=np.maximum(np.linalg.norm(A,axis=1),1.e-6)[:,None]
            rows=np.zeros((len(M),19));rows[:,ell]=M
            out.append((Q,rows))
    return out
def scan(a,order,rm,rz,rms,settings=settings2,sign=(1.,),reg=0.,cat=catalogue,cap=250000,maxwork=2_000_000_000,style=2):
    assert sorted(order)==list(range(6))
    tic=time.perf_counter()
    d=h[cat][None]-a['x'][25:].reshape(6,1,3)
    d[np.linalg.norm(d,axis=2)<1.e-10]=0.
    d=d[list(order)];norm=(d*d).sum(2)
    rank=norm.argsort(axis=1)
    pts=np.ascontiguousarray(np.concatenate((d,norm[:,:,None]),axis=2)[np.arange(6)[:,None],rank])
    packets=[pieces(a,order[:i+1],rm,rz,rms,settings,sign,reg,cat,style)for i in range(6)]
    sizes=np.array(list(map(len,packets)),np.int32)
    q,cuts0=zip(*[u for block in packets for u in block])
    q=np.ascontiguousarray(np.stack(q))
    planes=np.ascontiguousarray(np.vstack(cuts0))
    nplanes=np.array(list(map(len,cuts0)),np.int32)
    out=np.empty((cap,6),np.int32)
    count=np.zeros((6,3),np.int64)
    fn=kernel()
    ptr=lambda b:b.ctypes.data
    n=fn(ptr(pts),len(cat),ptr(q),ptr(sizes),ptr(planes),ptr(nplanes),rm**2+1.e-9,ptr(out),cap,ptr(count),maxwork)
    m=n if n>=0 else -n-1
    inv=np.argsort(order)
    ids=cat[rank[np.arange(6),out[:m]]][:,inv]
    doc=dict(order=list(order),counts=count.tolist(),packets=sizes.tolist(),nplanes=int(len(planes)),complete=n>=0,
             leaves=m,elapsed=time.perf_counter()-tic)
    return ids,doc
def qp(a,I,rm,rz,rms,reg=0.,eps=2.e-7):
    # A dual certificate at every leaf. Positive trust multipliers can
    # bound a branch even if the unconstrained geometric optimum is outside.
    target=rms**2+eps
    F=qform(a);F[:23,:23]+=np.eye(23)*(.5*reg)
    C=a['C'];T=C[:,:23];L=np.c_[C[:,23:],a['slack']]
    D=np.c_[(h[I]-a['x'][25:].reshape(6,3)).reshape(-1,18),np.ones(len(I))]
    U=np.zeros((len(I),23));s=np.zeros((len(I),40));mu=np.zeros_like(s)
    upper=np.full(len(I),np.inf);lower=np.full(len(I),-np.inf)
    beta=np.zeros(len(I));unresolved=np.zeros(len(I),bool)
    pending=np.arange(len(I))
    for b in (0.,.00002,.0001,.00025,.0005,.001,.002,.004,.008,.016,.032,.064,.128,1.,10.,100.,1000.):
        j=pending
        H=2*F[:23,:23]+(2*b)*np.eye(23)
        mineig=np.linalg.eigvalsh(H)[0]
        assert mineig>0
        V=np.linalg.cholesky(H)
        B=-np.linalg.solve(V,2*F[:23,23:]);W=np.linalg.solve(V,T.T)
        G=W.T@W
        M=D[j];S=M@(W.T@B+L).T
        y=np.stack([dual(G,v,1.e-10)for v in S])
        X=np.linalg.solve(V.T,(M@B.T+y@W.T).T).T
        r=X@T.T+M@L.T
        Z=np.column_stack([X,M])
        val=((Z@F)*Z).sum(1)
        dx=(X**2).sum(1)-rz**2
        station=X@H+2*M@F[23:,:23]-y@T
        err=(station**2).sum(1)/mineig*.5
        cert=val-(r*y).sum(1)+b*dx-err
        lower[j]=np.maximum(lower[j],cert)
        update=(dx<=1.e-7)&(r.min(1)>-1e-6)&(val<upper[j])
        if b==0.:
            U[j]=X;s[j]=r;mu[j]=y
        k=j[update]
        U[k]=X[update];s[k]=r[update];mu[k]=y[update]
        upper[k]=val[update];beta[k]=b
        pending=j[(lower[j]<=target)&(upper[j]>target)]
        if not len(pending):break
    unresolved[pending]=True
    return dict(U=U,slack=s,mu=mu,lower=lower,upper=upper,beta=beta,unresolved=unresolved)
def probe(label,anchor='q4loc11',rm='.8',rz='2.2',rms='.169',order='021543',maxwork='3000000000',reg='0',sign='1',style='2'):
    a=dict(np.load('models/'+anchor+'.npz'))
    rm,rz,rms,reg=map(float,[rm,rz,rms,reg])
    sg=list(map(float,sign.split(',')))
    ord0=tuple(map(int,order))
    I,doc=scan(a,ord0,rm,rz,rms,settings2,sg,reg,maxwork=int(maxwork),style=int(style))
    print(doc,flush=True)
    doc.update(rm=rm,rz=rz,rms=rms,reg=reg,maxwork=int(maxwork),sign=sg,settings=settings2,style=int(style),source=anchor,hash=sha('models/'+anchor+'.npz'))
    save('runs/'+label+'.json',doc)
    if not len(I):return
    t=qp(a,I,rm,rz,rms,reg)
    keep=t['lower']<=rms**2+2.e-7
    j=np.where(keep)[0]
    j=j[np.argsort(t['lower'][j])]
    doc.update(valid=int(sum(keep)),min_lower=float(t['lower'].min()),min_upper=float(t['upper'].min(initial=1.)),
             min_slack=float(t['slack'][keep].min(initial=1.)),unresolved=int(t['unresolved'].sum()))
    print('candidates',len(j),'unresolved',doc['unresolved'],'min',doc['min_lower'],doc['min_upper'],'slack',doc['min_slack'])
    save('runs/'+label+'.json',doc)
    for k in j[:5]:print(k,t['lower'][k],np.where(t['mu'][k]>1e-8)[0],desc(I[k]))
    x=np.tile(a['x'],(len(j),1))
    x[:,geoid]+=t['U'][j]/metric[geoid]
    x[:,25:]=h[I[j]].reshape(-1,18)
    np.savez_compressed('models/'+label+'.npz',I=I[j],x=x,c=t['lower'][j],**{k:v[j]for k,v in t.items()})
if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:probe(*sys.argv[1:])
