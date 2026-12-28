"""Branch on all six glass slots without fixing the optical contact set.
Bounds use fixed nonnegative slack multipliers and trust-ball multipliers.
A surviving leaf is checked by solving the full shape inequality QP.
"""
from q4_stage import *
def qform(a):
    F=np.empty((42,42))
    F[:-1,:-1]=.5*a['H']
    F[-1,:-1]=F[:-1,-1]=a['J'].T@a['spot']
    F[-1,-1]=a['spot']@a['spot']
    return F
def packet(a,order,rm,rz,rms,settings=full_settings,sign=(1.,),reg=0.):
    F=qform(a)
    F[:23,:23]+=np.eye(23)*(.5*reg)
    C=a['C'];L=np.c_[C,a['slack']]
    lam=a['mul']@L[a['act']]
    n=len(order);j=np.r_[23+split3(order),41]
    l=np.r_[np.arange(n*3),18]
    i=np.delete(np.arange(42),j)
    results=[]
    for alpha,beta in settings:
        Z=F.copy()
        Z[np.arange(41),np.arange(41)]+=np.r_[np.full(23,beta),np.full(18,alpha)]
        H=Z[np.ix_(i,i)]
        if np.linalg.eigvalsh(H)[0]<=1.e-8:continue
        U=np.linalg.cholesky(H)
        for coef in sign:
            K=Z.copy()
            K[-1]-=.5*coef*lam;K[:,-1]-=.5*coef*lam
            S=K[np.ix_(j,j)];B=K[np.ix_(i,j)]
            Y=np.linalg.solve(U,B)
            R=S-Y.T@Y
            P=np.zeros((19,19))
            P[np.ix_(l,l)]=(R+R.T)/2
            P[-1,-1]-=alpha*rm**2+beta*rz**2+rms**2+1e-7
            results.append(P)
    return results
def bound(a,order,rm,rz,rms,settings=full_settings,sign=(1.,),reg=0.,cat=catalogue,cap=200000,maxwork=2_000_000_000):
    assert sorted(order)==list(range(6))
    tic=time.perf_counter()
    d=h[cat][None]-a['x'][25:].reshape(6,1,3)
    d[np.linalg.norm(d,axis=2)<1.e-10]=0.
    d=d[list(order)];norm=(d*d).sum(2)
    rank=norm.argsort(axis=1)
    pts=np.ascontiguousarray(np.concatenate((d,norm[:,:,None]),axis=2)[np.arange(6)[:,None],rank])
    packets=[packet(a,order[:i+1],rm,rz,rms,settings,sign,reg)for i in range(6)]
    sizes=np.array(list(map(len,packets)),np.int32)
    q=np.ascontiguousarray(np.stack([u for block in packets for u in block]))
    out=np.empty((cap,6),np.int32)
    count=np.zeros((6,3),np.int64)
    fn=kernel()
    ptr=lambda b:b.ctypes.data
    n=fn(ptr(pts),len(cat),ptr(q),ptr(sizes),rm**2+1.e-9,ptr(out),cap,ptr(count),maxwork)
    m=n if n>=0 else -n-1
    inv=np.argsort(order)
    ids=cat[rank[np.arange(6),out[:m]]][:,inv]
    doc=dict(order=list(order),counts=count.tolist(),packets=sizes.tolist(),complete=n>=0,
             leaves=m,elapsed=time.perf_counter()-tic)
    return ids,doc
def shapes(a,I,reg=0.,digit=0.,w=1.e5):
    F=qform(a)
    F[:23,:23]+=np.eye(23)*(.5*reg)
    C=a['C'];T=C[:,:23];L=np.c_[C[:,23:],a['slack']]
    D=np.c_[(h[I]-a['x'][25:].reshape(6,3)).reshape(-1,18),np.ones(len(I))]
    H=2*F[:23,:23]+digit*np.eye(23)
    B=-np.linalg.solve(H,2*F[:23,23:]);W=np.linalg.solve(H,T.T)
    G=T@W
    S=D@(T@B+L).T
    mu=np.zeros_like(S)
    for j,v in enumerate(S):
        mu[j]=dual(G,v,w**-2)
    X=D@B.T+mu@W.T
    slack=S+mu@G.T
    Z=np.column_stack([X,D])
    val=((Z@F)*Z).sum(1)
    return val,X,mu,slack
def probe(label,anchor='q4loc11',rm='.5',rz='1.6',rms='.169',order='021543',maxwork='1200000000',reg='0',sign='1'):
    a=dict(np.load('models/'+anchor+'.npz'))
    rm,rz,rms,reg=map(float,[rm,rz,rms,reg])
    sg=list(map(float,sign.split(',')))
    ord0=tuple(map(int,order))
    I,doc=bound(a,ord0,rm,rz,rms,full_settings,sg,reg,maxwork=int(maxwork))
    print(doc,flush=True)
    doc.update(rm=rm,rz=rz,rms=rms,reg=reg,maxwork=int(maxwork),sign=sg,settings=full_settings,source=anchor,hash=sha('models/'+anchor+'.npz'))
    save('runs/'+label+'.json',doc)
    if not len(I):return
    vals,X,mu,slack=shapes(a,I,reg)
    low=vals<=rms**2+1.e-7
    print('unconstrained before shape trust',low.sum(),'min',vals.min(),'valid signed-slack',slack[low].min(initial=1.))
    doc.update(unconstrained=int(low.sum()))
    valid=(vals<=rms**2+1.e-8)&(np.linalg.norm(X,axis=1)<=rz+1.e-8)
    print('valid unconstrained profile plus trust',valid.sum(),'min',vals[valid].min(initial=1.),'slack',slack.min(),'dual',mu.max(),flush=True)
    doc.update(valid=int(valid.sum()),min_valid=float(vals[valid].min(initial=1.)),min=float(vals.min()),min_slack=float(slack.min()))
    save('runs/'+label+'.json',doc)
    j=np.flatnonzero(valid)
    j=j[np.argsort(vals[j])]
    for k in j[:5]:print(k,vals[k],np.where(mu[k]>1e-8)[0],desc(I[k]))
    x=np.tile(a['x'],(len(j),1))
    x[:,geoid]+=X[j]/metric[geoid]
    x[:,25:]=h[I[j]].reshape(-1,18)
    np.savez_compressed('models/'+label+'.npz',I=I[j],x=x,c=vals[j],mu=mu[j],slack=slack[j])
if __name__=='__main__':probe(*sys.argv[1:])
