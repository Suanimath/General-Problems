"""Enumerate the sublevel set of a six-material local KKT model, including glass repeats."""
from q4_six import *
import subprocess,ctypes as ct
@lens.lru_cache(1)
def kernel():
    fn=ct.CDLL('./q4_ball_core.so').q4ball
    p=ct.c_void_p
    fn.argtypes=[p,ct.c_int,p,p,ct.c_double,p,ct.c_int,p,ct.c_int64]
    fn.restype=ct.c_int
    return fn
def build():
    subprocess.run('g++ -std=c++17 -fPIC -shared -O3 -march=native q4_ball.cpp -o q4_ball_core.so'.split(),check=True)
def blocks(s,order,rm,rz,target,settings):
    n=len(order)
    a=split3(order)
    rem=[j for j in range(6)if j not in order]
    b=split3(rem)if rem else np.empty(0,dtype=int)
    k=np.r_[a,18]
    m=s['M'][:23]
    packet=[]
    for alpha,beta in settings if len(b)else [(0.,0.)]:
        P=s['Q']+alpha*np.diag(np.r_[np.ones(18),0.])+beta*m.T@m
        F=P[np.ix_(k,k)]
        if len(b):
            B=P[np.ix_(b,k)];T=P[np.ix_(b,b)]
            if np.linalg.eigvalsh(T)[0]<=1.e-8:continue
            F=F-B.T@np.linalg.solve(T,B)
        X=np.zeros((19,19))
        i=np.r_[np.arange(n*3),18]
        X[np.ix_(i,i)]=(F+F.T)/2
        X[-1,-1]-=alpha*rm**2+beta*rz**2+target+1.e-8
        packet.append(X)
    if not len(b):
        D=m[:,k]
        X=D.T@D;X[-1,-1]-=rz**2+1.e-8
        packet.append(X)
    return packet
def search6(a,s,order,rm,rz,rms,cat=catalogue,cap=200000,maxwork=2_000_000_000,settings=settings):
    assert sorted(order)==list(range(6))
    tic=time.perf_counter()
    dl=h[cat][None]-a['x'][25:].reshape(6,1,3)
    dl[np.linalg.norm(dl,axis=2)<1.e-10]=0.
    d=dl[list(order)];norm=(d*d).sum(2)
    rank=norm.argsort(axis=1)
    pts=np.ascontiguousarray(np.concatenate((d,norm[:,:,None]),axis=2)[np.arange(6)[:,None],rank])
    packets=[blocks(s,order[:i+1],rm,rz,rms**2,settings)for i in range(6)]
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
    delta=np.c_[(h[ids]-a['x'][25:].reshape(6,3)).reshape(-1,18),np.ones(m)]
    values=((delta@s['Q'])*delta).sum(1)
    shape=delta@s['M'][:23].T
    assert np.all(values<=rms*rms+1.1e-8)
    assert np.all((shape**2).sum(1)<=rz**2+1.1e-8)
    assert np.all((delta[:,:18]**2).sum(1)<=rm**2+1.1e-9)
    index=values.argsort()
    doc=dict(order=list(order),counts=count.tolist(),packets=sizes.tolist(),complete=n>=0,
             leaves=m,lower=float(np.min(values))if len(values)else None,elapsed=time.perf_counter()-tic)
    return ids[index],values[index],doc
def small(a,s):
    cat=np.unique(np.r_[a['i'],catalogue[np.argsort(np.linalg.norm(h[catalogue]-h[a['i'][4]],axis=1))[:3]]])
    full=np.array(list(itertools.product(cat,repeat=6)))
    rm,rz,rms=2.0,4.,.25
    X=np.c_[(h[full]-a['x'][25:].reshape(6,3)).reshape(-1,18),np.ones(len(full))]
    exact=((X@s['Q'])*X).sum(1)
    take=(exact<=rms**2+1.e-8)&((X[:,:18]**2).sum(1)<=rm**2+1e-9)&(((X@s['M'][:23].T)**2).sum(1)<=rz**2+1.e-8)
    for order in ((0,1,2,5,3,4),(1,4,3,5,2,0)):
        I,p,doc=search6(a,s,order,rm,rz,rms,cat)
        assert doc['complete']and set(map(tuple,I))==set(map(tuple,full[take]))
        assert np.allclose(p,np.sort(exact[take]),rtol=1e-11,atol=1e-11)
    return [len(full),len(I)]
def probe(tag='q4loc11',rm='.5',rz='1.5',rms='.169',order='012534',key='0',reg='0',maxwork='180000000',label=''):
    a=dict(np.load('models/'+tag+'.npz'));extra=[(),(21,),(22,),(21,22)][int(key)]
    s=setup(a,float(reg),[j for j in extra if j not in a['act']])
    if s is None:print(tag,'indefinite shape');return
    check=small(a,s)
    settings0=settings+[(.003,0.),(.006,0.),(.003,.001),(.006,.002),(.001,.003),(.002,.006),(.003,.03),(.02,.002)]
    I,p,doc=search6(a,s,tuple(map(int,order)),float(rm),float(rz),float(rms),maxwork=int(maxwork),settings=settings0)
    print('doc',doc,'check',check)
    if label:
        dx=np.c_[(h[I]-a['x'][25:].reshape(6,3)).reshape(-1,18),np.ones(len(p))]
        slack=(dx@s['slack'].T).min(1)
        mu=(dx@s['mu'].T).min(1)
        x=np.tile(a['x'],(len(p),1))
        x[:,free]+=dx@s['M'].T/metric[free]
        x[:,25:]=h[I].reshape(-1,18)
        feasible=(slack>=-1.e-7)&(mu>=-1.e-7)
        doc.update(rm=float(rm),rz=float(rz),rms=float(rms),extra=list(extra),reg=float(reg),
                   comparison=check,source=tag,hash=sha('models/'+tag+'.npz'),maxwork=int(maxwork),settings=settings0,
                   feasible=int(feasible.sum()),n_colors=len(catalogue))
        save('runs/'+label+'.json',doc)
        np.savez_compressed('models/'+label+'.npz',I=I,x=x,c=p,slack=slack,mu=mu)
        print('valid',feasible.sum(),'best',float(min(p[feasible],default=1.)))
    for j in range(min(len(p),3)):print(j,p[j],desc(I[j]))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='build':build()
    else:probe(*sys.argv[1:])
