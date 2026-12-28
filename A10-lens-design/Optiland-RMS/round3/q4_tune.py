"""Lagrange dual damped least-square search using true ray gradients, on one guarded core."""
from q4_cpu import *
from scipy.optimize import nnls

@lens.lru_cache(1)
def dualfun():
    p=ct.c_void_p
    fn=optlib().q4dual
    fn.argtypes=[p,p,p,ct.c_int,ct.c_double]
    return fn
def dual(S,b,shift):
    assert S.flags.c_contiguous and b.flags.c_contiguous and len(S)<=88
    mu=np.empty_like(b)
    rc=dualfun()(S.ctypes.data,b.ctypes.data,mu.ctypes.data,len(S),float(shift))
    if rc<0:
        L=np.linalg.cholesky(S+shift*np.eye(len(S)))
        mu=nnls(L.T,np.linalg.solve(L,-b))[0]
    return mu
def merit(y,s,w):
    t=np.minimum(s,0.)
    return y@y+(w*w)*(t@t)
def tune(x,F,w=6.,steps=45,damping=1e-3,it=3,verbose=False):
    x=np.ascontiguousarray(x)
    scale=np.r_[np.ones(12),np.full(11,.27),1.,1.]
    scale[0]=scale[23]=1e6
    diag=scale**2
    shift=1/w**2
    step=None
    last=1e100
    accepted=True
    tol=0
    for j in range(steps):
        if accepted:
            row=F(x,26,it)
            if row is None:return x,1e10
            f,s=row
            J=f[1:];T=s[1:]
            A=J@J.T
            Y=np.empty((25,41))
            Y[:,0]=-J@f[0];Y[:,1:]=T
            V=s[0].copy()
            old=merit(f[0],V,w)
            last=old
        A.flat[::26]+=diag*damping
        W=np.linalg.solve(A,Y)
        A.flat[::26]-=diag*damping
        b=V+Y[:,1:].T@W[:,0]
        D=Y[:,1:].T@W[:,1:]
        mu=dual(D,b,shift)
        dx=W[:,0]+W[:,1:]@mu
        dx[0]=dx[23]=0.
        trial=x.copy();trial[:25]+=dx
        ans=F(trial,1,it)
        u=merit(ans[0][0],ans[1][0],w)if ans is not None else 1e100
        accepted=u<old
        if accepted:
            x=trial
            last=u
            if old-u<3e-11*max(1.,old):tol+=1
            else:tol=0
            if tol>=3:break
            damping=max(1.e-10,.38*damping)
        else:
            damping*=6.7
            if damping>1.e9:break
        if verbose:print(j,w,round(damping,8),round(old**.5,7),round(V.min(),7),round(np.linalg.norm(dx),6),accepted)
    return x,float(last**.5)
def stages(d,route=((4,1.,32),(7,8.,36),(13,65.,34))):
    return [(CPU(d,k),w,steps)for k,w,steps in route]
def chain(x,route,damping=0.001):
    result=[]
    for F,w,n in route:
        x,y=tune(x,F,w,n,damping=damping)
        result.append(y)
    return x,result
def test():
    rng=np.random.default_rng(57246)
    for j in range(100):
        C=rng.standard_normal((40,23))
        S=C@C.T;b=rng.standard_normal(40);shift=10.**(-(j%6))
        mu=dual(S,b,shift)
        assert mu.min()>=0
        r=(S@mu)+b+shift*mu
        assert r.min()>-1e-7 and np.max(abs(r*mu)/(1+mu))<1.e-7,(j,r.min(),np.max(abs(r*mu)),np.max(mu))
    x,I,d=baseline()
    paths=stages(d)
    t=time.perf_counter()
    for j in range(-1,6):
        i=I.copy()
        if j>=0:i[j]=len(names)-1
        y=x.copy();y[25:]=h[i].ravel()
        y,c=chain(y,paths)
        z=unpack_fixed(y,i)
        print('test',j,c,measure(z,i,d,14),flush=True)
    print('elapsed',time.perf_counter()-t)
if __name__=='__main__':test()
