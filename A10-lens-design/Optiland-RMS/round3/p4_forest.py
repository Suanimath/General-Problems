"""Joint six-glass pricing by a maximum-information Gaussian tree.

Tree precision is an optical surrogate, not an approximation to the
catalogue. For this chosen precision the discrete minimization includes
all six sites and all catalogue states exactly. Each price call also
returns min-marginals over the states of every site.
"""
from p4_correl import *
from scipy.linalg import block_diag
import itertools,os
CENTER=np.array([-12.8,1.,0.])
def block(k):return np.arange(3*k,3*k+3)
def positive(A,p):
    a,u=np.linalg.eigh(.5*(A+A.T))
    assert a.min()>0.
    return (u*(a**p))@u.T

def tree(H,power=.65,flavor='mi',blend=.08):
    # Generalized eigenvectors relative to the old independent variance
    # metric let a dimensionless power vary the contrast of physical modes.
    norm=np.diag(np.tile([.35,.65,1.6],6));inv=np.linalg.inv(norm)
    K=positive(inv@H@inv,power)
    K=K*(18./np.trace(K))
    S=np.linalg.inv(K)
    info=np.zeros((6,6))
    def ld(B):return np.linalg.slogdet(B)[1]
    for i,j in itertools.combinations(range(6),2):
        a,b=block(i),block(j)
        c=np.r_[a,b]
        info[i,j]=info[j,i]=.5*(ld(S[np.ix_(a,a)])+ld(S[np.ix_(b,b)])-ld(S[np.ix_(c,c)]))
    assert info.min()>-1.e-9
    included={int(np.argmax(info.sum(1)))}
    edges=[]
    while len(included)<6:
        options=[(info[i,j],i,j) for i in included for j in range(6) if j not in included]
        gain,i,j=max(options)
        edges.append((i,j));included.add(j)
    if flavor=='path':edges=[(i,i+1)for i in range(5)]
    if flavor=='star':edges=[(2,i) for i in range(6) if i!=2]

    # Precision on a tree from its exact one- and two-site marginals.
    T=np.zeros_like(S)
    degree=np.bincount(np.ravel(edges),minlength=6)
    for i,j in edges:
        ix=np.r_[block(i),block(j)]
        T[np.ix_(ix,ix)]+=np.linalg.inv(S[np.ix_(ix,ix)])
    for i,d in enumerate(degree):
        a=block(i)
        T[np.ix_(a,a)]-=(d-1)*np.linalg.inv(S[np.ix_(a,a)])
    T=(T.T+T)*.5
    N=np.linalg.inv(T)
    err=0.
    for i,j in edges:
        idx=np.r_[block(i),block(j)]
        err=max(err,float(np.linalg.norm((N-S)[np.ix_(idx,idx)])/np.linalg.norm(S[np.ix_(idx,idx)])))
    assert np.linalg.eigvalsh(T)[0]>0. and err<1.e-7
    diag=block_diag(*[T[np.ix_(block(i),block(i))] for i in range(6)])
    if flavor=='independent':T=diag
    if flavor=='base':T=np.eye(18)
    T*=18./np.trace(T)
    T=norm@((1.-blend)*T+blend*np.eye(18))@norm
    return T,edges,dict(edges=edges,mutual=info.tolist(),marginal_error=err,power=power,flavor=flavor,
                         kept=sum(info[i,j]for i,j in edges),spectrum=np.linalg.eigvalsh(T).tolist())

def glass(ids):return V[np.asarray(ids)].reshape(-1,18)
def quadratic(Y,Q):
    return np.einsum('ij,ij->i',Y@Q,Y)
def traces(edges):
    adj=[[]for _ in range(6)]
    for i,j in edges:
        adj[i].append(j);adj[j].append(i)
    path=edges+[(j,i)for i,j in reversed(edges)]
    return adj,path


class Pricer:
    def __init__(self,M,edges,ids=catalogue,device=True):
        self.ids=np.asarray(ids)
        self.m=len(self.ids);self.M=M
        self.calls=0;self.gpusec=0.;self.seconds=0.;self.device=device
        self.adj,path=traces(edges)
        self.path=path[::-1] # receiver, sending subtree
        # need inward messages (reverse root order) first, then outward
        self.path=list(reversed(edges))+[(j,i) for i,j in edges]
        self.c=np.tile(CENTER,6)
        X=V[self.ids]-CENTER
        self.X=X
        self.tables={}
        self.q=np.column_stack([quadratic(X,M[np.ix_(block(k),block(k))]) for k in range(6)])
        if device:
            import cupy as cp
            self.cp=cp
            self.kernel=cp.RawKernel(Path('p4_forest.cu').read_text(),'leave',options=('--std=c++17','--fmad=false'))
            self.duty=float(os.getenv('RMS_DUTY','.30'))
            xp=cp
        else:xp=np
        x=xp.asarray(X)
        for i,j in edges:
            u=xp.asarray(2.*M[np.ix_(block(i),block(j))])
            z=xp.ascontiguousarray((x@u)@x.T)
            self.tables[i,j]=z
            self.tables[j,i]=xp.ascontiguousarray(z.T)
        self.jj=xp.empty((10,self.m),dtype=np.int32)
        self.messages=xp.empty((10,self.m))
        self.args={(i,j):k for k,(i,j)in enumerate(self.path)}
        self.order=np.arange(self.m)
        if device:cp.cuda.Stream.null.synchronize()
    def run(self,x,grad,beta,keep=10):
        t0=time.monotonic();self.calls+=1
        d=x-self.c
        a=(grad-2.*beta*(self.M@d)).reshape(6,3)
        base=(self.X@a.T+beta*self.q).T.copy()
        if self.device:
            cp=self.cp
            st,end=cp.cuda.Event(),cp.cuda.Event()
            st.record()
            base=cp.asarray(base)

        mat=base.copy()
        # On receiving a message accumulate it in the full per-state
        # energy. Remove the recipient's own contribution on return.
        for t,(i,j) in enumerate(self.path):
            h=self.args[j,i]
            local=mat[j] if h>t else mat[j]-self.messages[h]
            if self.device:
                self.kernel((self.m,),(128,),(local,self.tables[i,j],np.float64(beta),np.int32(self.m),
                                       self.messages[t],self.jj[t]))
            else:
                z=local[None,:]+beta*self.tables[i,j]
                self.jj[t]=np.argmin(z,axis=1)
                self.messages[t]=z[self.order,self.jj[t]]
            mat[i]+=self.messages[t]
        if self.device:
            end.record();end.synchronize()
            latency=cp.cuda.get_elapsed_time(st,end)*.001
            self.gpusec+=latency
            mm=mat.get();choices=self.jj.get()
        else:mm,choices=mat,self.jj
        mm+=beta*d@self.M@d-grad@d
        assert np.ptp(mm.min(1))<2.e-8
        # Include alternatives changing each lens, not just one root.
        rt=np.repeat(np.arange(6),min(keep,self.m))
        states=np.argsort(mm,axis=1,kind='stable')[:,:keep].ravel()
        I=np.full((len(rt),6),-1)
        I[np.arange(len(rt)),rt]=states
        # First inward pass propagates given states to every ancestor.
        # Second pass fills the other subtrees.
        for t,(i,j) in enumerate(self.path):
            ok=(I[:,j]>=0)&(I[:,i]<0)
            I[ok,i]=choices[self.args[j,i],I[ok,j]]
        assert I.min()>=0
        obs=mm[rt,states]
        I=self.ids[I]
        Y=glass(I)-x
        score=beta*quadratic(Y,self.M)+Y@grad
        assert np.max(abs(obs-score))<1.e-7
        _,ix=np.unique(I,axis=0,return_index=True)
        ix=ix[np.argsort(score[ix])]

        if self.device:
            lag=latency/self.duty-(time.monotonic()-t0)
            if lag>0.:time.sleep(lag)
        self.seconds+=time.monotonic()-t0
        return score[ix],I[ix],mm

def verify(dst='p4TreeDP'):
    rng=np.random.default_rng(107393)
    data=[];tic=time.monotonic()
    for k in range(5):
        Z=rng.normal(size=(22,18))
        H=Z.T@Z+.01*np.eye(18)
        M,edges,meta=tree(H,.7)
        ids=rng.choice(catalogue,6,replace=False)
        x=np.tile(CENTER,6)+rng.normal(size=18)
        g=rng.normal(size=18)*.17
        beta=.08*(k+1.)
        # Exhaust all 6^6 tuples, including configurations with repeats.
        P=np.indices([len(ids)]*6).reshape(6,-1).T
        v=glass(ids[P])-x
        value=beta*quadratic(v,M)+v@g
        truth=np.array([[value[P[:,i]==j].min()for j in range(len(ids))]for i in range(6)])
        T=Pricer(M,edges,ids)
        a,i,m=T.run(x,g,beta)
        err=np.max(abs(truth-m))
        assert err<1.e-10 and abs(a[0]-value.min())<1.e-10
        data.append(dict(test=k,score=a[0],error=err,meta=meta))
    A=np.load('models/p4rawPost.npz')
    T,edges,meta=tree(A['Q'][7,:18,:18])
    a=Pricer(T,edges);b=Pricer(T,edges,device=False)
    x=A['v'][7,-18:]
    for k in range(3):
        y=rng.normal(size=18)*1.e-3
        p,I,R=a.run(x,y,.015)
        q,J,S=b.run(x,y,.015)
        e=np.max(abs(R-S))
        assert e<1.e-9 and abs(min(p)-min(q))<1.e-12
        data.append(dict(test=5+k,score=p[0],error=e,meta=meta))

    save('runs/'+dst+'_verify.json',dict(records=data,device=a.cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
         elapsed=time.monotonic()-tic,catalogue=len(a.ids),dp_gpu=a.gpusec))
    print(len(data),'max_error',max(b['error']for b in data),'gpu s',a.gpusec,'wall',time.monotonic()-tic)

if __name__=='__main__':verify(*sys.argv[1:])

