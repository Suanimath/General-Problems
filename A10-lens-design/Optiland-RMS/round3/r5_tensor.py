"""Finite-aperture front/rear contraction over real triples.
The response matrix here proposes candidates. A direct ray trace and
fresh geometric optimization must still be performed on each finalist.
"""
from r5_seam import *
from p4_lock import load_root
from r5_panel import oldsets
from scipy.linalg import solve_triangular
import itertools
def row2(x):return np.einsum('ij,ij->i',x,x)
def modes(X,rank,train=256):
    # Non-centred rank reduction of sampled rows. Never use the
    # retained spectrum as a certificate of a global optimum.
    subset=np.linspace(0,len(X)-1,min(train,len(X))).round().astype(int)
    t=X[subset];t=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1.e-10)
    v,U=np.linalg.eigh(t@t.T)
    j=np.flatnonzero(v>1.e-11*v[-1])[::-1][:rank]
    V=(U[:,j].T@t)/np.sqrt(v[j,None])
    return np.linalg.qr(V.T,mode='reduced')[0].T

class KKT:
    def __init__(self,key,grid=5,penalty=10.,reg=.00025,boost=0.):
        x,i=load_root(key);self.I=i
        self.x=x;self.key=key;self.eta=penalty
        d=qc.read('models/f4n1.json')
        self.S=Plane(x,CPU(d,grid))
        self.F=self.S.F
        R,G=self.F(x,44,7)
        self.active=np.flatnonzero(G[0]<2.e-5)
        self.c0=G[0,self.active].copy()
        self.n=2*self.S.M
        self.m=self.n+len(self.c0)+len(qc.geoid)
        self.boost=boost
        # Use a fixed finite-aperture F-C projection at the anchor.
        if boost:
            from r5_modes import Modes
            # Modes relies on the raw refractive index chart for its
            # image slope. Get a reference from that chart.
            from p4_raw import rays
            F=rays(grid,'f4n1')
            U,_=F(x,44,7)
            self.mode=Modes(F,U)
            self.m+=3
        J=self.ext(self.S.select(R),G[:,self.active])
        self.M=J[26:].copy()
        B=J[1+qc.geoid].copy()
        B[:,-len(qc.geoid):]=np.sqrt(reg)*np.diag(qc.metric[qc.geoid])
        self.Q,self.R=np.linalg.qr(B.T,mode='reduced')
        self.J=B
        self.w0=J[0]
        self.p0=self.proj(J[:1])[0]
        assert np.linalg.norm(self.w0[:self.n]-self.S.anchor)<1.e-7
    def ext(self,X,C=None):
        X=X.reshape(-1,self.n)
        Z=np.zeros((len(X),self.m));Z[:,:self.n]=X
        if C is not None:Z[:,self.n:self.n+len(self.c0)]=C*self.eta
        if self.boost:
            v=X.reshape(len(X),5,3,self.S.n,2)
            u,_=self.mode.remove(v)
            z=np.einsum('rfknc,fknc->rf',u,self.mode.h)
            p=self.n+len(self.c0)
            Z[:,p:p+3]=z[:,2:]*np.sqrt(self.boost)
        return Z
    def proj(self,w):return w-(w@self.Q)@self.Q.T
    def target(self,w):return solve_triangular(self.R,-(w@self.Q).T).T
    def evaluate(self,X):
        C=np.zeros((len(X),len(self.c0)));ok=np.zeros(len(X),bool)
        y=np.zeros((len(X),self.n))
        for j,x in enumerate(X):
            v=self.F(x,1,6)
            if v is None:continue
            y[j]=self.S.select(v[0][0])
            C[j]=v[1][0,self.active]
            ok[j]=np.isfinite(C[j]).all()and np.isfinite(y[j]).all()
        return y,C,ok
    def gain(self,P):
        X=self.S.lenses(P)
        y,C,ok=self.evaluate(X)
        w=self.ext(y,C)
        dq=self.target(w)
        travel=np.linalg.norm(dq*qc.metric[qc.geoid],axis=1)
        q=row2(self.proj(w))
        q[~ok]=np.inf
        return X,dq,travel,q
    def halves(self,P,front):
        X=self.S.lenses(P)
        if front:X[:,34:]=self.x[34:]
        else:X[:,25:34]=self.x[25:34]
        Y,C,ok=self.evaluate(X)
        if front:
            L,g=self.S.front(X)
            W,_,f=self.S.rear(np.broadcast_to(self.x,(len(X),43)),L)
            A=L-self.S.v
            ok&=g&f
        else:
            W,K,f=self.S.rear(X,self.S.v,True)
            A=K-self.S.K
            ok&=f
        check=np.linalg.norm(Y[ok]-self.S.spot(W[ok]),axis=1)
        assert max(check)<1.e-6,('d-invariance',float(max(check)))
        T=self.ext(Y[ok],C[ok])
        D=(X[ok,25:]-self.x[25:])@self.M
        if front:D+=self.w0
        else:T-=self.w0
        return P[ok],self.proj(T),self.proj(D),A[ok]

def gram(F,B,V):
    # Estimate dot product only. Keep full (positive) squared norms.
    return np.column_stack([row2(F),np.ones(len(F)),F@V.T]),np.column_stack([np.ones(len(B)),row2(B),2.*(B@V.T)])

def factor(S,F,B,delta,K,r1=8,r2=32):
    # Fixed metric on height and angle changes, normalize angle to
    # a typical image movement. No absolute spot radii enter this fit.
    sigma=np.array([1.,1.,48.,48.])
    X=(delta*sigma).reshape(len(delta),-1)
    U=modes(X,r1)
    H=X@U.T
    W=U.reshape(len(U),S.S.M,4)/sigma
    V=modes(F,r2)
    T=F@V.T
    q0,q1=gram(F,B,V)
    rows=[]
    j,k=np.triu_indices(len(U))
    for start in range(0,len(B),80):
        sl=slice(start,start+80)
        dv=np.einsum('pnck,rnk->prnc',K[sl],W)
        L=S.proj(S.ext(S.S.spot(dv))).reshape(len(dv),len(U),-1)
        term=2.*np.einsum('pi,pri->pr',B[sl],L)
        pair=(2.*(L@V.T)).reshape(len(dv),-1)
        mat=(L@L.transpose(0,2,1))[:,j,k]*np.where(j==k,1.,2.)
        rows.append(np.hstack([q1[sl],term,pair,mat]))
    cross=(H[:,:,None]*T[:,None,:]).reshape(len(H),-1)
    A=np.hstack([q0,H,cross,H[:,j]*H[:,k]])
    C=np.vstack(rows)
    info=dict(rank_motion=len(U),rank_front=len(V),features=A.shape[1],
        motion_tail=float(np.linalg.norm(X-H@U)/np.linalg.norm(X)),
        optical_tail=float(np.linalg.norm(F-T@V)/np.linalg.norm(F)))
    return (A,C),(q0,q1),info

def library(S,m,seed=17281):
    # Use both multi-material triplets from earlier responses and a
    # proximity catalog. Neither objective nor score goes into sampling
    # the two halves of a matched experiment separately.
    rng=np.random.default_rng(seed)
    Q=np.vstack([np.load('models/'+src+'.npz')['I'] for src in
                ['r5_aware','r5_static','r5_live','p4gLeft']])
    lib=qc.catalogue
    R=S.x[25:].reshape(6,3)
    order=np.argsort(np.linalg.norm(R[:,None]-qc.h[lib],axis=2),axis=1)
    results=[]
    for a in [0,3]:
        p=slice(a,a+3)
        trip,save=np.unique(Q[:,p],axis=0,return_index=True)
        ord0=lib[order[p]]
        n=m*12
        # Add nearby 1, 2 and 3 lens changes in all positions.
        idx=(rng.random((n,3))**4*160).astype(int)
        idx[rng.random((n,3))<.23]=0
        q=ord0[np.arange(3),idx]
        one=np.tile(ord0[:,0],(3*1501,1))
        for j in range(3):one[1501*j:1501*(j+1),j]=ord0[j]
        u=np.unique(np.vstack([one,q,trip]),axis=0)
        D=(qc.h[u]-R[p]).reshape(len(u),9)
        W=S.proj(S.M)[a*3:a*3+9]
        # Geometric distance plus a profiled local score.
        b=S.p0@W.T
        score=np.einsum('ij,jk,ik->i',D,W@W.T,D)+D@b+.005*row2(D)
        specific=np.array([tuple(t)in set0 for set0 in [{tuple(v)for v in trip}]for t in u])
        J=list(np.argsort(score,kind='stable')[:m//3])
        J+=list(np.argsort(np.where(specific,score,np.inf),kind='stable')[:m//3])
        J+=list(np.argsort(np.linalg.norm(D,axis=1),kind='stable')[:m//5])
        J+=list(np.argsort(rng.exponential(size=len(u))*(.03+np.sqrt(np.maximum(0.,score-S.p0@S.p0*-1)))))
        J=list(dict.fromkeys(J))[:m]
        P=np.broadcast_to(S.I,(m,6)).copy()
        P[:,p]=u[J]
        results.append(P)
    return results

def trial(key='f4n1',n='230',grid='5',seed='17281',boost='0'):
    t=time.monotonic()
    S=KKT(key,int(grid),boost=float(boost))
    front,rear=library(S,int(n),int(seed))
    A,F,Fa,L=S.halves(front,True);B,R,Ra,K=S.halves(rear,False)
    pair,add,info=factor(S,F,R,L,K)
    X,Y=pair
    rng=np.random.default_rng(20261228)
    i=rng.integers(len(A),size=230)
    j=rng.integers(len(B),size=230)
    P=np.column_stack([A[i,:3],B[j,3:]])
    _,_,_,direct=S.gain(P)
    ok=np.isfinite(direct)
    pred=lambda q:np.einsum('ij,ij->i',q[0][i],q[1][j])
    exact=row2(F[i]+R[j]+S.proj(S.ext(S.S.spot(np.einsum('bnck,bnk->bnc',K[j],L[i])))))
    info.update(key=key,grid=int(grid),nA=len(A),nB=len(B),count=int(sum(ok)),elapsed=time.monotonic()-t)
    for k,u in [('h',row2(Fa[i]+Ra[j])),('add',pred(add)),('cross',pred(pair)),('full',exact)]:
        a=np.abs(u[ok]-direct[ok])/np.maximum(.01,direct[ok])
        info[k]=dict(err=np.quantile(a,[.2,.5,.9,.99,1.]).tolist(),below03=int(sum(a<.03)),negative=int(sum(u<0)))
    print(info,flush=True)
    return info
def verify(tag='r5_tensorTest'):
    rows=[trial(key,'240',g,'17281',boost)for key in ['f4n1','f4c','p4nAfter:0']for g,boost in [('5','0'),('7','2')]]
    qc.save('runs/'+tag+'.json',rows)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
