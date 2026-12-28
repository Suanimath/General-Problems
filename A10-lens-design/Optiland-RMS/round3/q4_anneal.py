"""Joint nonlinear optical steps and discrete material moves with gradually
increasing penalty on departure from a true spectrum. Final optics are physical.
"""
from q4_beam import *
def choose(P,g,I,allowed,k=22):
    # Evaluate all single choices. For each slot, keep its best k responses
    # and test all unordered pairs of slots, including the current materials.
    b=np.asarray(allowed,int)
    out={}
    for j in b:
        p=slice(j*3,j*3+3)
        D=h[catalogue]-h[I[j]]
        sc=((D@P[p,p]+g[p])*D).sum(1)
        a=np.argpartition(sc,k-1)[:k]
        if I[j]not in catalogue[a]:
            a=np.r_[a,np.argmin((D*D).sum(1))]
        out[j]=(p,D[a],sc[a],catalogue[a])
    next0=I;best=-1.e-10
    for i,j in itertools.combinations(b,2):
        p,A,m,u=out[i];q,B,n,v=out[j]
        Z=(2*A@P[p,q])@B.T
        Z+=m[:,None];Z+=n[None,:]
        idx=Z.argmin();w=Z.flat[idx]
        if w<best:
            o,t=divmod(idx,len(v));best=w
            next0=I.copy();next0[i]=u[o];next0[j]=v[t]
    return next0,best
class Profile:
    def __init__(self,x,I,F,eta,w):
        self.x=x;self.I=I;self.F=F;self.eta=eta;self.w=w
        Y,S=F(x,44,4)
        self.y=Y[0].copy();self.s=S[0].copy()
        J=Y[1+free]
        T=S[1+free]
        self.T=T
        self.A=J@J.T
        self.A[23:,23:]+=np.eye(18)*eta
        self.B=np.zeros((41,59))
        self.err=x[25:]-h[I].ravel()
        self.B[:,0]=-J@self.y;self.B[23:,0]-=eta*self.err
        self.B[:,1:41]=T;self.B[23:,41:]=np.eye(18)
        self.old=merit(self.y,self.s,w)+eta*(self.err@self.err)
    def solve(self,damping,allowed=None):
        diag=metric[free]**2
        A=self.A.copy();A.flat[::42]+=damping*diag
        W=np.linalg.solve(A,self.B)
        v=W[:,0];M=W[:,1:41];E=W[:,41:]
        C=self.T.T
        D=C@M
        b=self.s+C@v
        eta=self.eta
        mu=dual(D,b,self.w**-2)
        step=v+M@mu
        proposal=None
        if allowed is not None:
            a=np.flatnonzero(mu>0)
            U=E[23:].copy()
            if len(a):U-=M[23:,a]@np.linalg.solve(D[np.ix_(a,a)]+np.eye(len(a))*self.w**-2,C[a]@E)
            P=eta*np.eye(18)-.5*eta**2*(U+U.T)
            g=-2*eta*(self.err+step[23:])
            Q,drop=choose(P,g,self.I,allowed)
            if drop<0:
                di=(h[Q]-h[self.I]).ravel()
                t=v+eta*E@di
                bq=self.s+C@t
                muq=dual(D,bq,self.w**-2)
                proposal=(Q,t+M@muq)
        return step,proposal
    def value(self,I,step):
        z=self.x.copy();z[free]+=step
        q=z[25:].reshape(6,3)
        if q[:,0].min()<8. or q[:,0].max()>16. or q[:,1].min()<.1:return None
        p=self.F(z,1,4)
        if p is None:return None
        y,s=p;u=z[25:]-h[I].ravel()
        return float(merit(y[0],s[0],self.w)+self.eta*(u@u)),z
def sweep(x,I,F,eta,w,steps,allowed,damping=.003):
    changes=0;rebuild=True;fail=0;stale=0
    data=None
    for n in range(steps):
        if rebuild:data=Profile(x,I,F,eta,w)
        attempt=allowed if n%3==1 or n==steps-1 else None
        v,proposal=data.solve(damping,attempt)
        best=data.old;update=None
        for u,step in ([proposal,(I,v)]if proposal is not None else [(I,v)]):
            z=data.value(u,step)
            if z is not None and z[0]<best:best=z[0];update=z[1],u
        rebuild=update is not None
        if rebuild:
            changes+=np.count_nonzero(I!=update[1])
            x,I=update
            damping=max(1.e-9,.37*damping)
            stale=(stale+1 if data.old-best<1.e-9 else 0)
            if stale>=3:break
        else:
            damping*=6.
            fail+=1
            if damping>1.e7:break
    return x,I,best,changes
def route2(d,mode=0):
    F4,F6,F7=(CPU(d,k)for k in (4,6,7))
    seq=[(F4,.008,1.,19),(F4,.024,2.,12),(F4,.08,2.,12),(F6,.28,6.,12),(F6,1.,8.,12),
          (F6,4.,10.,10),(F7,20.,18.,11),(F7,120.,30.,10)]
    if mode==1:seq=seq[2:]
    if mode==2:seq=seq[4:]
    if mode==3:seq=seq[:4]+seq[5:]
    return seq
def nearest0(x,rng,noisy=False,r=.08):
    m=x[25:].reshape(6,3)
    d=((m[:,None,:]-h[catalogue][None,:,:])**2).sum(2)
    if noisy:d-=rng.gumbel(size=d.shape)*(r*r)
    return catalogue[d.argmin(1)]
def train(x,I,seq,lock=False,verbose=False):
    track=[]
    for j,(F,t,w,n)in enumerate(seq):
        allowed=range(2,6)if lock and j<4 else range(6)
        x,I,val,c=sweep(x,I,F,t,w,n,allowed)
        dist=np.linalg.norm(x[25:]-h[I].ravel())
        if verbose:print(t,dist,val**.5,c,desc(I))
        track.append((x.copy(),I.copy(),val,dist,c))
    return track
def run(label,limit='64',seed='43321',slot='11'):
    d=read('models/fixed2.json');d['slot']=int(slot)
    book=np.load('models/hullroot.npz');H=book['x']
    rng=np.random.default_rng(int(seed))
    ids=book['c'].argsort();limit=int(limit)
    seqs=[route2(d,j)for j in range(4)]
    path=stages(d,((6,8.,33),(7,32.,43)))
    out={};indices=[];records=[];tic=time.monotonic()
    for n in range(limit):
        if n<len(H):j=int(ids[n])
        else:j=int(ids[rng.integers(0,105)])
        x=H[j].copy();lock=bool(n%3)
        I=nearest0(x,rng,noisy=n>=16,r=rng.uniform(.035,.16))
        if lock:I[:2]=book['I'][j,:2]
        if int(slot)!=11:
            x,r=tune(x,seqs[0][0][0],2.,32)
            if r>1.:continue
        seq=seqs[0 if n<16 else int(rng.integers(0,4))]
        track=train(x,I,seq,lock,verbose=n==0)
        records.append(track[-1]);indices.append(j)
        for k,(v,m,val,dist,c)in enumerate(track):
            if k<len(track)-4 and dist>.15:continue
            code=tuple(m)
            if code in out and out[code][0]<val+dist**2:continue
            out[code]=(val+dist**2,v,m,j)
        if (n+1)%20==0:print('starts',n+1,len(out),min(v[0]for v in out.values()),time.monotonic()-tic,flush=True)
    finals=[];coarse=[]
    for cost,v,I,j in sorted(out.values(),key=lambda r:r[0]):
        x=v.copy();x[25:]=h[I].ravel()
        y,r=chain(x,path)
        finals.append((I,x,y,cost,j));coarse.append(r[-1])
    I,initial,X,pred,origin=map(np.asarray,zip(*finals));C=np.asarray(coarse)
    pick=C.argsort()[:32];Y=[];R=[];S=[]
    dense=stages(d,((13,130.,48),(14,1600.,24)))
    for j in pick:
        y,r=chain(X[j],dense)
        q=dense[-1][0](y,1,5)
        Y.append(y)
        R.append(np.inf if q is None else np.linalg.norm(q[0][0]));S.append(-np.inf if q is None else q[1][0].min())
    np.savez_compressed('models/'+label+'.npz',I=I,initial=initial,x=X,c=C,origin=origin,pred=pred,pick=pick,final=Y,r=R,g=S)
    print('done',len(I),'time',time.monotonic()-tic)
    for j in np.argsort(R)[:4]:print(j,origin[pick[j]],R[j],S[j],desc(I[pick[j]]))
if __name__=='__main__':run(*sys.argv[1:])
