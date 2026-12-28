"""Adaptive dual cuts for the conditional catalogue problem.

At a relaxed optical prescription fix one or more elements to real spectra.
A common convex quadratic Gauss--Newton subproblem is reoptimized over all
other glasses and spacings. For arbitrary nonnegative multipliers the dual
is a quadratic in the prescribed spectra; the envelope gives a pruning
criterion for THIS SUBPROBLEM ONLY. Re-trace selected points on the true
optical path. Beam pruning and the local convexification are heuristic.
"""
from p4_bond import *
from itertools import combinations
class Slice:
    features=h
    def __init__(self,x,mask,slot,sets,k=7,eta=13.,lam=.000035):
        self.x=x
        self.eta=eta
        R,C=traceBond(mask,slot,k)(x,44,5)
        col,M,b=space(sets)
        m=weld(mask)
        col=self.col=np.setdiff1d(col,np.r_[m+1,m+12])
        self.geom=len(C[0])
        self.J=R[1:][col].copy()
        self.r=R[0].copy()
        self.Q=np.r_[C[1:][col].T,M[:,col]]
        self.s=np.r_[C[0],b+M@x]
        self.H=self.J@self.J.T+np.diag(lam*metric[col]**2)
        self.c=self.J@self.r
        self.mask=mask;self.slot=slot;self.S=sets
        d,mu,check=dualrow(self.H,self.c,self.Q,self.s,eta,True)
        self.mu=mu
        self.orig=self.r@self.r+2*self.c@d+d@self.H@d+max(0.,-min(self.s+self.Q@d))**2*eta**2
    def define(self,positions):
        # d = (u,v), u is free. v is externally supplied as optical increments.
        a=self.col
        self.p=tuple(positions)
        y=np.array([25+3*j+k for j in positions for k in range(3)])
        i=self.i=np.searchsorted(a,y)
        assert np.all(a[i]==y)
        k=self.k=np.setdiff1d(np.arange(len(a)),i)
        self.I=a[i]
        self.offset=self.x[self.I]
        self.A=self.Q[:,k]
        self.D=self.Q[:,i]
        self.H0=self.H[np.ix_(k,k)]
        self.L=cho_factor(self.H0,check_finite=False)
        self.c0=self.c[k]
        self.H1=self.H[np.ix_(k,i)]

        d=cho_solve(self.L,np.column_stack((-self.c0,-self.H1)),check_finite=False)
        self.d=d
        self.B=np.column_stack((self.s,self.D))+self.A@d
        self.Y=np.r_[self.r[None,:],self.J[i]]+d.T@self.J[k]
        t=np.zeros((len(i)+1,len(a)))
        t[:,k]=d.T;t[1:,i]=np.eye(len(i))
        # Direct residual calculation avoids loss in the Schur complement.
        diag=self.H.diagonal()-np.einsum('ij,ij->i',self.J,self.J)
        self.R=self.Y@self.Y.T+(t*diag)@t.T
    def cut(self,mu):
        u=mu@self.A
        return -u@cho_solve(self.L,u,check_finite=False)-(mu@mu)/self.eta**2,-2*(mu@self.B)
    def optimize(self,t):
        a=self.i;b=self.k
        v=t[1:]
        c=self.c0+self.H1@v
        s=self.s+self.D@v
        d,mu,diag=dualrow(self.H0,c,self.A,s,self.eta,True)
        z=self.x.copy()
        z[self.col[b]]+=d
        z[self.I]+=v
        P=z[self.col]-self.x[self.col]
        r=self.r+P@self.J
        scale=self.H.diagonal()-np.einsum('ij,ij->i',self.J,self.J)
        cost=r@r+(P*P)@scale
        g=s+self.A@d
        val=cost+self.eta**2*(np.minimum(g,0.)@np.minimum(g,0.))
        cut,q=self.cut(mu)
        dualval=cut+q@t+t@self.R@t
        return val,dualval,cut,q,z,diag,min(g[:self.geom])
    def choose(self,ids,keep,limit=150,seed=(),strict=False):
        n=len(ids);keep=min(n,keep)
        T=np.column_stack((np.ones(n),self.features[ids].reshape(n,-1)-self.offset))
        D=np.einsum('ij,ij->i',T,T@self.R)
        a,b=self.cut(self.mu)
        estimate=D+np.maximum(0.,a+T@b)
        rawbest=estimate.min()
        ceil=np.inf;out=[];events=[]
        for k in range(min(n,limit)):
            j=seed[k]if k<len(seed)else int(estimate.argmin())
            if np.isinf(estimate[j]):continue
            if k>=len(seed) and estimate[j]>ceil+5.e-11:break
            approx=estimate[j]
            u,l,p,q,y,ck,f=self.optimize(T[j])
            if strict:assert l<=u+1.e-9 and approx<=u+1.e-9,(l,u,approx,ck)
            out.append((u,tuple(ids[j]),y,l,j,ck,f,approx))
            events.append((j,approx,u,l))
            estimate[j]=np.inf
            estimate=np.maximum(estimate,D+p+T@q)
            if len(out)>=keep:ceil=sorted(t[0]for t in out)[keep-1]
        out.sort(key=lambda x:x[0])
        return out[:keep],(n,len(out),float(rawbest),float(estimate.min()),float(ceil))


def source(name):
    kind,u=name.split(':');j=int(u)
    if kind=='w':
        a=np.load('models/p4weld.npz')
        return a['x'][j],a['I'][j],8,int(a['slot'][j]),prior(a['I'][j])
    if kind=='a':
        x,I=init(j)
        S=prior(I)
        y,f,_=refit(x,0,11,S,route('test'))
        return y,I,0,11,S
    if kind=='r':
        x,I,meta=baseline('f4c')
        return x,I,0,11,tuple([tuple(catalogue)]*6)
    raise ValueError(name)
def test(root):
    x,I,m,q,S=source(root);t0=time.monotonic()
    sl=Slice(x,m,q,S)
    for j,p in enumerate(S):
        if len(p)==1:continue
        sl.define([j])
        ids=np.asarray(p)[:,None]
        vals,meta=sl.choose(ids,10,100,strict=True)
        print('compute',j,meta,'time',time.monotonic()-t0,flush=True)
        labels=[(names[v[1][0]],round(float(v[0]**.5),7))for v in vals[:8]]
        print('best',labels,flush=True)
        print('errors',max(abs(a[0]-a[3])for a in vals),max(abs(a[5][0])for a in vals),flush=True)
        sub=np.unique(np.r_[np.arange(len(p))[::19],[a[4]for a in vals[:8]]])
        first,stat=sl.choose(ids[sub],8,100,strict=True)
        full=[sl.optimize(np.r_[1.,h[ii[0]]-sl.offset])[0] for ii in ids[sub]]
        err=max(abs(np.sort(full)[:8]-[v[0]for v in first]))
        assert err<2.e-8
        print('vs brute',err,'time',time.monotonic()-t0,flush=True)
if __name__=='__main__'and sys.argv[1]=='test':test(sys.argv[2])


def available(S,j,m):
    keep=np.array(S[j])
    for t in (j-1,j+1):
        if t<0 or t>5 or len(S[t])!=1:continue
        if m&(1<<min(t,j)):
            keep=keep[keep!=S[t][0]]
    return keep

def evaluate_slabs(x,I,m,q,S,lam=.000025,keep=7,eta=13.,k=7):
    sl=Slice(x,m,q,S,k,eta,lam)
    costs=[]
    for j in (v for v,s in enumerate(S)if len(s)>1):
        sl.define([j])
        u,d=sl.choose(available(S,j,m)[:,None],keep,limit=keep*3)
        if not len(u):return []
        costs.append((min(z[0]for z in u),j,u,d))
    return sorted(costs,key=lambda a:-a[0])

def select_roots(key):
    if key=='w':
        a=np.load('models/p4weld.npz')
        return ['w:'+str(j)for j in np.argsort(a['relax'])if a['relax'][j]<.211]
    if key=='a':return ['a:-1']+['a:'+str(j)for j in np.argsort(branches['c'])if branches['c'][j]<.214]
    return key.split(',')
def rank(key,tag,count='90'):
    roots=select_roots(key)[:int(count)]
    rec=[];seen=set()
    start=time.monotonic()
    for n,root in enumerate(roots):
        x,I,m,q,S=source(root)
        fingerprint=(*I[:2],int(q),int(m),*np.round(x[25:],2))
        if fingerprint in seen:continue
        seen.add(fingerprint)
        u=evaluate_slabs(x,I,m,q,S,keep=3)
        if not u:continue
        vals=np.sqrt([a[0]for a in u]);order=np.array([a[1]for a in u])
        ids=I.copy()
        for _,j,v,_ in u:ids[j]=v[0][1][0]
        raw=np.linalg.norm(traceBond(m,q,7)(x,1,4)[0][0])
        rec.append((root,x,I,vals,order,ids,raw))
        if len(rec)<4 or n%10==0:
            print('rank',root,raw,vals.round(6),order,desc(ids)[:2],time.monotonic()-start,flush=True)

    rec.sort(key=lambda a:a[3][0])
    for r in rec[:12]:print('winner',r[0],round(float(r[-1]),7),r[3].round(6),r[4],desc(r[5]),flush=True)
    root,x,I,v,ordering,ids,f=map(np.asarray,zip(*rec))
    np.savez('models/'+tag+'.npz',root=root,x=x,I=I,c=v,order=ordering,near=ids,f=f)
if __name__=='__main__'and sys.argv[1]=='rank':rank(*sys.argv[2:])


def next_node(x,I,m,q,S,y,indices,choices,depth,reg):
    ll=list(S);idx=I.copy()
    for pos,mat in zip(indices,choices):
        ll[pos]=(int(mat),);idx[pos]=mat
    S2=tuple(ll)
    final=all(len(t)==1 for t in S2)
    stages=[(7,4.,27),(13,36.,27)] if final else [(7,9.,26),(7,24.,15)]
    for a in (1.,.35,0.):
        z=x+a*(y-x)
        t=refit(z,m,q,S2,stages,reg)
        if t is not None:break
    if t is None:return
    z,f,log=t
    # Screen severe aberration only. Subsampling noise is well above final comparisons.
    if f>.37:return
    if final and f<.178:
        ret=refit(z,m,q,S2,[(14,250.,19)],3.e-6)
        if ret is None:return
        z,f,_=ret
    return z,f,idx,S2

def cast(root,tag,keep=8,beam=10,strategy=0,lam=2.5e-5):
    t0=time.monotonic()
    x,I,m,q,S=source(root)
    n=sum(len(t)>1 for t in S)
    nodes=[(0.,x,I,S,None)]
    trace=[];done={}
    for layer in range(n):
        new=[];seen=set()
        for _,x,I,S,groups in nodes:
            if groups is None:groups=evaluate_slabs(x,I,m,q,S,lam,keep)
            if not groups:continue
            p=0
            if strategy==1:p=-1
            if strategy==2:p=layer%min(len(groups),2)
            if strategy==3:p=min(len(groups)-1,1)
            best,j,u,stat=groups[p]
            for cost,ids,y,*other in u:
                if cost**.5>max(.235,best**.5+.06):continue
                key=tuple(ids[0]if l==j else v[0]if len(v)==1 else -1 for l,v in enumerate(S))
                if key in seen:continue
                seen.add(key)
                ret=next_node(x,I,m,q,S,y,[j],ids,layer,.00015)
                if not ret:continue
                z,f,ii,T=ret
                if layer==n-1:
                    if key not in done or f<done[key][1]:done[key]=(z,f,cost**.5)
                    continue
                if f>.234:continue
                new.append((f,z,ii,T))

        nodes=[]
        for f,z,ii,T in sorted(new,key=lambda a:a[0])[:3*beam]:
            gr=evaluate_slabs(z,ii,m,q,T,lam,keep if layer<n-2 else keep*2)
            if not gr:continue
            rank=gr[0][0]**.5
            nodes.append((rank+.10*f,z,ii,T,gr))
        nodes.sort(key=lambda r:r[0]);nodes=nodes[:beam]
        val=min((a[1]for a in done.values()),default=1.)
        stage=[layer,len(seen),len(new),min((a[0]for a in new),default=1.),len(done),val,time.monotonic()-t0]
        trace.append(stage)
        print('layer',root,np.round(stage,9),flush=True)
        if not nodes:break
    if done:
        order=sorted(done,key=lambda t:done[t][1])
        Z,F,V=map(np.asarray,zip(*(done[i]for i in order)))
        print('best',root,m,q,F[0],desc(order[0]),'time',time.monotonic()-t0,flush=True)
        np.savez('models/'+tag+'.npz',x=Z,c=F,pred=V,mask=m,slot=q,I=order,trace=trace,root=root)
        return F[0]
    return 1.
if __name__=='__main__'and sys.argv[1]=='cast':
    roots=sys.argv[2].split(',')
    for j,r in enumerate(roots):
        cast(r,sys.argv[3]+str(j),*map(int,sys.argv[4:7]),*map(float,sys.argv[7:8]))

