"""Projected finite catalog costs and box dual bounds, for J and DG."""
import numpy as np
from scipy.spatial import cKDTree
from math import prod
from boxls import sqp

def reduced(B,r,groups,ridge=.02,units=None):
    """QR of [B; sqrt(lambda)*D] and [r,U;0]. No dense normal inverse.
    ridge is sqrt(lambda) in the units specified by 'units'."""
    dim=B.shape[1]
    if units is None:units=np.ones(dim)
    Baug=np.vstack([B,ridge*np.diag(1./units)])
    V=np.column_stack([r,*groups])
    A=np.vstack([V,np.zeros((dim,V.shape[1]))])
    Q,R=np.linalg.qr(Baug,mode='reduced')
    proj=Q.T@A
    residual=A-Q@proj
    step=-np.linalg.solve(R,proj)
    # Orthogonal compression of the entire projected dictionary.
    _,s,h=np.linalg.svd(residual,full_matrices=False)
    keep=s>max(1.e-14,s[0]*3.e-13)
    Y=s[keep,None]*h[keep]
    cuts=np.cumsum([1]+[i.shape[1] for i in groups])
    v=np.split(Y,cuts[:-1],axis=1)
    return v[0].ravel(),v[1:],step,s,keep

def half(groups):
    sizes=tuple(v.shape[1] for v in groups)
    ids=np.indices(sizes).reshape(len(sizes),-1).T
    mat=sum(v.T[ids[:,j]] for j,v in enumerate(groups))
    return ids,np.ascontiguousarray(mat)

def stack_choice(vv,indices):
    return sum(u[:,i] for u,i in zip(vv,indices))

class Mixed:
    def __init__(self,B,r,U,S,l,h,ridge=.008,units=None):
        # l <= sum S_i + delta <= h. Normalize delta = units * y.
        self.units=units if units is not None else np.ones(B.shape[1])
        A=B*self.units
        self.low=l/self.units;self.high=h/self.units
        self.ridge=ridge
        self.R=np.linalg.qr(np.vstack([A,np.eye(A.shape[1])*ridge]),mode='r')
        self.H=self.R.T@self.R
        self.groups=[v.shape[1] for v in U]
        self.size=prod(self.groups)
        self.ft=np.cumsum([1]+self.groups[:-1])
        self.A=A;self.r=r;self.U=U
        cuts=np.cumsum([1]+self.groups)
        self.S=[v/self.units[:,None] for v in S]
        self.t,self.W,step,s,keep=reduced(A,r,U,ridge)
        self.rank=int(sum(keep));self.tail=float(np.linalg.norm(s[~keep]))
        self.d0=step[:,0];self.ds=list(np.split(step[:,1:],np.cumsum(self.groups[:-1]),axis=1))
        self.Hs=[x+y for x,y in zip(self.S,self.ds)]
        self.solved={}
        self.split=len(self.W)//2
        self.L,self.X=half(self.W[:self.split]);self.Rid,self.Y=half(self.W[self.split:])
        self.X=self.X+self.t

    def act(self,v,s):
        lo=self.low-s;hi=self.high-s
        q=self.A.T@v
        y=sqp(self.H,q,lo,hi)
        e=v+self.A@y
        value=e@e+self.ridge**2*(y@y)
        # Lagrangian uses a factor of two. Any b is dual feasible through
        # its positive/negative parts, independently of the QP accuracy.
        b=-self.A.T@e-self.ridge**2*y
        b=np.where(y>=hi-1.e-9,np.maximum(0.,b),np.where(y<=lo+1.e-9,np.minimum(0.,b),0.))
        return dict(upper=float(value),delta=y*self.units,b=b,slack=float(min(np.min(y-lo),np.min(hi-y))))
    def anchor_dual(self):return self.act(self.r,np.zeros_like(self.low))['b']
    def solve(self,ix):
        code=tuple(map(int,ix))
        if code not in self.solved:
            s=stack_choice(self.S,ix)
            v=self.r+stack_choice(self.U,ix)
            self.solved[code]=dict(ix=list(code),**self.act(v,s))
        return self.solved[code]
    def terms(self,b):
        # L_g(b) = ||t+sum W||^2 + d(b) + sum_j w_ij(b).
        q=np.linalg.solve(self.R.T,b)
        const=2.*b@(self.d0-np.where(b>=0.,self.high,self.low))-q@q
        weights=[2.*b@h for h in self.Hs]
        return const,weights
    def bound(self,ix,b):
        v=self.t+stack_choice(self.W,ix)
        const,w=self.terms(b)
        return v@v+const+sum(a[i] for a,i in zip(w,ix))
    def query(self,b,top=1):
        """Enumerate the first top lower bounds for one arbitrary dual vector."""
        const,w=self.terms(b)
        X,Y=self.X,self.Y
        if np.any(b):
            u=sum(a[self.L[:,i]] for i,a in enumerate(w[:self.split]))
            v=sum(a[self.Rid[:,i]] for i,a in enumerate(w[self.split:]))
            lo=u.min();hi=v.min()
            const+=lo+hi
            X=np.column_stack([X,np.sqrt(np.maximum(u-lo,0.)),np.zeros(len(u))])
            Y=np.column_stack([Y,np.zeros(len(v)),np.sqrt(np.maximum(v-hi,0.))])
        k=min(top,len(Y))
        d,j=cKDTree(Y).query(-X,k=k,workers=1,eps=0.)
        d=d.reshape(-1,k);j=j.reshape(-1,k)
        rank=np.argsort(d.ravel(),kind='stable')[:top]
        i,r=np.divmod(rank,k)
        return np.c_[self.L[i],self.Rid[j[i,r]]],d[i,r]**2+const

    def optimize(self,rounds=3,k=6,absolute=1.e-10):
        b=self.anchor_dual()
        upper=np.inf;low=0.
        report=[]
        for i in range(rounds):
            # Unknown choices below the best known objective must beat their
            # individual lower bounds. Beyond the returned list use its last.
            ids,bounds=self.query(b,k)
            cutoff=bounds[-1]
            worst=0.
            for ix,value in zip(ids,bounds):
                if value>=upper:
                    cutoff=value;break
                row=self.solve(ix)
                worst=max(worst,value-row['upper'])
                if row['upper']<upper:
                    upper=row['upper'];best=row
            if len(self.solved)==self.size:cutoff=upper
            low=max(low,min(cutoff,upper))
            report.append(dict(dual=b,minimum=bounds[0],tail=cutoff,low=low,upper=upper,
                   seen=len(self.solved),worst=worst))
            if upper-low<=absolute:break
            proposal=best['b']
            if np.linalg.norm(proposal-b)<1.e-12:
                # Use a midpoint when two discrete active sets alternate.
                other=self.solve(ids[0])
                b=.5*(proposal+other['b'])
            else:b=proposal
            k*=2
        return best,dict(upper=upper,lower=low,gap=upper-low,rank=self.rank,tail=self.tail,
               evaluated=len(self.solved),available=self.size,rounds=report)

