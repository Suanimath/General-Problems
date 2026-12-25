"""First-order optics in (height, reduced slope); indices are zero based."""
import itertools
import numpy as np

def matrices(a):
    for (c,d,n,_),dn in zip(a,np.diff(np.r_[1.,a[:,2]])):
        yield np.array([[1-d*c*dn/n,d/n],[-c*dn,1.]])

def system(a):
    m=np.eye(2)
    for t in matrices(a):
        m=t@m
    return m

def paraxial(a):
    """Output ray for unit input height and its 2-by-N exact curvature Jacobian."""
    y=np.array([1.,0.])
    j=np.zeros((2,len(a)))
    for i,t in enumerate(matrices(a)):
        _,d,n,_=a[i]
        dn=n-(a[i-1,2] if i else 1.)
        j=t@j
        j[:,i]=-dn*y[0]*np.array([d/n,1.])
        y=t@y
    return y,j

def choose(a,eligible):
    j=paraxial(a)[1]
    pairs=list(itertools.combinations(eligible,2))
    return max(pairs,key=lambda p:abs(np.linalg.det(j[:,p])))

def inverse(a,pair,target):
    """Replace only two curvatures. Excludes singular ray heights and relays."""
    i,k=pair
    if not 0<=i<k<len(a): raise ValueError('unordered pivots')
    b=a.copy()
    b[[i,k],0]=0
    m=list(matrices(b))
    def product(ts):
        z=np.eye(2)
        for t in ts: z=t@z
        return z
    h,u=product(m[:i])[:,0]
    t=product(m[i:k])
    H,U=np.linalg.solve(product(m[k:]),target)
    dn=np.diff(np.r_[1.,b[:,2]])
    if min(abs(dn[i]*h),abs(dn[k]*H),abs(t[0,1]))<1e-10:
        raise ValueError('singular pivot')
    v=(H-t[0,0]*h)/t[0,1]
    b[i,0]=(u-v)/(dn[i]*h)
    b[k,0]=(t[1,0]*h+t[1,1]*v-U)/(dn[k]*H)
    return b

def gap_map(a,ids=(4,6,8),gaps=(.03,.03,.03)):
    """Return curvatures and derivative w.r.t. nondependent curvatures."""
    b=a.copy()
    free=[i for i in range(len(a)) if i-1 not in ids]
    j=np.eye(len(a))[:,free]
    for i,e in zip(ids,gaps,strict=True):
        c,d,_,r=b[i]
        r=min(r,b[i+1,3])
        q=np.sqrt(1-(r*c)**2)
        s=c*r*r/(1+q)-d+e
        if abs(s)>=r or q<=0: raise ValueError('sag domain')
        b[i+1,0]=2*s/(s*s+r*r)
        j[i+1]=2*(r*r-s*s)/(r*r+s*s)**2*r*r/(q*(1+q))*j[i]
    return b,j,free

class Chart:
    def __init__(self,a,mode):
        self.a=a
        self.mode=mode
        self.target,g=paraxial(a)
        self.pair=choose(a,[0,1,2,3,10,11])
        self.piv=[11] if mode=='A' else list(self.pair)
        _,j,free=gap_map(a)
        self.free=[i for i in free if i not in self.piv]
        b=j[:,[free.index(i) for i in self.free]]
        if mode=='A':
            b[11]=-g[1]@b/g[1,11]
        else:
            b=np.column_stack((b,np.zeros(len(a))))
            rhs=-g@b
            rhs[0,-1]=20.
            b[self.piv]=np.linalg.solve(g[:,self.piv],rhs)
        self.transform=np.eye(8)
        if mode=='C':
            u,s,v=np.linalg.svd(b[:,:7],full_matrices=False)
            if s[-1]<1e-10: raise ValueError('rank')
            self.transform[:7,:7]=(v.T/s)@v
            self.transform[:7,7]=-v.T@((u.T@b[:,7])/s)
            self.transform[:,7]/=np.linalg.norm(b@self.transform[:,7])
        self.jac=b@self.transform

    def __call__(self,x):
        z=self.transform@x
        b=self.a.copy()
        b[self.free,0]+=1e-4*z[:len(self.free)]
        b=gap_map(b)[0]
        if self.mode=='A':
            y,j=paraxial(b)
            b[-1,0]+=(self.target[1]-y[1])/j[1,-1]
            return b
        return inverse(b,self.pair,self.target+[.002*z[-1],0])
