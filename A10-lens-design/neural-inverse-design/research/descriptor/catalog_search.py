"""DG09. Select the six *actual* glasses under one regularized tangent model.

For each dual vector a triangular suffix is a relaxation of the same
constrained optical step. There are exactly three coordinates per slot.
Any cap on visited nodes weakens the reported bound, never strengthens it.
"""
from joint import *
from scipy.linalg import solve_triangular
from pupil_test import samples
import ctypes as ct

CAT=ct.CDLL(str(ROOT/'libcatalog.so'))
_f64=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
_i32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
CAT.search_glasses.argtypes=[_f64,_f64,_f64,ct.c_int,ct.c_int,ct.c_int,_f64,_i32,_f64]
CAT.search_glasses.restype=ct.c_int
# index offset basis. Rows map physical d,C,F offsets to dimensionless coordinates.
TRANSFORM=np.array([[1.,0.,0.],[0.,-1.,1.],[1.,-.7,-.3]])/np.array([[.06],[.004],[.00012]])
REVERT=np.linalg.inv(TRANSFORM)
@lru_cache(1)
def unique():
    idx=np.unique(catalog()[0],axis=0,return_index=True)[1]
    return np.sort(idx)
@lru_cache(1)
def canonical():
    c=catalog()[0]
    _,first,inv=np.unique(c,axis=0,return_index=True,return_inverse=True)
    return first[inv]
def key(ids):return tuple(canonical()[ids].tolist())
ORDER=(5,4,3,0,2,1)

def newchart(z,f,free,beta,cylinder,which='6b',rim=5,margin=.32,buff=.006):
    return LocalChart(np.asarray(z),f,free,k=5,beta=beta,cylinder=cylinder,rim=rim,
           margin=margin,buff=buff,evaluator=samples(which,rim))

class Triangular:
    def __init__(self,chart,damp=.00045,trust=.00035,grids=None,order=ORDER):
        self.chart=chart;self.z=chart.z
        self.order=np.asarray(order,dtype=int)
        self.restore=np.argsort(self.order)
        P=chart.P;self.units=P.units
        self.a=A=chart.B*self.units
        self.lo=(P.lo-P.x0)/self.units;self.hi=(P.hi-P.x0)/self.units
        self.damp=damp;self.trust=trust
        self.b=chart.r
        self.d=D=np.hstack([chart.D[:,i::6]@REVERT for i in self.order])
        self.n=n=A.shape[1]
        T=np.column_stack([A,D,self.b])
        T=np.vstack([T,np.diag(np.r_[np.full(n,damp),np.full(18,trust),0.])[:-1]])
        R=np.linalg.qr(T,mode='r')
        self.Z=R[:n,:n];self.J=R[:n,n:-1];self.u=R[:n,-1]
        self.R=np.ascontiguousarray(R[n:-1,n:-1])
        self.w=R[n:-1,-1];self.gamma=float(R[-1,-1]**2)
        self.H=self.Z.T@self.Z
        self.book=catalog()[0];self.ref=optics(self.z)
        if grids is None:grids=np.tile(unique(),(6,1))
        self.grids=np.asarray(grids)[self.order]
        self.size=self.grids.shape[1]
        self.xyz=np.ascontiguousarray((self.book[self.grids]-self.ref[self.order,None,:])@TRANSFORM.T)
        self.nqp=0
    def dual(self,b):
        q=np.linalg.solve(self.Z.T,b)
        t=np.linalg.solve(self.R.T,-self.J.T@q)
        v=self.gamma-2.*(b@np.where(b>=0.,self.hi,self.lo)+q@self.u+t@self.w)-q@q-t@t
        return self.w+t,float(v)
    def offsets(self,ids):
        return ((self.book[np.asarray(ids)[self.order]]-self.ref[self.order])@TRANSFORM.T).ravel()
    def price(self,ids,b):
        v,c=self.dual(b)
        d=v+self.R@self.offsets(ids)
        return float(c+d@d)
    def fit(self,ids=None):
        x=np.zeros(18) if ids is None else self.offsets(ids)
        c=self.u+self.J@x
        g=self.Z.T@c
        y=sqp(self.H,g,self.lo,self.hi)
        self.nqp+=1
        s=self.Z@y+c;t=self.R@x+self.w
        total=float(s@s+t@t+self.gamma)
        b=-self.Z.T@s
        b=np.where(y>=self.hi-1.e-9,np.maximum(0.,b),np.where(y<=self.lo+1.e-9,np.minimum(0.,b),0.))
        # The stationarity residual (after extracting bound forces) determines
        # primal/dual gap apart from complementarity and floating point.
        dual=self.Z.T@s+b
        coeff=np.linalg.solve(self.Z.T,dual)
        gap=coeff@coeff+2.*b@(np.where(b>=0.,self.hi,self.lo)-y)
        return dict(ids=ids,cost=total,delta=y*self.units,b=b,raw=float(total-self.trust**2*(x@x)-
                  self.damp**2*(y@y)),qp_gap=float(gap))
    def query(self,b,k,maxgroups=9000):
        w,c=self.dual(b);w=np.ascontiguousarray(w)
        vals=np.zeros(k);out=np.zeros((k,6),np.int32);extra=np.zeros(5)
        m=CAT.search_glasses(self.R,w,self.xyz,self.size,k,maxgroups,vals,out,extra)
        require(m>0,'no catalog query')
        ids=self.grids[np.arange(6),out[:m]][:,self.restore]
        edge=extra[3]
        floor=float(min(extra[4],edge)+c)
        return ids,vals[:m]+c,dict(nodes=int(extra[0]),tried=int(extra[1]),leaves=int(extra[2]),
              complete=bool(extra[4]<=edge),floor=floor if np.isfinite(floor) else float(vals[m-1]+c))
    def singles(self,b,current,k):
        # Include all 6*(107-1) genuine single substitutions with the same profile.
        w,c=self.dual(b);x=self.offsets(current)
        hist=[];ids=[]
        for j,i in enumerate(self.order):
            dc=self.xyz[j]-x[3*j:3*j+3]
            r=w+self.R@x+dc@self.R[:,3*j:3*j+3].T
            row=np.tile(current,(len(dc),1));row[:,i]=self.grids[j]
            hist.append(np.sum(r*r,axis=1)+c);ids.append(row)
        h=np.concatenate(hist);g=np.vstack(ids)
        order=np.argsort(h,kind='stable')
        order=order[(canonical()[g[order]]!=canonical()[current]).any(axis=1)][:k]
        return g[order],h[order],dict(nodes=6,tried=len(h),leaves=len(h),complete=True,floor=float(h[order[-1]]))
    def top(self,seen=(),keep=1,k=8,rounds=2,maxgroups=9000,current=None,zero=False):
        b=np.zeros(self.n) if zero else self.fit()['b']
        results={};lower=0.;logs=[]
        for j in range(rounds):
            if current is None:ids,values,report=self.query(b,k,maxgroups)
            else:ids,values,report=self.singles(b,np.asarray(current),k)
            floor=report['floor']
            for g,bound in zip(ids,values):
                code=key(g)
                if code in results or code in seen:continue
                if len(results)>=keep and bound>=cands[keep-1]['cost']:
                    floor=min(floor,bound);break
                row=self.fit(g)
                results[code]=row
                cands=sorted(results.values(),key=lambda u:u['cost'])
            lower=max(lower,floor)
            logs.append(dict(report,best=values[0],probed=len(results),remaining=lower))
            if len(results)>=keep and lower>=cands[keep-1]['cost']-1.e-13:break
            if results and not zero:b=cands[0]['b']
            k=min(256,2*k)
        s=cands[:keep] if results else []
        gap=max(0.,s[0]['cost']-lower) if s else None
        return s,dict(rounds=logs,qp=self.nqp,gap=gap,grid=self.size**6 if current is None else (self.size-1)*6)

