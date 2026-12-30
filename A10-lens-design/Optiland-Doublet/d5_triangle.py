"""Exact compact triangle of necessary conditions for a positive
second-surface d-line height. Global lower bounds on a Gaussian response
fit, not on RMS, by rational bivariate Bernstein coefficients.
"""
from d5_dualq import *
from fractions import Fraction as F
from math import comb,nextafter,inf
from functools import lru_cache
import heapq
def meanpoly(x,sgn):
    return np.nextafter((x[1:]+x[:-1])*.5,sgn)
def split(a,axis):
    # First three layers are p_lo, d_lo and -d_hi. Last is -p_hi.
    s=a.swapaxes(axis+1,0)
    l=np.empty_like(s);r=np.empty_like(s)
    for i in range(len(s)):
        l[i]=s[0];r[-1-i]=s[-1]
        if len(s)>1:s=meanpoly(s,-np.inf)
    return l.swapaxes(axis+1,0),r.swapaxes(axis+1,0)
def lo(a):
    x=nextafter(float(a),-inf)
    assert F(x)<=a
    return x
def lower(c):
    p,d,nd,np0=c
    assert d.min()>0
    return float(np.nextafter(np.minimum(p/d,p/(-nd)).min(),-np.inf))
def ratio(c):
    p,d,nd,np0=c
    assert d.min()>0
    return np.nextafter(np.maximum(-np0/d,np0/nd),np.inf)
def upper(c,rect):
    q=ratio(c)[::c.shape[1]-1,::c.shape[2]-1]
    i,j=np.unravel_index(np.argmin(q),q.shape)
    return float(q[i,j]),[rect[i],rect[2+j]]
def poly(x):
    return x if isinstance(x,Poly)else Poly({(0,0):F(x)})
class Poly:
    def __init__(self,a):self.a={k:F(v)for k,v in a.items()if v}
    def __neg__(self):return Poly({k:-v for k,v in self.a.items()})
    def __add__(self,b):
        a=self.a.copy()
        for k,v in poly(b).a.items():a[k]=a.get(k,0)+v
        return Poly(a)
    __radd__=__add__
    def __sub__(self,b):return self+-poly(b)
    def __rsub__(self,b):return -self+b
    def __mul__(self,b):
        a={}
        for (i,j),v in self.a.items():
            for (k,l),u in poly(b).a.items():
                t=(i+k,j+l);a[t]=a.get(t,0)+u*v
        return Poly(a)
    __rmul__=__mul__
    def evaluate(self,x,y):
        return sum(v*F(x)**i*F(y)**j for (i,j),v in self.a.items())
def aperture(n,Y):
    u,z,B,k,A=map(F,Y)
    n=F(n);s=n-1
    assert 0<B<1 and u>0 and s>0
    # 1/sin(3 deg) < 19.108. Keep a rational outer bound of 19.11.
    # The mechanical radius of either front face reaches 6.2499 mm.
    K=u*F('6.2499')/(101*s)
    l=(1-B)/(B-K);h=F('18.11')*s/n
    assert 0<K<B and 0<l<h
    return K,l,h,B
def variables(n,Y):
    K,l,h,B=aperture(n,Y)
    x,y=Poly({(1,0):1}),Poly({(0,1):1})
    r=l+(h-l)*x
    t=K*r+((B-K)*r+B-1)*y
    return r,t
def prof(n,Y,C):
    r,t=variables(n,Y);s=F(n)-1
    D=t*(1+r)*(1+r)
    # w=r*(t-r)/(t*(1+r)), e=Y(s+w), l=Y(s+n*r)
    w=r*(t-r)*(1+r)
    e=(t-r)*(s*t*(1+r)+r*(t-r))
    l=(t-r)*t*(1+r)*(s+F(n)*r)
    core=[D,w,e,r*D,l]
    # C's entries are the exact binary64 transfer operator for this test.
    # No assertion about higher precision material files is needed.
    P=poly(0)
    for row in C:
        q=sum(F(a)*f for a,f in zip(row,core))
        P=P+q*q
    return P,D*D
def bern(p):
    assert all(i<=8 and j<=4 for i,j in p.a)
    M=np.zeros((9,5),object)
    for (i,j),v in p.a.items():M[i,j]=v
    for k in range(2):
        a=M.swapaxes(k,0);T=np.zeros_like(a);d=len(a)-1
        for i in range(d+1):
            for j in range(i+1):T[i]+=a[j]*F(comb(i,j),comb(d,j))
        M=T.swapaxes(k,0)
    return M
def rootcell(n,Y,C):
    P,Q=prof(n,Y,C)
    a,b=bern(P),bern(Q)
    assert min(b.flat)>0
    return np.array([[[lo(v)for v in r]for r in t] for t in [a,b,-b,-a]])
def global_fit(c,eps=1.e-10,cap=40000):
    # Heap branch and bound on positive-denominator rational Bernstein forms.
    initial=(0.,1.,0.,1.);val,uv=upper(c,initial)
    stack=[(lower(c),0,0,c,initial)]
    i=1;maximum=0
    while stack and i<cap and val-stack[0][0]>eps:
        lower0,depth,_,v,rect=heapq.heappop(stack)
        maximum=max(maximum,depth)
        # After 47 binary splits of a coordinate, keep splitting in the
        # dyadic domain and use the reported float position only as a guide.
        Y=ratio(v)
        d=[np.max(abs(np.diff(Y,2,axis=j))) for j in (0,1)]
        k=int(d[1]>d[0])
        mid=(rect[2*k]+rect[2*k+1])*.5
        for high,u in enumerate(split(v,k)):
            w=list(rect);w[2*k+1-high]=mid
            goal,point=upper(u,w)
            if goal<val:val,uv=goal,point
            lb=lower(u)
            if lb<=val:
                heapq.heappush(stack,(lb,depth+1,i,u,tuple(w)))
            i+=1
    lb=min(val,stack[0][0]) if stack else val
    return dict(lower=lb,upper=val,uv=uv,depth=maximum,nodes=i,success=val-lb<=eps)
def geo(n,Y,uv):
    K,l,h,B=aperture(n,Y);a,b=map(F,uv)
    r=l+(h-l)*a
    t=K*r+((B-K)*r+B-1)*b
    return np.array([float((t-r)/(1+r)),float(t)])
def test(tag='d5_triangle',count='8',seed='79005',damping='.0,.003,.1',key='d5_bestApex'):
    from r3_glass import pupil
    assert pupil()[2][2,0,0]>1./19.11
    t0=time.monotonic()
    x,gl,obj=scene(key)
    pa=pairs(1)
    idx=np.random.default_rng(int(seed)).choice(len(pa),int(count),replace=False)
    I=np.vstack([load(k)[1]for k in ['d5_bestApex','d5_thawBPM','d5_thawNBM','d5_bestLift']]+[pa[idx]])
    L=G[I]
    start=inj(L,obj,x)
    rows=[]
    for d in map(float,damping.split(',')):
        C=system(L,obj,basis(L,*start.T,False),d)
        local,v,steps=primal(C,L,start)
        check=primal_dual(C,L,local)
        solved=[]
        for j,i in enumerate(I):
            n=L[j,0,1];t=rootcell(n,obj['Y'],C[j])
            r=global_fit(t)
            p=geo(n,obj['Y'],r['uv'])
            val=merit(C[j:j+1],basis(L[j:j+1],p[:1],p[1:],False))[0]
            assert r['lower']-1.e-10<=val<=r['upper']+1.e-10,(j,n,p,r,val)
            a=aslens(L[j:j+1],obj,p[None,:],obj['f'])
            s=assess0(a,i[None,:],np.array([10],np.int32),4,7)
            r.update(k=j,d=d,indices=i.tolist(),names=[names[m]for m in i],global_shape=p.tolist(),
                recomputed=float(val),screen=s[0].tolist(),local=local[j].tolist(),local_score=float(v[j]),
                dual_psd=bool(check['ev'][j]>0.),system=C[j].tolist())
            rows.append(r);solved.append(r['success'])
        out=dict(key=key,count=int(count),seed=int(seed),rows=rows,base=obj['Y'].tolist(),
              elapsed=time.monotonic()-t0)
        Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
        print(d,len(solved),sum(solved),max(q['nodes']for q in rows),rows[len(rows)-len(solved)]['upper'],out['elapsed'],flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
