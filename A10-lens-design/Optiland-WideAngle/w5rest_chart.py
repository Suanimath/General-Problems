"""Exact two-element transfer inverses for the wide-angle system.

Compare in (height, n*angle), with air reference planes at the two outer
vertices. If a vertex touches a third lens, the coincident air transitions
compose algebraically and are never sent to the physical tracer.
"""
from pathlib import Path
from dataclasses import dataclass
from functools import cached_property
import numpy as np
import json, time, os, sys
ROOT=Path('w5rest_runs')
def read(path):
    return json.loads(Path(path).read_bytes())
def put(path,obj):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.%d.tmp'%os.getpid())
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)

CAT=read('glass.json')
NAMES=list(CAT)
INDEX={n:i for i,n in enumerate(NAMES)}
N=np.array(list(CAT.values()))
BULK=read('runs/bulk_power.json')['known']
ABS=np.array([BULK.get(k,[np.nan]*3) for k in NAMES])
VALID=np.flatnonzero(np.isfinite(ABS).all(1))
assert not set(read('excluded.json')).intersection(np.array(NAMES)[VALID])
def matrix(a,n,m):
    """Return A,B,D for c[0:4],t_left,g,t_right; convention y'=Ay+Bp."""
    c,d,e,f,t,g,r=np.moveaxis(np.asarray(a),-1,0)
    u,v=t/n,r/m
    p,q=(1.-n)*d,(m-1.)*e
    b=u+g+v-u*(g+v)*p-v*(g+u)*q+u*v*g*p*q
    A=1.-(g+v)*p-v*q+g*v*p*q-b*(n-1.)*c
    D=1.-u*p-(g+u)*q+u*g*p*q-b*(1.-m)*f
    return A,b,D

def multiply(a,n,m):
    c,d,e,f,t,g,r=np.moveaxis(np.asarray(a),-1,0)
    A=np.ones_like(np.asarray(c+d+e+f+t+g+r+n+m))
    C=np.zeros_like(A);D=A.copy();B=C.copy()
    for power,L in (((n-1)*c,t/n),((1-n)*d,g),((m-1)*e,r/m),((1-m)*f,0.)):
        C=C-power*A;D=D-power*B
        A=A+C*L;B=B+D*L
    return np.stack((A,B,C,D),-1)

class Anchor:
    def __init__(self,key='s4ash'):
        z=read('models/'+key+'.json')
        assert z['slot']==13 and z['contacts']==[3]
        self.key=key;self.z=z
        self.a=np.array(z['physical'])
        self.ids=np.array([INDEX[k] for k in z['ids']])
        assert np.isin(self.ids,VALID).all()
        q=np.array(z['interface_clear_radii_mm'])
        assert len(q)==15
        self.fixed=np.insert(q,5,q[5])
        r=self.fixed.reshape(8,2).max(1)
        r[2:4]=max(r[2:4])
        self.r=r
    def pair(self,k):
        return Block(self,k)

@dataclass
class Block:
    data:Anchor
    k:int           # left element numbered from 1
    def __post_init__(self):
        k=self.k;d=self.data
        assert 1<=k<=7
        self.l=k-1
        self.ij=np.array([k-1,k])
        j=2*(k-1);self.sl=np.r_[j:j+4,j+16:j+19]
        self.orig=d.a[self.sl]
        self.n0,self.m0=N[d.ids[self.ij],1]
        self.A,self.B,self.D=matrix(self.orig,self.n0,self.m0)
        self.M=multiply(self.orig,self.n0,self.m0)
        self.T=sum(self.orig[4:]);self.R=max(d.r[self.ij])
    @property
    def J(self):return self.data.ids[self.ij]
    def envelope(self,min_t=2.,R=None,domain=VALID):
        """Continuous upper bound on B for a fixed-length cemented pair.
        Extremal reciprocal indices suffice since B is affine in both.
        """
        T=self.T;R=self.R if R is None else R
        lo=1./N[domain,1].max();hi=1./N[domain,1].min()
        q=np.clip((T-R)/2.,min_t,T-min_t)
        return T*hi+(hi-lo)*max(0.,q*(T-q-R)/R)

    def air(self,n,m,t,g,inner=None,total=None):
        """d-line exact chart with one free inner power. E2 and E4 touch
        the original E3/E4 cement on the right/left, respectively.
        """
        A,B,D=self.A,self.B,self.D
        r=(self.T if total is None else total)-g-t
        u,v=t/n,r/m
        if self.k==4:
            z=A+B*(n-1.)*self.orig[0]
            q=(u*z+g+v-B)/(g*v)
            p=(1.-v*q-z)/(g+v-v*g*q)
        elif self.k==2:
            z=D+B*(1.-m)*self.orig[3]
            p=(v*z+g+u-B)/(g*u)
            q=(1.-u*p-z)/(g+u-u*g*p)
        else:
            p=(1.-self.n0)*self.orig[1] if inner is None else inner
            q=(u+v+g-u*(g+v)*p-B)/(v*(g+u-u*g*p))
        c=(1.-(g+v)*p-v*q+g*v*p*q-A)/(B*(n-1.))
        f=(1.-u*p-(g+u)*q+u*g*p*q-D)/(B*(1.-m))
        return np.stack(np.broadcast_arrays(c,p/(1.-n),q/(m-1.),f,t,g,r),-1)

    def contact(self,n,m,t,total=None):
        A,B,D=self.A,self.B,self.D
        r=(self.T if total is None else total)-t
        u=t/n;v=r/m
        K=(u+v-B)/(u*v)
        h=K/(m-n)
        c=(1.-v*K-A)/(B*(n-1.))
        f=(1.-u*K-D)/(B*(1.-m))
        return np.stack(np.broadcast_arrays(c,h,h,f,t,0.,r),-1)

    def intervals(self,n,m,R=None,total=None,min_t=2.,cap=1.):
        """Necessary and sufficient *paraxial + cap* constraints, unequal n,m.
        Ignores edges, vignetting and additional curvatures fixed by
        adjacent contacts. These constraints can only shrink the interval.
        """
        A,B,D=self.A,self.B,self.D
        T=self.T if total is None else total
        h=cap/(self.R if R is None else R)
        n,m=np.broadcast_arrays(n,m)
        lo=np.full(n.shape,min_t,dtype=float);hi=np.full(n.shape,T-min_t,dtype=float)
        x=n*m*B;w=np.abs(m-n)*h
        # Equal-index products satisfying B=T/n need a separate planar branch.
        special=(n==m)&(np.abs(T/n-B)<3.e-11)
        if np.any(special):raise ArithmeticError('equal-index neutral pair')
        ok=(n!=m)&(B>0.)
        def linear(a,b):  # a+b*t <= 0
            nonlocal lo,hi,ok
            ok&=(b!=0.)|(a<=5.e-13)
            cut=np.divide(-a,b,where=b!=0.,out=np.zeros_like(lo))
            np.maximum(lo,cut,out=lo,where=b<0.)
            np.minimum(hi,cut,out=hi,where=b>0.)
        for s in (-1.,1.):
            # left cap   |nmB - n(T-t) - Am t| <= B (n-1)m t/R
            # right cap  |nmB - m t - Dn(T-t)| <= B (m-1)n(T-t)/R
            linear(s*(x-n*T),s*(n-A*m)-h*B*(n-1.)*m)
            f=h*B*(m-1.)*n
            linear(s*(x-D*n*T)-f*T,s*(D*n-m)+f)
            # |nT + (m-n)t - nmB| <= |m-n| t(T-t)/R
            b=s*(m-n)-w*T
            c=s*(n*T-x)
            det=b*b-4.*w*c
            ok&=det>=-1.e-13
            rad=np.sqrt(np.maximum(det,0.));den=np.where(ok,2.*w,1.)
            lo=np.maximum(lo,(-b-rad)/den);hi=np.minimum(hi,(-b+rad)/den)
        return lo,hi,ok&(lo<=hi+2.e-11)

    def fixed_left(self,n,m):
        """Curvature forced by equal face at shared E3-E4 boundary."""
        T,A,B=self.T,self.A,self.B
        assert self.k==4
        return n*(m*B-T)/(m*(A+B*(n-1.)*self.orig[0])-n)
    def fixed_right(self,n,m):
        T,D,B=self.T,self.D,self.B
        assert self.k==2
        r=m*(n*B-T)/(n*(D+B*(1.-m)*self.orig[3])-m)
        return T-r

def count(block,chunk=32,R=None,total=None,clock=lambda:None,sel=VALID):
    """Catalogue ordered pair count. No ray claims."""
    start=time.process_time();nr=0;nshort=0;mid=[];err=0.
    for a in range(0,len(sel),chunk):
        clock()
        n,m=np.broadcast_arrays(N[sel[a:a+chunk,None],1],N[sel[None,:],1])
        lo,hi,ok=block.intervals(n,m,R=R,total=total)
        nr+=int(ok.sum())
        if block.k in (2,4):
            t=(block.fixed_left if block.k==4 else block.fixed_right)(n,m)
            ok&=(t>=lo-1.e-10)&(t<=hi+1.e-10)
        else:t=(lo+hi)*.5
        nshort+=int(ok.sum())
        if not np.any(ok):continue
        v=block.contact(n[ok],m[ok],t[ok],total)
        err=max(err,float(np.max(abs(multiply(v,n[ok],m[ok])-block.M))))
        assert np.max(abs(v[:,:4]))*(R or block.R)<=1.+2.e-8
        if block.k in (2,4):
            idx=0 if block.k==4 else 3
            assert np.max(abs(v[:,idx]-block.orig[idx]))<1.e-8
        mid.append(float(np.max((hi-lo)[ok])))
    return dict(k=block.k,pairs=len(sel)**2,after_cap=nr,after_fixed=nshort,
                widest=max(mid) if mid else 0.,max_matrix_error=err,cpu=time.process_time()-start)

def validate(src='s4ash',how='count'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    data=Anchor(src);rng=np.random.default_rng(87009);out=[]
    for i in range(1,8):
        b=data.pair(i);n,m=rng.uniform(1.431,2.145,(2,4096))
        g,t=rng.dirichlet([2.,2.,2.],len(n)).T[:2]*(b.T-4.0004)
        g+=.0004;t+=2.
        q=rng.uniform(-.06,.06,len(n))
        air=b.air(n,m,t,g,q)
        err_a=float(abs(multiply(air,n,m)-b.M).max())
        assert err_a<1.e-6,err_a
        if i in (2,4):
            j=0 if i==4 else 3
            assert abs(air[:,j]-b.orig[j]).max()<1.e-8
        t=rng.uniform(2.,b.T-2.,len(n))
        c=b.contact(n,m,t)
        lo,hi,ok=b.intervals(n,m)
        direct=(abs(c[:,:4]).max(1)*b.R<=1.)
        assert np.array_equal(direct,ok&(lo<=t)&(hi>=t))
        err_c=float(abs(multiply(c,n,m)-b.M).max())
        assert err_c<1.e-5,err_c
        t0,g0=b.orig[4:6]
        ident=(b.contact(b.n0,b.m0,t0) if i==3 else b.air(b.n0,b.m0,t0,g0))
        err_i=float(abs(ident-b.orig).max())
        assert err_i<1.e-9,err_i
        origin=(0 if i==3 else float(b.envelope()-b.B))
        row=dict(i=i,R=float(b.R),length=float(b.T),B=float(b.B),
                 upper=float(b.envelope()),max_air=err_a,max_cement=err_c,max_identity=err_i)
        if how=='count' and i!=3:
            row['catalogue']=count(b)
        out.append(row)
        print(i,round(origin,5),row.get('catalogue',{}),flush=True)
        put(ROOT/(src+'_bounds_'+how+'.json'),out)
if __name__=='__main__':validate(*sys.argv[1:])
