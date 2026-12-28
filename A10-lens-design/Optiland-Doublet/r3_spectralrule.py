"""Joint chromatic, angular and pupil cubature without consulting any lens.

A discrete colour coordinate has degree two. Three spectra form an
orthogonal basis 1, (5,-1,-4), (1,-3,2) with equal wavelength weights.
"""
import numpy as np
from r3_fieldrule import combinations,target,combined,unfold
from time import monotonic
from pathlib import Path
import json,sys


COLOUR=((1,1,1),(5,-1,-4),(1,-3,2))


def layout(code):
    if len(code)==5:code=code*3
    assert len(code)==15
    seq=[list(map(int,code[i:i+5])) for i in (0,5,10)]
    raw=[]
    for c,group in enumerate(seq):
        n,k,f=combined(group)
        for i,field in enumerate(f):
            raw.append([c,field,i<k])
    raw=np.array(sorted(raw,key=lambda x:not x[2]),dtype=int)
    return len(raw),int(raw[:,2].sum()),raw[:,1],raw[:,0]


def laws(L):
    assert L in (5,7,9,11)
    rows=[]
    for a in range(3):
        h=L-2*a
        targets=combinations(h)
        if h==1:
            targets=[(0,0,tuple(row))for row in np.eye(3)]+[(1,0,(1,1,1))]
        for i,j,u in targets:rows.append((a,i,j,u))
    return rows


def basis(t,v,L):
    r=2.*t-1.;s=2.*v-1.
    z=np.ones_like(t);q=np.zeros_like(t)
    A=[z,r];B=[q,2.*z]
    for k in range(1,L):
        A.append(((2*k+1)*r*A[-1]-k*A[-2])/(k+1))
        B.append(((2*k+1)*(r*B[-1]+2.*A[-2])-k*B[-2])/(k+1))
    p=[z,s];w=[q,2.*z]
    for k in range(1,L//2):
        p.append(2.*s*p[-1]-p[-2])
        w.append(4.*p[-2]+2.*s*w[-1]-w[-2])
    b=np.arange(L//2+1)[:,None]
    h=t**b;d=b*(t**np.maximum(b-1,0))
    return np.array(A),np.array(B),p*h,p*d,w*h


class System:
    def __init__(self,L,code):
        self.L=L;self.code=code
        self.n,self.k,self.f,self.c=layout(code)
        self.rows=laws(L)
        self.m=len(self.rows)
        self.p=2*self.n+self.k
        i,j,M,R=[],[],[],[]
        for a,g,h,u in self.rows:
            i.append(g);j.append(h)
            v=np.array(COLOUR[a])
            s=1.4**h/max(abs(v))
            M.append(s*v[self.c]*np.asarray(u)[self.f])
            R.append(3*sum(u)if a==0 and g==0 and h==0 else 0.)
        self.i=np.array(i);self.j=np.array(j)
        self.M=np.array(M);self.r=np.array(R)
    def fun(self,x):
        n,k=self.n,self.k
        t=x[:n];m=x[n:2*n];v=np.r_[x[2*n:],np.zeros(n-k)]
        A,B,h,d,e=basis(t,v,self.L)
        a=A[self.i]*self.M;b=h[self.j]
        p=a*b
        return p@m-self.r,np.hstack(((B[self.i]*self.M*b+a*d[self.j])*m,p,
                                       (a*e[self.j])[:,:k]*m[:k]))
    def guess(self,rng):
        n,k=self.n,self.k
        t=np.empty(n);m=np.empty(n);v=np.empty(k)
        for row in range(9):
            ids=np.flatnonzero(3*self.c+self.f==row)
            pairs=ids[ids<k];singles=ids[ids>=k]
            for group in (pairs,singles):
                r=len(group)
                if not r:continue
                x=(np.arange(r)+rng.uniform(.13,.87,r))/r
                t[group]=.5-.49*np.cos(np.pi*x)
                m[group]=rng.uniform(.69,1.31,r)*(1.55 if group[0]<k else 1.)
            m[ids]/=m[ids].sum()
            if len(pairs):
                v[pairs]=rng.permutation(np.linspace(.20,.97,len(pairs))) if len(pairs)>1 else rng.uniform(.35,.85)
        return np.r_[t,m,v]
    def solve(self,rng,limit=220):
        from scipy.optimize import least_squares
        x0=self.guess(rng)
        # A channel with a single point has mass exactly one by construction.
        ind=np.flatnonzero(np.bincount(self.f+3*self.c,minlength=9)[self.f+3*self.c]>1)
        act=np.r_[np.arange(self.n),self.n+ind,2*self.n+np.arange(self.k)]
        def build(u):
            z=x0.copy();z[act]=u
            return z
        def f(u):return self.fun(build(u))[0]
        def g(u):return self.fun(build(u))[1][:,act]
        q=least_squares(f,x0[act],jac=g,bounds=(.000005,.999995),method='trf',
            max_nfev=limit,ftol=2.e-14,gtol=2.e-14,xtol=2.e-14)
        err=float(np.max(abs(q.fun)))
        x=build(q.x)
        margin=float(min(min(x[act]),1.-max(x[act])))
        return dict(code=self.code,degree=self.L,points=self.n+self.k,x=x.tolist(),
            margin=margin,error=err,calls=q.nfev)


def read(row):
    n,k,field,channel=layout(row['code'])
    x=np.array(row['x']);t=x[:n];w=x[n:2*n];v=np.r_[x[2*n:],np.zeros(n-k)]
    return [unfold([(int(f),r,r*y,m)for f,c,r,y,m in zip(field,channel,t,v,w)if c==j])for j in range(3)]


def seek(name,L,tries,codes,seed=83359,limit=220):
    outfile=Path('runs/'+name+'.json')
    assert not outfile.exists(),name
    t=monotonic();rng=np.random.default_rng(seed);result=[];best=[]
    for code in codes.split(','):
        sys0=System(L,code)
        count=0;record=None
        # Independent numerical direction to catch basis derivative mistakes.
        z=sys0.guess(rng);v=rng.normal(size=len(z))
        err=np.max(abs(sys0.fun(z+1.j*1.e-19*v)[0].imag*1.e19-sys0.fun(z)[1]@v))
        assert err<1.e-9,err
        for j in range(tries):
            r=sys0.solve(rng,limit)
            if record is None or r['error']<record['error']:record=r
            if r['error']<1.e-9:
                result.append(r);count+=1
                if count>=2:break
        best.append(record)
        print(code,sys0.n+sys0.k,sys0.p,sys0.m,count,record['error'],record['margin'],round(monotonic()-t,2))
    data=dict(seed=seed,degree=L,samples=tries,codes=codes,limit=limit,solutions=result,best=best)
    outfile.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':seek(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],*map(int,sys.argv[5:]))

