"""Integrate the summed Gram form of an optical system, linking all fields.

Variables t = squared pupil radius, w = field * normalized vertical pupil
coordinate and u = field squared, normalized field 0, 1/2 and 1 respectively.
The centroids remain separate by field, shared by wavelength.
"""
from fractions import Fraction as F
from math import comb
from pathlib import Path
from time import monotonic
import numpy as np
import json,sys


def seven():
    # Each entry: field, squared radius, y^2, total weight in this field.
    # Positive y^2 means two representatives, except at field 0.
    return [(0,F(5,24),F(0),F(12,19)),(0,F(1),F(0),F(7,19)),
            (1,F(1,2),F(1,4),F(1)),(2,F(17,24),F(17,48),F(12,17)),
            (2,F(0),F(0),F(5,17))]


def target(i,j):
    return F(comb(2*j,j),4**j*(i+j+1))


def test3():
    rows=seven()
    u=(F(0),F(1,4),F(1))
    assert all(0<=y2<=t<=1 and m>0 for f,t,y2,m in rows)
    proof=[]
    for j in range(2):
        for i in range(4-2*j):
            for k in range(4-2*j-i):
                truth=sum(b**(k+j)for b in u)*target(i,j)
                value=sum(m*t**i*y**j*u[f]**(k+j)for f,t,y,m in rows)
                assert truth==value
                proof.append([i,2*j,k,str(value/3)])
    for d in range(3):
        assert sum(m for f,t,y,m in rows if f==d)==1
        if d:assert sum(m*y for f,t,y,m in rows if f==d)==F(1,4)
    return proof


def unfold(rows):
    tables=[[],[],[]]
    for f,t,y2,m in rows:
        x=np.sqrt(float(t-y2));y=np.sqrt(float(y2));m=float(m)
        if y2>0:
            tables[f].extend([[x,y,m/2.],[x,-y,m/2.]])
        else:tables[f].append([x,y,m])
    return [np.array(a)for a in tables]


def combined(layout):
    a,b,c,d,e=layout
    k,n=b+d,sum(layout)
    return n,k,np.array([1]*b+[2]*d+[0]*a+[1]*c+[2]*e)


def rows_of(record):
    n,k,field=combined(record['layout'])
    x=np.array(record['x'])
    t,m,v=x[:n],x[n:2*n],np.r_[x[2*n:],np.zeros(n-k)]
    return [(int(f),r,r*a,w) for f,r,a,w in zip(field,t,v,m)]


def get(order,src='r3interfield'):
    if order==3:return unfold(seven())
    info=json.loads(Path('runs/'+src+'.json').read_text())
    return unfold(rows_of(next(r for r in info['tests']if r['degree']==order)))


def combinations(degree):
    # Work with the independent field moments. For j=0 and i=degree-1
    # the two constraints are sums with weights (1,1,1) and (0,1/4,1).
    laws=[]
    for j in range((degree+1)//2):
        for i in range(degree+1-2*j):
            h=i+2*j
            if j==0:
                cs=[(1,1,1)] if h==degree else ([(1,1,1),(0,.25,1)] if h==degree-1 else np.eye(3))
            else:
                cs=[(0,.25**j,1)] if h==degree else np.eye(3)[1:]
            for weights in cs:laws.append((i,j,tuple(weights)))
    return laws


class System:
    def __init__(self,degree,layout):
        from r3_sparse7 import basis,layout as ly
        self.basis=basis
        self.degree=degree
        self.layout=layout
        self.n,self.k,self.field=combined(layout)
        self.size=2*self.n+self.k
        self.laws=combinations(degree)
        self.m=len(self.laws)
        loc={tuple(key):i for i,key in enumerate(ly.T)}
        self.ix=[loc[i,j]for i,j,w in self.laws]
        matrix=np.array([c for i,j,c in self.laws],float)
        # Rescale equations for better conditioning.
        self.C=matrix[:,self.field]*np.array([1.5**j for i,j,_ in self.laws])[:,None]
        self.right=np.array([sum(c) if (i,j)==(0,0) else 0. for i,j,c in self.laws])

    def fun(self,x):
        n,k=self.n,self.k
        t,m,v=x[:n],x[n:2*n],np.r_[x[2*n:],np.zeros(n-k)]
        p,q,b=(a[self.ix]*self.C for a in self.basis(t,v))
        return p@m-self.right,np.hstack((q*m,p,b[:,:k]*m[:k]))

    def initial(self,rng):
        n,k=self.n,self.k
        t=np.empty(n);m=np.empty(n);v=np.empty(k)
        for f in range(3):
            ids=np.flatnonzero(self.field==f)
            pairs=ids[ids<k];singles=ids[ids>=k]
            for idx in (pairs,singles):
                # Chebyshev-like initial radii and weights.
                d=len(idx)
                if d==0:continue
                z=(np.arange(d)+rng.uniform(.18,.82,d))/d
                t[idx]=.5-.48*np.cos(np.pi*z)
                m[idx]=rng.uniform(.7,1.22,d)*(1.5 if idx[0]<k else 1.)
            m[ids]/=m[ids].sum()
            if len(pairs):
                v[pairs]=rng.uniform(.11,.99,len(pairs))
        return np.r_[t,m,v]

    def solve(self,start,limit=150,mode='lm'):
        from scipy.optimize import least_squares
        from scipy.linalg import qr
        # Retain independent columns, fixing the others to seed values.
        n=self.size;optim=n>self.m
        mask=np.arange(n)
        if optim and mode=='lm':
            mask=qr(self.fun(start)[1],pivoting=True,mode='economic')[2][:self.m]
        def full(u):
            x=start.copy()
            x[mask]=u
            return x
        def ff(u):return self.fun(full(u))[0]
        def df(u):return self.fun(full(u))[1][:,mask]
        choice=dict(method='lm')if mode=='lm' else dict(method='trf',bounds=(.00001,.99999))
        q=least_squares(ff,start[mask],jac=df,max_nfev=limit,gtol=2.e-14,ftol=2.e-14,xtol=2.e-14,**choice)
        x=full(q.x)
        err=float(np.max(abs(q.fun)))
        margin=float(min(np.min(x),1.-np.max(x)))
        result=dict(degree=self.degree,layout=self.layout,points=int(self.n+self.k),
                x=x.tolist(),residual=err,margin=margin,calls=q.nfev)
        return result


def seek(label,degree,rounds,configs,mode='lm',seed=513713):
    assert not Path('runs/'+label+'.json').exists(),label
    rng=np.random.default_rng(int(seed));t=monotonic()
    win=[];summary=[]
    for code in configs.split(','):
        shape=list(map(int,code))
        assert len(shape)==5
        sys0=System(degree,shape)
        print(code,sys0.n+sys0.k,sys0.size,sys0.m)
        best=None;count=0
        for i in range(rounds):
            start=sys0.initial(rng)
            r=sys0.solve(start,mode=mode)
            error=max(r['residual'],-r['margin'])
            if best is None or error<best[0]:best=(error,r)
            if r['residual']<1.e-10 and r['margin']>1.e-8:
                win.append(r);count+=1
                print('solution',code,i,r['margin'],r['residual'],round(monotonic()-t,2))
                if count>=3:break
        print('fit',code,best[0],best[1]['margin'],round(monotonic()-t,2))
        summary.append(best[1])
    info=dict(winners=win,best=summary,seed=seed,steps=rounds,mode=mode)
    Path('runs/'+label+'.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


def run():
    proof=test3()
    out=dict(rows=[[str(x)for x in row]for row in seven()],moments=proof)
    assert sum(map(len,get(3)))==7
    Path('runs/r3field3.json').write_text(json.dumps(out,indent=2)+'\n')
    print('seven',len(proof),'even moments and reflection')


if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:seek(*sys.argv[1:2],*map(int,sys.argv[2:4]),*sys.argv[4:])

