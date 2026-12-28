"""Audit the fast material construction against direct rational determinants.
Compare exact numbers to GPU intervals.  Neither the spectral change of basis
nor its finite-difference implementation is reused by the reference path.
"""
from pathlib import Path
import numpy as np,json,sys
from fractions import Fraction as Q


def gpu():
    from r3_family import Chart,cp
    for key in ('actual','projected'):
        tab=Chart(key,stride=0);n=len(tab.tab['table'])
        # Include every glass in each position, plus the most ambiguous pairs.
        a=np.arange(n,dtype=np.int32)
        p=np.column_stack((a,(a+637)%n))
        fields=np.load('runs/r3'+key+'_field.npz')
        p=np.unique(np.vstack((p,fields['pairs'],tab.tab['ref'])),axis=0)
        tab.setup(cp.asarray(p))
        tab.check(key)
        assert int(cp.max(tab.status))==0
        assert np.array_equal(tab.pairs.get(),p)
        np.savez_compressed('runs/r3'+key+'_sample.npz',pairs=p,intervals=tab.coef.get())
        print('saved',key,len(p))


def det(a,b,c):
    return sum(a[j]*(b[(j+1)%3]*c[(j+2)%3]-b[(j+2)%3]*c[(j+1)%3]) for j in range(3))


def direct(n,m,A,F):
    one=[Q(1)]*3
    N=[x-1 for x in n];D=[(x-1)/x for x in n]
    L=[a*(x-1)/x for x,a in zip(m,A)]
    O=det(N,D,one);P=det(N,D,L)
    assert P and O
    a=[1-r*t for r,t in zip(m,A)]
    def at(x):
        rhs=[(1-x)*(1-u)-x*v/t for u,v,t in zip(A,F,m)]
        g=det(rhs,D,L)/P;h=det(N,rhs,L)/P;j=det(N,D,rhs)/P
        v=[x*f+j*(t-1)*r for t,r,f in zip(m,A,F)]
        w=[(t-1)*((1-x)*r+y/t) for t,r,y in zip(m,A,v)]
        z=det(N,D,v)/O;e=det(N,D,w)/O
        neg=[-u for u in w]
        y=det(a,v,neg)/O
        t=det(D,v,neg)/O
        b=det(N,v,neg)/O
        assert h*t+g*b==(1-x)*y
        return g,h,j,e,z,t,b,y
    l,middle,r=[at(x) for x in (Q(0),Q(1,2),Q(1))]
    out=[]
    for i,(a,b,c) in enumerate(zip(l,middle,r)):
        if i<5:
            assert 2*b==a+c
            out.extend((a,c))
        else:out.extend((a,2*b-(a+c)/2,c))
    return out


def cpu(key):
    from r3_response import target
    _,_,A,F,f=target(Q(int(key=='projected')))
    tbl=np.load('runs/r3_'+key+'_inputs.npz')
    n=[list(map(Q,v))for v in tbl['table']]
    src=np.load('runs/r3'+key+'_sample.npz')
    p=src['pairs'];w=src['intervals']
    assert w.shape==(len(p),19,2)
    assert np.array_equal(np.unique(p[:,0]),np.arange(len(n))) and np.array_equal(np.unique(p[:,1]),np.arange(len(n)))
    assert np.all(p[:,0]!=p[:,1])
    for jj,(i,j)in enumerate(p):
        y=direct(n[i],n[j],A,F)
        for k,(v,(l,h))in enumerate(zip(y,w[jj])):
            assert Q(l)<=v<=Q(h),(jj,i,j,k,float(v),l,h)
        if jj%512==0:print(key,jj,len(p))
    return dict(samples=len(p),exact_coefficients=int(len(p)*19),all_enclosed=True,all_glasses_both_slots=True)


if __name__=='__main__':
    if sys.argv[1]=='gpu':gpu()
    else:
        q={k:cpu(k)for k in ('actual','projected')}
        print(q)
        Path('runs/r3samples.json').write_text(json.dumps(q,indent=2)+'\n')
