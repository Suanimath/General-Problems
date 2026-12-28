"""Twelve positive representatives on three colours and three fields.

Exact algebra requires only one polynomial root in (0.298,0.299).
A scalar rational enclosure certifies the branch and disc constraints.
The sign argument for minimality is in SPECTRAL_RULE.md.
"""
from fractions import Fraction as F
from math import isqrt,comb
from pathlib import Path
import json,sys,itertools


class Interval:
    def __init__(self,l,h=None):
        self.l=F(l);self.h=self.l if h is None else F(h)
        assert self.l<=self.h
    def __neg__(self):return Interval(-self.h,-self.l)
    def __add__(self,v):
        v=box(v);return Interval(self.l+v.l,self.h+v.h)
    __radd__=__add__
    def __sub__(self,v):return self+-box(v)
    def __rsub__(self,v):return box(v)+-self
    def __mul__(self,v):
        v=box(v);p=[t*u for t in (self.l,self.h)for u in (v.l,v.h)]
        return Interval(min(p),max(p))
    __rmul__=__mul__
    def __truediv__(self,v):
        v=box(v);assert v.l*v.h>0
        return self*Interval(1/v.h,1/v.l)
    def sqrt(self):
        assert self.l>=0
        D=10**32
        def num(x):return isqrt(int(x*D**2))
        r=Interval(F(num(self.l),D),F(num(self.h)+1,D))
        assert r.l**2<=self.l and r.h**2>=self.h
        return r
    def __pow__(self,n):
        return self*self**(n-1) if n else Interval(1)
    def payload(self):return [str(self.l),str(self.h)]
    def __float__(self):return float((self.l+self.h)/2)


def box(v):return v if isinstance(v,Interval)else Interval(v)


def solve():
    low,high=F(298,1000),F(299,1000)
    def det(u):return 93024*(32*u**3-3*u)**2-179
    assert det(low)>0>det(high)and 32*high*high<3 and 96*low*low>3
    for _ in range(104):
        m=(low+high)/2
        if det(m)>=0:low=m
        else:high=m
    assert det(low)>=0>=det(high)
    a=Interval(low,high);s=(F(1,8)-a*a).sqrt()
    # cos(3 theta) < 0, sin(3 theta) > 0 selects the relevant branch.
    assert (32*a**3-3*a).h<0 and (3*s-32*s**3).l>0
    root=Interval(3).sqrt()
    m=[a,(-a-root*s)/2,(-a+root*s)/2]
    n=[s,(-s+root*a)/2,(-s-root*a)/2]
    e=[(-5*x-Interval(179).sqrt()*y)/12 for x,y in zip(m,n)]
    t=[[F(1,2)+z for z in arr]for arr in ([-x-y for x,y in zip(m,e)],m,e)]
    c=F(5,6)-t[1][0]/4
    u=F(3,4)*(t[2][2]-c)/(t[2][2]-t[2][1])
    y=[[Interval(0)for _ in range(3)]for _ in range(3)]
    y[1][0]=Interval(F(3,4));y[2][1]=u;y[2][2]=F(3,4)-u
    for i,j in itertools.product(range(3),repeat=2):
        assert (t[i][j]-y[i][j]).l>F(14,1000) and t[i][j].h<1 and y[i][j].l>=0
    assert (u-F(3,4)).h<0 and u.l>0
    # A strengthening of the degree-three condition: any three-channel
    # factor can multiply a polynomial of degree at most one.
    tests=[];fields=(F(0),F(1,2),F(1))
    for degree,colors in [(3,range(3))]+[(1,[j])for j in range(3)]:
        for i,j,h in itertools.product(range(degree+1),repeat=3):
            if i+j+h>degree:continue
            target=F(0) if j%2 else F(comb(j,j//2),2**j*(1+i+j//2))
            z=Interval(0)
            if j%2==0:
                for k,sf in enumerate(fields):
                    for p in colors:
                        z+=sf**(j+2*h)*(t[k][p]**i*y[k][p]**(j//2)-target)
            assert z.l<=0<=z.h and z.h-z.l<F(1,10**25)
            tests.append([degree,list(colors),i,j,h,*z.payload()])
    # The 11-node obstruction is Jensen's inequality in the only
    # nontrivial cell in each off-axis field.
    lower=(1+F(1,4))*F(3,4)**2
    want=3*(1+F(1,4))*F(1,6)
    assert lower>want
    layout='110011011010110'
    # Coalesced pairs, axial nodes and midpoint nodes, as in sp.layout.
    seq=[(1,0),(2,1),(2,2),(0,0),(2,0),(0,1),(1,1),(0,2),(1,2)]
    x=[float(t[i][p])for i,p in seq]+[1.]*9+[float(y[i][p]/t[i][p])for i,p in seq[:3]]
    row=dict(code=layout,x=x,points=12,degree=3)
    return dict(root=a.payload(),t=[[p.payload()for p in z]for z in t],height2=[[p.payload()for p in z]for z in y],
        moments=tests,need=str(want),lower_if_11=str(lower),tests=[row])


def run(tag='r3twelve'):
    out=solve()
    print(out['need'],out['lower_if_11'],len(out['moments']),out['tests'][0])
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

