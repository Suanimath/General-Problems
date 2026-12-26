"""Exact symbol identities, rank checks and numerical trajectory comparisons."""
from fractions import Fraction as Fr
from math import comb
import os
import pytest
import numpy as np
from spin import check,Grid,Harmonic
from solver import ft


def mul(p,q):
    u,v=p
    x,y=q
    return u*x-v*y,u*y+v*x


def pow_pair(p,h):
    z=(1,0)
    for _ in range(h):
        z=mul(z,p)
    return z


def wedge(p,q):
    return p[0]*q[1]-p[1]*q[0]


def dot(x,y):
    return x[0]*y[0]+x[1]*y[1]


@pytest.mark.parametrize("s",range(1,8))
def test_exact_harmonic_identity(s):
    # Enough distinct directions and norms to test the elementary identity.
    vec=[(p,q) for p in range(-3,4) for q in range(-2,3)]
    for p in vec:
        for q in vec:
            rhs=0
            for h in range(s,0,-2):
                r=(s-h)//2
                d=Fr(h*comb(s,r),s*2**(s-1))
                rhs+=d*(dot(p,p)*dot(q,q))**r*wedge(pow_pair(p,h),pow_pair(q,h))
            assert rhs==wedge(p,q)*dot(p,q)**(s-1)


def features(k,odd,ngm6):
    q=dot(k,k)
    # After multiplying by q, set filter parameter Delta_F^2/12 = 1.
    if odd:
        keep=[(1,1),(1,q),(1,q*q),(3,1),(3,q)]
    else:
        keep=[(2,Fr(1,2)-Fr(q*q,24) if ngm6 else Fr(1,2)),(2,q)]
        if ngm6:
            keep.extend([(4,1),(4,q)])
    return [a*u for h,a in keep for u in pow_pair(k,h)]


def rank(rows):
    # Rational elimination on the small feature matrix.
    basis={}
    for row in rows:
        row=list(map(Fr,row))
        for j in range(len(row)):
            if row[j]==0:
                continue
            if j not in basis:
                basis[j]=[a/row[j] for a in row]
                break
            row=[a-row[j]*b for a,b in zip(row,basis[j],strict=True)]
    return len(basis)


@pytest.mark.parametrize("fourth",[True,False])
def test_rank_at_point(fourth):
    def r(odd):
        return rank(features((x,y),odd,fourth)
                    for x in range(-3,4) for y in range(-3,4))
    assert r(True)==10
    assert r(False)==(8 if fourth else 4)


@pytest.mark.parametrize("method",["ngm4","ngm6"])
@pytest.mark.parametrize("n",[32,64,128])
def test_execution(method,n):
    lib=os.environ.get("HARMONIC_LIB")
    if not lib:
        pytest.skip("set HARMONIC_LIB to the compiled library")
    x=np.random.default_rng(2304).normal(size=(n,n))
    w=Grid(n).project(ft(x))
    w[0,0]=0
    check(lib,w,method,10,.0005)
    p=Harmonic(lib,method,n)
    assert p.call(w,15,.0005)==0
    y=p.fields.copy()
    assert p.call(-w,5,.0008)==0
    assert p.call(w,15,.0005)==0
    assert np.array_equal(p.fields,y)
    with pytest.raises(ValueError):
        p.call(p.fields[0],5,.001)
    p.close()
