"""Deterministic CPU checks. No benchmark field is needed."""
import numpy as np
import pytest
from method import (A,B,C,DT,DRAG,GRIDS,VISC,Method,reference,geometry,
                    synthetic,step_size)


@pytest.mark.parametrize("n",GRIDS)
@pytest.mark.parametrize("factor",[4,5,6])
def test_geometry(n,factor):
    scheme=Method("test",factor=factor)
    m,k=scheme.layout(n)
    h=step_size(n)
    x,y,q,inv,keep,idx,t,d,f=geometry(n,scheme,h)
    assert 3*k<m and k<n//2
    assert np.sum(keep)==(2*k+1)*(k+1)-1
    assert np.unique(idx[keep]).size==keep.sum()
    assert np.min(idx[keep])>0 and np.max(idx[keep])<m*(m//2+1)
    assert np.max(np.sqrt(q)*h*t*t)<=scheme.cap+1.e-13
    assert (d>=DRAG+VISC*q).all()
    assert np.count_nonzero(f)==1 and f[0,4]==pytest.approx(-2.*np.exp(4j*np.pi/n))


def test_fourth_order_and_imaginary_axis():
    j=-np.arange(4)
    assert A.sum()==1. and C.tolist()==[.125,.125,-21/32]
    for m in range(1,5):
        assert A@(j**m)+m*(B@j**(m-1))==1.
    def worst(t):
        return np.max(abs(np.roots(np.r_[1.,-A-1j*t*B])))
    assert max(worst(t) for t in np.linspace(0,.6738,301))<1.+1.e-12
    assert worst(.674)>1.


def test_transposed_increment_form():
    rng=np.random.default_rng(11)
    h=.003
    D=np.geomspace(.01,300.,40)
    F=rng.normal(size=40)+1j*rng.normal(size=40)
    e=np.exp(-D*h)
    source=-np.expm1(-D*h)*F/D
    V=np.zeros((3,40),complex)
    w=rng.normal(size=40)+1j*rng.normal(size=40)
    history=[]
    for t in range(50):
        a=rng.normal(size=40)+1j*rng.normal(size=40)
        d=e*(B[0]*h*a+V[0]) if t>=3 else h*rng.normal(size=40)
        y=e*w+source+d
        history.insert(0,(w,a))
        V=C[:,None]*d+e*(B[1:,None]*h*a+np.vstack((V[1:],np.zeros(40))))
        if t>=3:
            predicted=sum(A[j]*(np.exp(-h*(j+1)*D)*u-np.expm1(-h*(j+1)*D)*F/D)
                          +h*B[j]*np.exp(-h*(j+1)*D)*p
                          for j,(u,p) in enumerate(history[:4]))
            np.testing.assert_allclose(y,predicted,rtol=2e-13,atol=3e-15)
        w=y


@pytest.mark.parametrize("stepper",["if4","rk4","etd2"])
def test_forced_shear(stepper):
    n=32
    method=Method("test",stepper=stepper,loss=0.)
    h=step_size(n)
    field=reference(np.zeros((n,n,1,2)),method,20,5)
    rate=16*VISC+DRAG
    time=np.arange(5,21,5)*h
    amplitude=-np.expm1(-rate*time)/rate
    target=amplitude[:,None,None]*np.sin(8.*np.pi*(np.arange(n)+.5)/n)[None,None,:]
    assert abs(field[:,:,:,0,0]-target).max()<1.e-13
    assert abs(field[:,:,:,0,1]).max()<1.e-13


def test_short_window_convergence():
    n=32
    x=synthetic(n,17)
    def solve(num,stepper):
        # No temporal screen so that the semi-discrete problem is fixed.
        return reference(x,Method("test",stepper=stepper,cap=0.),num,num,.3/num)[0]
    fine=solve(128,"rk4")
    err=np.array([np.linalg.norm(solve(num,"if4")-fine) for num in (12,24,48)])
    assert min(err[:-1]/err[1:])>11.
    assert max(err[:-1]/err[1:])<20.
