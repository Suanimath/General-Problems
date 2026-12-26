import numpy as np
import pytest
from factor import variable,planes,weights,features,quadratics,calculate,exhaustive


def state(n,outer,seed=23):
    w=np.fft.fft2(np.random.default_rng(seed).normal(size=(n+1,n+1)),norm="forward")
    w[0,0]=0
    k=n//2
    if not outer:
        w[k:k+2,:]=w[:,k:k+2]=0.
    return w


@pytest.mark.parametrize("d",range(4))
@pytest.mark.parametrize("n,cells,outer",[(6,.5,False),(10,2.,True),(12,3.,False),(16,4.,True)])
def test_triad(n,d,cells,outer):
    w=state(n,outer)
    a=calculate(w,d,cells,outer)
    b=exhaustive(w,d,cells)
    assert np.linalg.norm(a-b)<2.e-13*np.linalg.norm(b)
    assert not a[0,0]
    assert len(weights(n,d))+len(features(n,n*3//2,d))==4+3*d


@pytest.mark.parametrize("n",[32,64,128])
@pytest.mark.parametrize("d",[0,2,3])
def test_harmonics(n,d):
    # Independently form the physical Jacobians using Cartesian derivative tensors.
    from math import comb,factorial
    w=state(n,True)
    x,y=planes(n+1,False)
    m=2*n+2
    u,v=planes(m,False)
    r=u*u+v*v
    z=np.zeros_like(r,complex)
    z[y%m,x%m]=w
    inv=np.divide(1.,r,out=np.zeros_like(r,float),where=r!=0)
    c=2*variable(n,d)
    total=0.
    for l in range(d+1):
        for j in range(l+1):
            q=z*(1j*u)**(l-j)*(1j*v)**j
            a,b,dx,dy=np.fft.ifft2(1j*q*np.stack([u*inv,v*inv,u,v]),norm="forward").real
            total+=comb(l,j)*c**l/factorial(l)*(a*dy-b*dx)
    exact=np.fft.fft2(total,norm="forward")[y%m,x%m]
    exact[np.maximum(abs(x),abs(y))>=n//2]=0.
    value=calculate(w,d,outer=True)
    assert np.linalg.norm(exact-value)<3.e-14*np.linalg.norm(exact)


def test_power_and_symmetry():
    n=32
    w=state(n,False)
    x,y=planes(n+1,False)
    q=x*x+y*y
    bracket=calculate(w,0)
    for a in (np.ones_like(q),np.divide(1.,q,out=np.zeros_like(q,float),where=q>0)):
        assert abs(np.vdot(a*w,bracket))<1.e-15
    for d in range(4):
        r=calculate(w,d)
        assert np.allclose(-r.T,calculate(w.T,d),rtol=1.e-13,atol=2.e-15)
        e=np.exp(1j*(.72*x-.13*y))
        assert np.allclose(r*e,calculate(w*e,d),rtol=1.e-13,atol=2.e-15)


def test_bad():
    with pytest.raises(ValueError):
        calculate(state(12,True),3)
    with pytest.raises(ValueError):
        calculate(state(8,False),4)
    with pytest.raises(ValueError):
        quadratics([0])
    w=state(6,False)
    w[1,1]+=1
    with pytest.raises(ValueError):
        calculate(w,1)
