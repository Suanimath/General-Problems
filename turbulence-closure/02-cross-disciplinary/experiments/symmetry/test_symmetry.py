import numpy as np
import pytest
from phase_grid import (predict,ft,inv,resize,grid,mass_center,align,phase,unit)
from single_frame import compare_shifts
from diagnostics import right_sides
from fields import product,velocity_vorticity
from online import NAMES,Grid,stepper


def example(n):
    x=np.random.default_rng(55011).normal(size=(n,n))
    raw=resize(ft(x),n)
    raw[0,0]=0
    return raw


def test_neighbors_are_enstrophy_coefficients():
    v=example(64)
    q=ft(inv(resize(v,128))**2)
    np.testing.assert_allclose(mass_center(v),[q[0,1]/q[0,0],q[1,0]/q[0,0]],atol=1.e-14)
    a,b=align(v)
    assert b==1.
    after=mass_center(unit(64,a).conj()*v)
    np.testing.assert_allclose(np.imag(after),0,atol=1.e-15)
    assert min(np.real(after))>0


def test_integral_and_fractional_translations():
    n=64
    w=grid(n)[-1]*example(n)
    base=right_sides(product(velocity_vorticity(w),n,3*n//2))[0]
    for name in NAMES:
        tau,z,r,_=predict(w,name)
        rows=list(compare_shifts(w,name,base,z,r))
        assert len(rows)==4
        if name=="band":
            assert rows[0]["sgs"]>1.e-3
        else:
            v=predict(w*phase(n,(1,-3)),name)[0]
            np.testing.assert_allclose(v,np.roll(tau,(3,-1),axis=(1,2)),atol=2.e-13)


def test_degenerate():
    n=32
    w=np.zeros((n,n//2+1),complex)
    assert align(w)[1]==0
    assert not np.any(predict(w,"aligned")[1])
    w[4,5]=1+2j
    assert align(w)[1]==0
    assert not np.any(predict(w,"aligned")[1])
    w[4,6]=w[5,5]=1.e-8
    assert 0<align(w)[1]<1.e-5


@pytest.mark.parametrize("name",NAMES)
def test_derivative_agrees_with_rollout(name):
    n=128
    g=Grid(n,backend="fftw")
    w=g.g*example(n)
    op=stepper(g,name).op
    a,s=op(w)
    _,z,r,d=predict(w,name)
    np.testing.assert_allclose(r,a+s,rtol=1.e-9,atol=1.e-13)
    np.testing.assert_allclose(op.ring.last["nu"],d["nu"],atol=1.e-14)
