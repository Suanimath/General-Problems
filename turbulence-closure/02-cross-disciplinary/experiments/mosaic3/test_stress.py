"""No Mosaic files, no device and no timing measurements."""
from dataclasses import replace
import numpy as np
import pytest

from spec import config,names,order,transforms,methods
from stress import Shape,Pair,geometry,curl_div,cpu,synthetic
from pair import bracket,reference


@pytest.mark.parametrize("n",[32,64,128,256])
@pytest.mark.parametrize("side",[14,15,16])
def test_octagonal_mask(n,side):
    p=Shape("poly",side=side)
    m,a=p.layout(n)
    x,y,k,*_=geometry(n,p,.32/n)
    slots=((x%m)*m+y%m)[k]
    assert len(slots)==len(set(slots)) and max(abs(np.broadcast_to(x,k.shape)[k]))==a
    assert np.all(2*np.maximum(abs(x),abs(y))[k]<min(n,m))
    assert np.all(3*(abs(x)+abs(y))[k]<2*m)
    disk=geometry(n,replace(p,support="disk"),.32/n)[2]
    assert np.all(~disk|k) and k.sum()>disk.sum()
    assert np.array_equal(k[:,:n//2+1],geometry(n,p,.32/n,half=True)[2])


@pytest.mark.parametrize("side",[14,15,16])
@pytest.mark.parametrize("support",["disk","octagon"])
def test_unaliased(side,support):
    n=32
    p=Shape("mode",side=side,support=support)
    m,_=p.layout(n)
    tab=geometry(n,p,.32/n)
    x,y,k,iq,*_=tab
    rng=np.random.default_rng(1206)
    w=np.fft.fft2(rng.normal(size=(n,n)),norm="forward")*k
    w[0,0]=.31-.11j
    one,two=(curl_div(w,m,tab,s) for s in (-1,1))
    exact=bracket(w,2*n,tab,1)
    assert np.linalg.norm(one-exact)>1.e-6
    assert np.allclose(.5*(one+two),exact,rtol=1.e-12,atol=1.e-13)
    # Mean velocity is stored in w[0,0], where the nonlinear curl is zero.
    assert exact[0,0]==0. and one[0,0]==two[0,0]==0.
    assert abs(np.vdot(w,exact).real)<1.e-13
    assert abs(np.vdot(iq*w,exact).real)<1.e-13


def test_disk():
    v=synthetic(32)
    v[...,0]+=.31
    v[...,1]-=.5
    p=Shape("test",side=15,support="disk",rule="exact",cap=.14,mapping="symmetric")
    y=cpu(v,p,12,3)
    z=reference(v,Pair("previous",side=15,rule="exact",cap=.14,mapping="symmetric"),12,3)
    assert np.max(abs(y-z))<3.e-14


def test_bills():
    assert len(names())==21 and config()["primary"]=="octagon"
    assert sorted(names())==sorted(order(128,5,7))
    assert transforms(64,"fourier")== (800,64,4000,4035)
    assert transforms(64,"octagon")== (828,64,3312,3322)
    assert transforms(64,"oct_exact")== (1624,64,6496,6506)
    for n in config()["grids"]:
        assert transforms(n,"octagon")[3]<transforms(n,"fourier")[2]
    with pytest.raises(ValueError):
        Shape("bad",support="box")
    with pytest.raises(ValueError):
        Shape("bad",halves=1)
    assert methods()["spin"].support=="disk"
