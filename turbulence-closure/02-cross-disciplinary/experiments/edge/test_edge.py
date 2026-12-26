"""Offline, no public archives required."""
import numpy as np
import pytest
from transfer import rates,jacobian,ft,resize,square
from host import cn,Grid,quadratic,multiplier,predict
from contour import weights,contour,gain


def field(n):
    x=ft(np.random.default_rng(n).normal(size=(n,n)))
    x[0,0]=0
    return resize(x,n)


def test_conservation():
    w=field(64)
    J=jacobian(w,64)
    base=resize(w,32)
    t=rates(base,resize(J,32))
    k,_,_,u,iq=square(64)
    p=(J*w.conj()).real*u
    np.testing.assert_allclose(t[2:4].sum(axis=(1,2)),
               [p[k>=16].sum(),(iq*p)[k>=16].sum()],atol=1.e-14)
    assert abs(t[7].sum())<1.e-13


@pytest.mark.parametrize("n",[32,64,128])
def test_boundary_shapes(n):
    p,t=contour(n,n,.4)
    normal=np.maximum(*np.broadcast_arrays(np.arange(n//2+1),
                          abs(np.fft.fftfreq(n,1/n))[:,None]))
    phi,b=weights(normal,n//2)
    assert np.all(phi==p)
    np.testing.assert_allclose(1-t*t,.4*b,atol=5.e-16)
    assert p.max()==pytest.approx((n//2)**1.5/80)
    np.testing.assert_allclose(resize(p,2*n)[0,:n//2],contour(n,2*n)[0][0,:n//2])
    assert np.allclose(t.min(),np.sqrt(.6))


def test_power():
    g=Grid(64,nu=.001,filtered=False)
    w=field(64)
    d,T=contour(64,64,.4)
    p=T*quadratic(w*T,np.zeros_like(w),128)
    assert abs(g.dot(w,p))<1.e-13 and abs(g.dot(g.iq*w,p))<1.e-13
    rate=multiplier(g,"balance",w,p,.75,True)
    S=np.sqrt(g.dot(w,w))
    z=.75*S*g.dot(d*w,w)
    e=z/(32*(32+np.sqrt(S/(np.pi*.001))))
    assert g.dot(w,p+rate*w)==pytest.approx(-z,abs=1.e-11)
    assert g.dot(g.iq*w,p+rate*w)==pytest.approx(-e,abs=1.e-11)


@pytest.mark.parametrize("m",["fast","line","balance","jh"])
def test_rhs(m):
    x=field(64)
    args=dict(tail=.4,atten=.25 if m=="balance" else 0.,
              edge=m!="jh",jh_gain=gain(1.63) if m=="jh" else 1.)
    a,w,_=cn(x,2,.001,m,**args,protect=True)
    b,h,_=predict(x,4,.0005,m,**args,law="none")
    assert np.isfinite(w).all() and np.isfinite(h).all()
    np.testing.assert_allclose(a,b,atol=1.e-12)
    assert np.linalg.norm(w[-1]-h[-1])<1.e-3
