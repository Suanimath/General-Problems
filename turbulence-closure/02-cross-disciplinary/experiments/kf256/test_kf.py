"""Independent checks of KF256 score, dealiased force and solver."""
import os
from pathlib import Path
import numpy as np
import pytest
from single import low_cost,rows,OFFLINE
from run_kf import (Forecast,lowpass,grid,tasks,H,GRIDS,MODELS,STEPS,cost)
from fields import ft,inv,velocity_vorticity,product,ngm,resolved,resize
from model import compact,patch
from phase_grid import predict
from metrics import dot,window,compare,diagnostic,shells

LIB=Path(os.environ.get("KF_LIB","/nonexistent"))
native=pytest.mark.skipif(not LIB.is_file(),reason="set KF_LIB for native checks")


def sample(n,seed=12):
    w=np.random.default_rng(seed).normal(size=(256,256)).astype(np.float32)
    return lowpass(w,n)


def tendency(w,m):
    n=len(w)
    x,y=grid(n)[:2]
    if m in ("band","aligned"):
        return predict(w,m)[2]
    out=product(velocity_vorticity(w),n,n*3//2)
    if m!="bare":
        t=resolved(w,project=True) if m=="visible" else ngm(w,int(m[-1])//2,project=True)
        out+=resize(ft(t),n)
    return -1j*(x*out[3]+y*out[4])


def step(w,m,dt):
    n=len(w)
    x,y,q,_,_,g=grid(n)
    a=np.array([0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.])
    b=[0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257]
    c=[.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681]
    f=-4*np.cos(4*2*np.pi*np.arange(n)[:,None]/n)*np.ones((1,n))
    drive=resize(ft(f),n)*g
    drive[0,0]=0
    z=0.
    for ds,B,C in zip(np.diff(a),b,c,strict=True):
        z=B*z+tendency(w,m)+drive
        factor=(.001*q+.1)*dt*ds/2
        w=((1.-factor)*w+dt*C*z)/(1.+factor)
    return w


def test_cost_schedule():
    for n in GRIDS:
        for i in range(30):
            for j in range(2):
                listed=tasks(i,j,n)
                assert sorted(m for m,k,t in listed if k==STEPS and t==5)==sorted(MODELS)
                assert len(listed)==len(MODELS)*(1+(n==64 and i in (0,14,29)))
        assert cost("band",n)<cost("ngm4",n)<cost("ngm6",n)


@pytest.mark.parametrize("n",GRIDS)
def test_parseval_and_axis(n):
    y=2*np.pi*np.arange(256)/256
    w=lowpass(2+np.sin(4*y[None,:])+np.cos(2*y[:,None]),n)
    assert np.isclose(w[4,0],-.5j*grid(n)[-1][4,0])
    assert np.isclose(w[0,2],.5*grid(n)[-1][0,2])
    v=inv(w)
    assert np.isclose((v*v).mean(),dot(w,w))
    e,z=shells(w).sum(axis=1)
    assert np.isclose(z,dot(w,w)/2)
    assert np.isclose(e,dot(w,w*grid(n)[3])/2)
    assert np.isclose(diagnostic(w)["enstrophy"],z)
    assert np.isclose(compare(w*1.5,w)["vorticity"],.5)
    assert window([w,w],[w,w])==dict(mean_E=0.,mean_Z=0.)


@pytest.mark.parametrize("n",GRIDS)
def test_low_cost_variants(n):
    w=sample(n)
    np.testing.assert_allclose(low_cost(w,"patch9"),patch(w),atol=2.e-13)
    if n==64:
        np.testing.assert_allclose(low_cost(w,"tight"),compact(w,pad=35/32),atol=2.e-13)
        np.testing.assert_allclose(low_cost(w,"patch"),patch(w,pad=35/32),atol=2.e-13)
    frame=np.random.default_rng(418).normal(size=(256,256)).astype("<f4")
    r=list(rows(frame,n))
    assert [a["model"] for a in r]==list(OFFLINE) and all(np.isfinite(a["pt_cc"]) for a in r)


@native
@pytest.mark.parametrize("n",GRIDS)
@pytest.mark.parametrize("m",MODELS)
def test_equations(n,m):
    w=sample(n)
    p=Forecast(LIB,n,m)
    a=p.rhs(w)
    z=tendency(w,m)
    assert np.linalg.norm(a-z)/np.linalg.norm(z)<1.e-10
    dt=H/STEPS
    assert p.call(w,1,2,dt)==0
    v=step(step(w,m,dt),m,dt)
    assert np.linalg.norm(v-p.data[2])/np.linalg.norm(v)<1.e-10
    first=p.data[:3].copy()
    assert p.call(sample(n,49),1,3,dt)==0
    assert p.call(w,1,2,dt)==0
    np.testing.assert_array_equal(first,p.data[:3])
    p.close()


@native
def test_shear():
    p=Forecast(LIB,32,"band")
    w=sample(32)*0
    w[4,0]=w[-4,0]=-grid(32)[-1][4,0]
    assert p.call(w,STEPS,1,H/STEPS)==0
    v=w[4,0]*np.exp(-.116*H)-2*grid(32)[-1][4,0]*(1.-np.exp(-.116*H))/.116
    assert abs(p.data[1,4,0]-v)<1.e-7
    np.testing.assert_allclose(p.data[1,-4,0],v,rtol=1.e-7)
    p.close()
