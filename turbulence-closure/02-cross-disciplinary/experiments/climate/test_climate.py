"""Analytic and protocol tests; no simulation or external files needed."""
import numpy as np
import pytest
from protocol import case,KEYS,order,schedule,units,primary
from metrics_long import describe,errors,reduce_window,distance,signed_rates
from metrics import diagnostic,shells
from fields import ft,resize
from paired import paired,weights


@pytest.mark.parametrize("n",(32,64,128))
def test_single_mode(n):
    w=np.zeros((3,n,n//2+1),complex)
    w[0,0,3]=.5
    w[1,2,0]=w[1,-2,0]=.5
    w[2,2,3]=.5
    a,d=describe(w)
    for i,k in enumerate((9,4,13)):
        np.testing.assert_allclose(d[i],[.25/k,.25,.25*k,0.,1.5,1.],atol=1.e-13)
        np.testing.assert_allclose(a[i],shells(w[i]))
    h=w[:,n//2,:]
    h[:]=1
    with pytest.raises(ValueError):
        describe(w)


@pytest.mark.parametrize("n",(32,64))
def test_slice(n):
    w=resize(ft(np.random.default_rng(17).normal(size=(9,3,n,n))),n)
    w[:, :,0,0]=0.
    keep=np.array([True,False,True])
    w[4:,1]=0.
    s,d,t=reduce_window(w,2,keep)
    assert np.isnan(s[1]).all() and np.isnan(d[1]).all()
    for i in (0,2):
        a=np.array([shells(q) for q in w[:,i]])
        np.testing.assert_allclose(s[i],np.trapezoid(a[2:],axis=0)/6)
        np.testing.assert_allclose(d[i,0,:2],s[i].sum(axis=-1))
        np.testing.assert_allclose((d[i,1]+d[i,2])*.5,d[i,0])
    assert np.allclose(t[0,:2],np.mean([list(diagnostic(u).values())[:2] for u in w[0,keep]],axis=0))


def test_losses():
    b=np.ones((5,2,24))
    a=b*2
    a[:,:,0]=a[:,:,17:18]=10.
    v=distance(a,b,32)
    np.testing.assert_allclose(v[:,0],np.log(2.))
    np.testing.assert_allclose(v[:,1:],1.)
    s=np.ones((5,3,6))
    p=s.copy()
    p[:,1,:]*=.9
    p[:,2,:]*=1.1
    r=errors(a,b,p,s,32)
    np.testing.assert_allclose(r["energy_bias"],0.)
    np.testing.assert_allclose(r["energy_drift"],.2)


def test_rates_and_intervals():
    f=np.zeros(30,bool)
    g=np.arange(30)<6
    z=signed_rates(f,g)
    assert z["rescued"]==6 and z["new_failures"]==0 and z["exact_two_sided"]==.03125
    assert z["failure_gain"]==pytest.approx(.2)
    np.testing.assert_allclose(weights(30).sum(axis=1),1.)
    a=paired(np.ones(30),np.ones(30)*3)
    assert abs(a["low"]-2.)<1.e-12 and abs(a["high"]-2.)<1.e-12
    assert a["wins"]==30 and a["gain"]==2.


@pytest.mark.parametrize("key",KEYS)
def test_schedule(key):
    c=case(key)
    jobs=schedule(c)
    assert c.origin+c.horizon<500 and c.horizon==c.blocks*c.block
    assert c.horizon>c.burn and (c.horizon-c.burn)%2==0
    assert "ngm6" in jobs and "ngmr" in jobs and "sdmm2" in jobs
    assert all(set(order(c,b))==set(jobs) for b in range(c.blocks))
    assert units(c,jobs[primary(c)])<units(c,jobs["ngm6"])
    if c.origin:
        assert units(c,jobs["quick"])<units(c,jobs["jh"])
    else:
        assert jobs["wave"].k==5*c.steps and jobs["wave"].k%4==0
        assert units(c,jobs["wave_ngm6"])==pytest.approx(units(c,jobs["ngm6"]))
