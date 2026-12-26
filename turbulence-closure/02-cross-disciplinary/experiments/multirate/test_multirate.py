import os
from pathlib import Path
import numpy as np
import pytest
from sampler import Sampler,Grid,TASKS,schedule,updates,cost,DT,STEPS,discrepancy
from check_rate import direct,protect
from phase_grid import phase,predict

LIB=os.environ.get("MULTIRATE_LIB")
native=pytest.mark.skipif(not LIB,reason="set MULTIRATE_LIB for native tests")


def sample(n=32,seed=15):
    x=np.random.default_rng(seed).normal(size=(n,n))
    w=Grid(n).project(np.fft.rfft2(x,norm="forward"))
    w[0,0]=0
    return np.ascontiguousarray(w)


def test_protocol():
    for j in range(20):
        assert sorted(schedule(j))==sorted(TASKS)
    assert updates("linear",STEPS)==updates("hold",STEPS)==127
    assert cost("aligned","linear")<cost("ngm6","every")==9500
    assert cost("ngm6","linear")==4278


def test_minimax_discrete_remainder():
    rng=np.random.default_rng(122)
    for x in (np.arange(STEPS,dtype=float)[:,None]**2/2,
              np.cumsum(np.cumsum(rng.normal(size=(STEPS,3)),axis=0),axis=0)):
        limit=np.max(np.linalg.norm(np.diff(x,n=2,axis=0),axis=1))
        a=b=0
        for j in range(STEPS):
            if j in (1,2) or not j%4:
                b,a=a,j
                continue
            pred=x[a]+(j-a)/(a-b)*(x[a]-x[b])
            d=np.linalg.norm(x[j]-pred)
            assert d<=limit*(j-a)*(j-b)*.5+1.e-10
            assert (j-a)*(j-b)<=21
            if x.shape[1]==1:
                assert d==(j-a)*(j-b)*.5


def test_projection():
    w=sample()
    g=Grid(len(w))
    for proposed in (w,-w,sample(seed=1)):
        v,gamma=protect(g,w,proposed)
        assert gamma>=0.
        assert np.max(abs(protect(g,w,v)[0]-v))<1.e-12
        z=g.dot(w/g.g,v/g.g)
        e=g.dot(w/g.g*g.iq,v/g.g)
        assert max(z,4*g.h**2*e-z)<1.e-12


@native
@pytest.mark.parametrize("method,rule",TASKS)
def test_stepper(method,rule):
    w=sample(64)
    g=Grid(len(w))
    engine=Sampler(LIB,method,rule,len(w))
    assert engine.call(w,25,DT)==0
    assert engine.counters[0]==updates(rule,25)
    ref,v=direct(w,method,rule,25)
    assert v<1.e-9
    assert max(discrepancy(g,a,b) for a,b in zip(engine.fields,ref,strict=True))<1.e-9
    first=engine.fields.copy()
    assert engine.call(sample(64,seed=8),5,DT)==0
    assert engine.call(w,25,DT)==0
    np.testing.assert_array_equal(first,engine.fields)
    engine.close()


@native
@pytest.mark.parametrize("rule",["every","linear","hold"])
def test_symmetry(rule):
    w=sample(64)
    engine=Sampler(LIB,"aligned",rule,len(w))
    g=Grid(len(w))
    for v in (w,w*0):
        a,s,u=engine.aligned(v)
        _,_,t,stats=predict(v,"aligned")
        assert abs(u-stats["taper"])<1.e-12
        assert discrepancy(g,a+s,t)<1.e-10
    assert engine.call(w,100,DT)==0
    first=engine.fields.copy()
    for shift in ((0,8),(0,.375)):
        p=phase(len(w),shift)
        assert engine.call(w*p,100,DT)==0
        assert max(discrepancy(g,a*p,b) for a,b in zip(first,engine.fields,strict=True))<1.e-10
    engine.close()
