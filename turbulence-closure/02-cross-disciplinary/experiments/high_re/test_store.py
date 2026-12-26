"""Sidecar measurements must agree with original three-trajectory reduction."""
import numpy as np
import pytest
from plan import SIZES,settings,jobs,PAIR,project
from extended_store import trace_values
from metrics_long import SCALARS,reduce_window
from paired import trap


@pytest.mark.parametrize("n",SIZES)
def test_aggregate(n):
    c=settings(n)
    j=jobs(c)["ngm6"]
    raw=np.fft.rfft2(np.random.default_rng(7).normal(size=(9,20,n,n)),norm="forward")
    raw[:,:,0,0]=0.
    w=project(raw,n)
    a=np.zeros((len(raw),20,len(SCALARS)))
    s=np.zeros((len(raw),20,2,round(n/np.sqrt(2))+1))
    v=np.zeros((20,24))
    trace_values(a,w[:5],v,j,0,s)
    v[4,5]=4*j.k+2
    bad=w[4:].copy()
    with pytest.raises(ArithmeticError):
        trace_values(a,bad,v,j,4,s)
    bad[1:,4]=0.
    stats=trace_values(a,bad,v,j,4,s)
    assert stats["check_spectrum"]<1.e-12
    assert np.isfinite(s[:5]).all() and np.isnan(s[5:,4]).all()
    assert np.isnan(a[5:,4]).all()
    u,d,h=reduce_window(w[:,PAIR],2,np.ones(len(PAIR),bool))
    np.testing.assert_allclose(trap(s[2:,PAIR]),u,rtol=1.e-13)
    np.testing.assert_allclose(trap(a[2:,PAIR]),d[:,0],rtol=1.e-13)
    np.testing.assert_allclose(a[:,PAIR].mean(axis=1),h,rtol=1.e-13)
