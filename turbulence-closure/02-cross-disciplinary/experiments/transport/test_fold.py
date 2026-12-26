import numpy as np
import pytest
from fold import rings
from law import Model,SIZES


@pytest.mark.parametrize("n",SIZES)
def test_pruned(n):
    k=n//2
    m=3*k
    v=np.random.default_rng(n).normal(size=(2,2,m,m))
    # Large individual modes on both axes, including both frequency corners.
    y,x=np.indices((m,m))
    for i,j in ((0,-k),(k,k),(k,-k),(k,k-1),(k-1,-k)):
        v+=np.sin(2*np.pi*(x*i+y*j)/m+1.790)
    exact=np.fft.rfft2(v)
    u=rings(v)
    x,y=np.meshgrid(np.arange(m//2+1),np.rint(np.fft.fftfreq(m,d=1./m)))
    hit=np.maximum(abs(y),x)==k
    assert hit.sum()==4*k+1 and not u[...,~hit].any()
    assert np.linalg.norm(u[...,hit]-exact[...,hit])<3e-15*np.linalg.norm(exact[...,hit])


def test_units():
    a=Model("line",128,every=4)
    b=Model("line",128,every=4,folded=True)
    for n in SIZES:
        for t in (1,50,241):
            change=a.fft_count(n,t)-b.fft_count(n,t)
            assert abs(change-(13+(128*t-4)/4)*(2.-4./(1.5*n)))<1e-9
    with pytest.raises(ValueError):
        Model("ring",128,folded=True)
    with pytest.raises(ValueError):
        rings(np.ones((8,8)))
