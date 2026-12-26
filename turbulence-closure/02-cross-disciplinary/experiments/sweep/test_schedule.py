"""Offline checks. No CUDA import, no public data."""
import pytest
import numpy as np
from schedule import H,Trial,development


def test_count():
    assert len(development())==70
    for j in development():
        assert j.fft(64)>0 and j.fft(32)>0
        assert j.work(64,60)==pytest.approx(
            sum(j.rate(i)*j.fft(64) for i in range(60)))
        assert j.first_time(0) is None
        for m in range(1,61):
            assert j.first_time(j.steps(m))==pytest.approx(m*H)
            assert j.first_time(j.steps(m)-1)==pytest.approx((m-1/j.rate(m-1))*H)


@pytest.mark.parametrize("n",[32,64,128])
def test_rates(n):
    large=(25/24)**2*np.log(25*n/16)/np.log(3*n/2)
    for model,cn,swept in (("ngm6",95,19),("ngm4",75,15),("jh",25,5),("balance",25,5),
                ("line",29,6),("fast",29*large,6*large),("visible",25,5),("leith",25,5)):
        assert Trial("s",model,4,"cn").fft(n)==pytest.approx(cn)
        for method in ("sweep","wave"):
            assert Trial("s",model,4,method).fft(n)==pytest.approx(swept)
    for model,cn in (("band",55*large),("ngmr",120),("sdmm2",180),("smag",45)):
        assert Trial("s",model,4,"cn").fft(n)==pytest.approx(cn)


@pytest.mark.parametrize("changes",[dict(k=1.2),dict(k=6),dict(model="bare"),dict(pulse=1),
     dict(pulse=-6),dict(pulse=3,family="wave"),dict(k=8192,pulse=3),dict(damp=.051)])
def test_fail_fast(changes):
    with pytest.raises(ValueError):
        Trial(**dict(dict(tag="a",model="fast",k=12),**changes))
