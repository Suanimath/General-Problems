"""Boundary cases isolated by peer review. No stochastic data or GPUs required."""
import numpy as np
import pytest
from bounds import stress
import factor


@pytest.mark.parametrize("fun",[stress.calculate,factor.calculate,factor.exhaustive])
@pytest.mark.parametrize("dtype",[np.int64,np.float64,np.complex64,np.complex128])
def test_numeric_promotion(fun,dtype):
    x=np.zeros((9,9),dtype=dtype)
    x[0,1]=x[0,-1]=x[2,0]=x[-2,0]=1
    y=fun(x,0)
    assert y.dtype==np.complex128
    assert abs(y[2,1]+1.5)<2.e-14


@pytest.mark.parametrize("fun",[stress.features,factor.features])
@pytest.mark.parametrize("d",[-1,True,1.5,3.,4])
def test_only_supported_integral_degrees(fun,d):
    with pytest.raises(ValueError):
        fun(8,12,d)
    assert len(fun(8,12,np.int32(3)))==8


@pytest.mark.parametrize("fun",[stress.features,factor.features])
@pytest.mark.parametrize("width",[np.inf,np.nan,-1.,0.])
def test_positive_finite_width(fun,width):
    with pytest.raises(ValueError):
        fun(8,12,1,width)


@pytest.mark.parametrize("fun",[stress.calculate,factor.calculate,factor.exhaustive])
@pytest.mark.parametrize("w",[np.ones((9,9)),np.ones((8,8)),np.ones((9,10)),np.zeros((9,))])
def test_bad_spectrum_diagnostic(fun,w):
    with pytest.raises(ValueError):
        fun(w,0)
