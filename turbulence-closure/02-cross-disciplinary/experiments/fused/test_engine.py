from pathlib import Path
import os
import numpy as np
import pytest
from engine import Grid,MODES,Engine,compare
from solver import ft


@pytest.fixture(scope="module")
def lib():
    if "FUSED_LIB" not in os.environ:
        pytest.skip("build advance.cpp and set FUSED_LIB")
    return Path(os.environ["FUSED_LIB"])


def example(n):
    g=Grid(n)
    a=ft(np.random.default_rng(1192).normal(size=(n,n)))
    a[0,0]=0
    return g.project(a)


@pytest.mark.parametrize("name",MODES)
@pytest.mark.parametrize("n,dt",[(64,.0007),(128,.0005)])
def test_operator_and_trajectory(lib,name,n,dt):
    compare(lib,name,example(n),10,dt)


@pytest.mark.parametrize("name",MODES)
def test_restart(lib,name):
    w=example(32)
    m=Engine(lib,name,32)
    assert m.call(w,15,.0005)==0
    x=m.fields.copy()
    assert m.call(-w,10,.0002)==0
    assert m.call(w,15,.0005)==0
    assert np.array_equal(x,m.fields)
    with pytest.raises(ValueError):
        m.call(w,16,.0005)
    with pytest.raises(ValueError):
        m.call(m.fields[1],10,.0005)
    with pytest.raises(ValueError):
        m.call(w.T,10,.0005)
    m.close()
    with pytest.raises(ValueError):
        m.call(w,15,.0005)


def test_constant_and_zero(lib):
    m=Engine(lib,"band",32)
    w=0*example(32)
    a,b,c=m.op(w)
    assert not (a.any() or b.any() or c.any())
    w[0,0]=1.
    with pytest.raises(ValueError):
        m.op(w)
