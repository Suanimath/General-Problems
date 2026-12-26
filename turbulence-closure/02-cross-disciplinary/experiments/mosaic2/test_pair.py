"""Numerical regressions with independent quadrature and known Fourier identities."""
from dataclasses import replace
import numpy as np
import pytest
import run
from spec import names,methods,BASES,SEEDS,GRIDS,transforms,order,MAIN,step_size
from pair import Pair,TAPS,DUAL,FORMULAS,factors,bracket,reference,synthetic


@pytest.mark.parametrize("n",GRIDS)
def test_alias(n):
    rng=np.random.default_rng(n)
    p=Pair("test",cap=0.)
    m,_=p.layout(n)
    tab=factors(n,p,.32/n,half=False)
    w=np.fft.fft2(rng.normal(size=(n,n)),norm="forward")*tab[2]
    w[0,0]=.2-.3j
    before,after=(bracket(w,m,tab,s) for s in (1,-1))
    projected=bracket(w,3*n//2,(*tab[:-1],np.ones_like(tab[-1])),1)
    scale=np.linalg.norm(projected)
    assert np.linalg.norm(before-after)>.001*scale
    assert np.linalg.norm(.5*(before+after)-projected)<1e-13*scale
    assert abs(np.vdot(w,projected).real)<1e-13*scale
    assert abs(np.vdot(tab[3]*w,projected).real)<1e-13*scale


@pytest.mark.parametrize("n",GRIDS)
def test_timing(n):
    run.ensure_ledger()
    assert len(set(names()))==len(names())
    for r in range(8):
        for s in SEEDS:
            assert sorted(names())==sorted(order(n,r,s))
    calls,m,c,io=transforms(n,MAIN)
    assert calls==2*round(4/step_size(n))+28 and m==15*n//16
    assert c<io<transforms(n,"exponax")[2]*10/12
    for scheme in DUAL:
        p=Pair("test",scheme=scheme,halves=1)
        assert p.rhs(400)==824
        assert replace(p,rule="exact").rhs(400)==1616
        assert replace(p,rule="grid").rhs(400)==808


def test_mask_invalid():
    for opts in (dict(side=10),dict(halves=1),dict(mapping="ignore"),
                 dict(scheme="advance",rule="biased"),dict(width=1.01)):
        with pytest.raises(ValueError):
            Pair("a",**opts)


def test_moments():
    a,b=TAPS["cancel"]
    for j in range(5):
        times=-np.arange(len(a))
        assert a@times**j+(j*b@times**max(j-1,0))==1.
    assert b@(-1.)**np.arange(len(a))==0.
    for v in FORMULAS.values():
        v.check()


@pytest.mark.parametrize("scheme",[*DUAL,"cancel"])
def test_order(scheme):
    v=1.1*synthetic(32)
    p=Pair("test",rule="exact",scheme=scheme,halves=1,cap=0.)
    def run_at(k):
        return reference(v,p,k,k,dt=.4/k,fields=True)[0]
    z=run_at(128)
    err=np.array([np.linalg.norm(run_at(k)-z) for k in (16,32,64)])
    order=np.log2(err[:-1]/err[1:])
    assert (order>3.45).all() and (order<4.55).all(),order


def test_staggered_order():
    p=Pair("test",cap=0.)
    v=1.9*synthetic(32)
    def run_at(q,k):
        return reference(v,q,k,k,dt=.4/k,fields=True)[0]
    z=run_at(replace(p,rule="exact"),160)
    errors=lambda q:np.array([np.linalg.norm(run_at(q,k)-z) for k in (40,80)])
    a=errors(p)
    b=errors(replace(p,scheme="wide"))
    assert 1.85<np.log2(a[0]/a[1])<2.2
    assert .6<np.log2(b[0]/b[1])<1.25
    assert a[1]<.1*b[1]
