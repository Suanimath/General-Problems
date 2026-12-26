"""Small deterministic checks for the post-unblinding diagnostics."""
from pathlib import Path
import numpy as np
import pytest
from numpy.testing import assert_allclose
from fields import (grid,resize,ft,inv,velocity_vorticity,reference,
                    resolved,product,SIZES)
from diagnostics import right_sides,recovery
from challengers import interpolate,fine_dealiased,fine_velocity,extra,stress,coarse_models
from summarize import collect,summary
from robustness import orientations,aggregations
from cost import transforms
from crosscheck import compare

HERE=Path(__file__).resolve().parent


def field(n):
    return np.random.default_rng(301).normal(size=(n,n))


def test_interpolant_nyquist_axes():
    x=field(32)
    assert_allclose(interpolate(ft(x),64)[::2,::2],x,atol=1.e-13)
    assert_allclose(interpolate(ft(x),48)[::3,::3],x[::2,::2],atol=1.e-13)
    with pytest.raises(ValueError):
        interpolate(ft(x),32)


def test_no_latent_uses_exact_R():
    # Insufficient wavenumber reach to alias back onto retained frequencies.
    n=64
    m=192
    raw=resize(ft(field(n)),m)
    raw[0,0]=0.
    y=inv(raw)
    w,t=reference(y,n)
    v=fine_velocity(y)
    assert_allclose(t,resolved(w),atol=1.e-13)
    assert_allclose(fine_dealiased(v,w),t[:3],atol=1.e-13)
    models=coarse_models(w)
    for correction in extra(v,w).values():
        assert_allclose(models["NGM4+R_visible"]-models["NGM4"],correction,atol=1.e-13)
    assert_allclose(stress(v,n),t[:3],atol=1.e-13)


def test_curl_and_flux_exact_product():
    n=32
    w=resize(ft(field(n)),n)
    w[0,0]=0
    r,s=right_sides(product(velocity_vorticity(w),n,3*n//2))
    assert_allclose(r,s,atol=2.e-14)


def test_recovery_perfect_ring():
    n=32
    m=50
    f=ft(field(96))
    y=resize(f,n)*grid(n)[-1]
    x,z,*_=grid(m)
    r=np.maximum(x,np.abs(z))/(n//2)
    estimate=resize(f,m)*((r>=1)&(r<17/16))
    d=recovery(1,0,y,f,estimate)
    for k in ("e","z"):
        assert 0<d[k+"_fraction"]<1
        assert_allclose([d[k+"_"+v] for v in ("skill","amp","cosine")],1.)


def test_budget_definitions():
    for n in (128,512):
        assert transforms(n,"point","NGM6")==18
        assert transforms(n,"point","NGM12")==42
        assert transforms(n,"point","tight")<18<transforms(n,"point","patch")<21
        assert 42<transforms(n,"point","band")<43
        assert transforms(n,"project","band")<transforms(n,"project","NGM6")


def test_records_are_consistent():
    cases,_,data,ids=collect(HERE/"data/test","test")
    assert len(data)==45 and len(set(ids.values()))==80
    original=list(summary(cases,data))
    alt=list(orientations(HERE/"data/diagnostics",cases,data))
    assert len(alt)==16
    for method in ("band","NGM6","LL"):
        s=next(v for v in original if v["case"]=="macro" and v["mode"]=="point"
               and v["model"]==method)
        fam=[d for d in aggregations(cases,data) if d["method"]==method]
        assert len(fam)==3
        assert_allclose(fam[0]["mean_cc"],s["pt_cc"],rtol=1.e-14)
        if method=="band":
            assert_allclose(alt[0]["cc"],s["pt_cc"],rtol=1.e-14)


def test_independent_scores():
    rows=compare(HERE/"data/test",HERE.parent/"audit_dns/data/holdout",tuple(SIZES))
    assert sum(q["frames"] for q in rows)==13600
    assert max(q["max_abs"] for q in rows)<1.e-8
