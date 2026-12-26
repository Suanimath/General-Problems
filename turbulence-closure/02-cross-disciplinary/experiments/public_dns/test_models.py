"""Regression tests. No DNS file, training label or network is required."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from fields import (ft,inv,resize,reference,grid,ngm,geometry,transfers,
                    resolved,velocity_vorticity,outer,product)
from model import band, complete, budget, rates, symbols


def field(n=32,seed=13):
    a=ft(np.random.default_rng(seed).standard_normal((n,n)))
    a[0,0]=0
    return resize(a,n)*grid(n)[-1]


def test_pair_fourier_and_les():
    n=32
    w=field(n)
    assert_allclose(ft(inv(w)),w,atol=1e-15)
    assert_allclose(resize(resize(w,2*n),n),w,atol=0)
    fine=inv(resize(w/grid(n)[-1],2*n))
    u,truth=reference(fine,n)
    assert_allclose(u,w,atol=1e-15)
    assert_allclose(resolved(w),truth,atol=5e-16)
    assert_allclose(band(w,gain=0,covariance=0,guard=False),truth,atol=5e-16)
    assert_allclose(transfers(ngm(w,1),geometry(w))[0],0,atol=1e-15)


def test_direct_ngm6():
    wh=field()
    n=wh.shape[0]
    x,y,_,_,s,_=grid(n)
    uvw=velocity_vorticity(wh)
    ref=0.
    import itertools,math
    for rank in range(1,4):
        for perm in itertools.product((1j*x,1j*y),repeat=rank):
            p=uvw
            for f in perm:
                p=p*f
            ref+=outer(inv(p))*((2*s)**rank/math.factorial(rank))
        assert_allclose(ngm(wh,rank),ref,atol=1e-15)
    assert_allclose(ngm(wh,3,return_series=True)[1],ngm(wh,2),atol=1e-15)


def test_zero_and_shear():
    n=32
    w=field(n)
    assert_allclose(band(0*w),0,atol=1e-18)
    w[1:,:]=0
    a,z,total,nu=band(w,details=True)
    pt,pz=transfers(a,geometry(w))
    assert_allclose(pt,0,atol=1e-15)
    assert_allclose(pz,0,atol=1e-15)


def test_resolved_plus_high_and_derivative():
    n=64
    w=field(n)
    kx,ky,q,iq,_,g=grid(n)
    raw=w/g
    t,z,total,nu=band(w,details=True)
    assert_allclose(resize(z,n),0,atol=1e-20)
    rhs=-(1j*kx*total[3]+1j*ky*total[4])/g
    rhs2=((kx*kx-ky*ky)*total[1]+kx*ky*(total[2]-total[0]))/g
    assert_allclose(rhs,rhs2,atol=2e-14)
    e,zz=rates(raw,rhs)
    assert zz<=1e-13 and n*n*e<=zz+1e-12
    assert_allclose(e,np.mean(inv(raw*iq)*inv(rhs)),atol=1e-14)
    assert_allclose(zz,np.mean(inv(raw)*inv(rhs)),atol=1e-14)
    assert nu>=0
    # Compare the retained total product against an independent 3N quadrature.
    _,_,total0,_=band(w,details=True,guard=False)
    larger=resize(raw,3*n)+resize(z,3*n)
    a=velocity_vorticity(larger)
    v=velocity_vorticity(raw*(q/(n//2)**2)**1.25)
    want=g*(product(a,n,3*n)+0.35*product(v,n,3*n))
    assert_allclose(total0,want,atol=1e-15)
    projected=band(w,project=True)
    assert_allclose(projected,inv(total-product(velocity_vorticity(w),n,3*n//2)),atol=1e-15)


def test_compressed_hessian_trace():
    # Finite differences of the full projected gradient on a REAL high subspace.
    n,m=8,14
    w=field(n)
    raw=resize(w/grid(n)[-1],m)
    d,remove,x,y,_=symbols(n,m,1.5,1.25)
    u=d*raw
    eps=((inv(x*u)**2+inv(y*u)**2).mean()/16)
    def phi(a):
        l,r=inv(x*a),inv(y*a)
        g=eps/(l*l+r*r+eps)
        return -(x*ft(l*g)+y*ft(r*g)),np.mean(g*g)
    k=grid(m)[:2]
    mask=np.maximum(k[0],np.abs(k[1]))==n//2
    basis=[]
    for i,j in zip(*np.where(mask)):
        if not j and i>=m//2:
            continue
        delta=np.zeros_like(raw)
        for r in [1.,1j]:
            delta[i,j]=r/np.sqrt(2)
            if j==0:
                delta[-i,0]=np.conj(delta[i,0])
            h=1e-6
            dg=(phi(u+h*delta)[0]-phi(u-h*delta)[0])/(2*h)
            basis.append(np.mean(inv(dg)*inv(delta)))
    assert len(basis)==32
    assert_allclose(np.mean(basis),phi(u)[1],rtol=2e-8)


@pytest.mark.parametrize("seed",range(4))
def test_budget_minimum_nonnegative(seed):
    n=32
    w=field(n,seed)
    kx,ky,q,_,_,g=grid(n)
    total=ft(np.random.default_rng(seed).normal(size=(5,n,n)))
    def evaluate(t):
        e,z=rates(w/g,-(1j*kx*t[3]+1j*ky*t[4])/g)
        return max(z,n*n*e-z)
    orig=total.copy()
    nu=budget(w,total)
    assert evaluate(total)<=1e-12
    if nu>0:
        assert evaluate((total+orig)/2)>0
    else:
        assert_allclose(total,orig,atol=0.)


def test_axis_reflection_rotation_and_lattice_translations():
    w=field(64)
    t=band(w)
    # Physical reflection across x=y exchanges u and v. Omega is a pseudoscalar.
    tt=band(ft(-inv(w).T))
    expect=t[[2,1,0,4,3]].transpose(0,2,1).copy()
    expect[3:]*=-1.
    assert_allclose(tt,expect,atol=1e-14)
    # The nonlinear score uses samples on m points, so choose a common shift.
    wr=ft(np.roll(inv(w),16,axis=0))
    assert_allclose(band(wr),np.roll(t,16,axis=-2),atol=1e-14)
    assert_allclose(band(2*w),4*t,atol=1e-14)


def test_tail_continuity_for_tiny_outer_mode():
    from model import tail,candidate
    n=64
    w=field(n)*0
    w[0,n//8]=1.
    assert tail(w)==0.
    for eps in (1.e-4,1.e-6,1.e-8):
        v=w.copy()
        v[0,n//2-1]=eps
        mu=tail(v)
        g=grid(n)[-1]
        lo,hi=n//8,n//2-1
        c=(lo*g[0,lo]/(hi*g[0,hi]))**2
        edge=c*eps**2
        mass=(lo/(n//2))**5+edge*(hi/(n//2))**5
        assert_allclose(mu,1.75*64*(edge/mass)**2,rtol=1e-13)
    assert_allclose(candidate(v),candidate(w),atol=1.e-8)
    assert_allclose(candidate(w*0),0.,atol=0.)


def test_cell_gradient_orthogonal_and_candidate_axis_swap():
    from model import patch,patch_symbols,candidate,compact
    w=field(128)
    n=w.shape[0]
    m=int(n*35/32)
    u=patch_symbols(n,m,17/16,.125)[0]
    a=inv(u*resize(w,m))
    dx=(np.roll(a,(1,1),axis=(0,1))-a)/np.sqrt(2)
    dy=(np.roll(a,1,axis=0)-np.roll(a,1,axis=1))/np.sqrt(2)
    assert_allclose(np.mean(dx**2+dy**2),
                    np.mean(inv((grid(n)[2]/(n//2)**2)**.75*w)**2),rtol=1e-13)
    for method in (patch,candidate,compact):
        ref=method(w)[[2,1,0,4,3]].transpose(0,2,1).copy()
        ref[3:]*=-1.
        assert_allclose(method(ft(-inv(w).T)),ref,atol=1e-14)


def test_scoring_and_ablation_algebra():
    from assess import frame_scores
    w=field(128)
    fine=inv(resize(w/grid(128)[-1],256))
    f=np.random.default_rng(8).normal(size=(256,256))
    wh,y=reference(fine+f,128)
    rows=list(frame_scores(wh,y))
    r={a["model"]:a for a in rows}
    assert len(rows)==len(r)
    assert np.isnan(r["NGM2"]["pt_cc"])
    assert r["LL"]["res_rel"]==1
    assert r["band"]["curl_error"]<1.e-10
    for name,row in r.items():
        if name!="NGM2":
            assert np.isfinite(row["pt_cc"])


def test_cpp_conformance_if_built():
    from timing import make,MODES,python_reference
    import os
    from pathlib import Path
    if "BAND_LIB" not in os.environ:
        pytest.skip("build speed.cpp and export BAND_LIB")
    lib=Path(os.environ['BAND_LIB']).resolve()
    n=128
    w=field(n)
    for mode,names in MODES.items():
        for name in names:
            plan=make(lib,n,name,project=(mode=="project"))
            for x in (w,0*w,-w):
                ref=python_reference(x,name,project=(mode=="project"))
                assert_allclose(plan(x),ref,rtol=1.e-10,atol=1.e-12,err_msg=name)
            plan.close()
