"""Tests of archived RK4 records and independent numeric identities. Does not launch CUDA."""
import math
from collections import defaultdict

import numpy as np
import pytest

from inspect_records import (CHECKS, LARGE, PROBE, DATA, HERE, STARTS, read, digest,
                             verify, compare_audit, load_archive)
from sensitivity import rows, evaluate, relation
from stability import velocity_correction, shell_weights
from nonlinear_test import Q, TEST, A, advection, direct, initial, padded


def test_prefix_and_source_identity():
    compare_audit()
    for case in CHECKS:
        summary = verify(case)
        assert summary["valid_rows"]==6 and summary["warnings"]==0
        assert summary["status"]=="complete" and summary["rhs"]==4*summary["steps"]
        assert summary["defect"]<1e-9
    for j in STARTS:
        primary = load_archive(f"check-{j:02d}-main")[0]
        half = load_archive(f"check-{j:02d}-half")[0]
        assert primary["trace"][0]["native_id"]==half["trace"][0]["native_id"]
        assert primary["trace"][0]["field_id"]==half["trace"][0]["field_id"]


def test_direct_nonlinearity_from_pair_sum():
    sparse = {**TEST,**{(-x,-y):v.conjugate() for (x,y),v in TEST.items()}}
    expected = np.zeros_like(initial())
    for (x,y),w in sparse.items():
        for (a,b),v in sparse.items():
            if abs(x+a)<512 and abs(y+b)<512:
                expected[(y+b)//400+1,(x+a)//4+A] += w*v*(y*a-x*b)/(x*x+y*y)
    got = advection(initial())
    np.testing.assert_allclose(got,expected,atol=1e-12,rtol=1e-14)
    assert expected[1,A]==0 and abs(expected).max()>100
    assert np.linalg.norm(padded(got))>0


def test_direct_budget():
    w = initial()
    for _ in range(4):
        state,(old,avg,adv,inst) = direct(w,.0005)
        f = np.zeros_like(w)
        f[1,A-1] = f[1,A+1] = -2.
        np.testing.assert_allclose((state-w)/.0005,adv-(.1+Q/20000)*avg+f,rtol=1e-12,atol=2e-12)
        assert abs(np.vdot(w,inst).real)<2e-12
        assert abs(np.vdot(w/np.maximum(Q,1),inst).real)<1e-13
        np.testing.assert_allclose(state,np.conj(state[::-1,::-1]),atol=1e-14)
        assert np.array_equal(old,w)
        w = state


def test_analytic_amplification():
    x = np.linspace(-.014,0,51)[:,None]
    y = np.linspace(-math.sqrt(8),math.sqrt(8),1001)[None,:]
    z = x+1j*y
    p = 1+z+z**2/2+z**3/6+z**4/24
    d = 1+z+z**2/2+z**3/6
    np.testing.assert_allclose(abs(p[-1])**2,(1+y**6*(y**2-8)/576).ravel(),atol=3e-15)
    assert np.min(np.real(p.conj()*d))>7/9-.014*15
    assert np.max(abs(p))<1+1e-14
    assert np.min(np.diff(abs(p),axis=0))>0


def test_interpolation_bound_for_random_bands():
    rng = np.random.default_rng(2112)
    n = 16
    k = np.fft.fftfreq(n,1/n)
    q = k[:,None]**2+k[None,:]**2
    keep = np.maximum(abs(k[:,None]),abs(k[None,:]))<n/2
    bins = np.rint(np.sqrt(q)).astype(int)[keep]
    weights = shell_weights(n)
    for _ in range(7):
        d = rng.normal(size=2)
        d /= np.linalg.norm(d)
        proj = (k[:,None]*d[0]+k[None,:]*d[1])[keep]
        np.testing.assert_allclose(np.bincount(bins,proj**2),.5*weights,atol=1e-12)
        w = np.fft.fft2(rng.normal(size=(n,n)),norm="forward")*keep
        w[0,0] = 0.
        z = np.bincount(bins,.5*abs(w[keep])**2)
        psi = w/np.maximum(q,1)
        fields = (1j*k[:,None]*psi,-1j*k[None,:]*psi)
        def maximum(size):
            high = np.zeros((2,size,size),dtype=np.complex128)
            high[:,k[:,None].astype(int),k[None,:].astype(int)] = np.stack(fields)
            v = np.fft.ifft2(high,norm="forward").real
            return np.max(np.hypot(*v))
        assert maximum(8*n)<=maximum(n)+velocity_correction(z,weights,n)


def test_distance_bound():
    rng = np.random.default_rng(19)
    for _ in range(32):
        x,b,c,f = rng.random((4,64))
        r = relation(x,b,c,f)
        assert abs(r["squared_fraction"])<=r["bound"]+1e-14
        assert bool(r["flip"])==(r["gap_new"]*r["gap_base"]<0)


def test_short_table_integrity():
    manifest = read(DATA/"short_sources.json")
    for source,sha in manifest.items():
        assert digest(HERE.parent.parent/source)==sha
    scores,gaps,means = evaluate()
    for objects,file in ((scores,"short_scores.csv"),(gaps,"short_gaps.csv"),(means,"short_means.csv")):
        stored = rows(DATA/file)
        assert len(stored)==len(objects)
        for r,t in zip(stored,objects,strict=True):
            for key,value in t.items():
                if isinstance(value,(float,np.floating)):
                    np.testing.assert_allclose(value,float(r[key]),rtol=1e-10,atol=1e-15)
                else:
                    assert str(value)==r[key]
    assert len(scores)==3*2*3*2*4*4
    assert len(gaps)==3*2*3*2*3*3


def test_nonlinear_gpu_evidence():
    path = DATA/"nonlinear_test.json"
    if not path.exists():
        pytest.skip("nonlinear test has not been archived")
    info = read(path)
    assert info["source_sha256"]==digest(HERE/"nonlinear_test.py")
    assert info["steps"]==4 and [r["dt"] for r in info["tests"]]==[.0005,.00025]
    for r in info["tests"]:
        assert r["passed"]
        assert all(v["relative"]<1e-12 and v["max_abs"]<1e-10 for v in r["arrays"].values())


def test_probe_and_long_output():
    if not (DATA/(PROBE+".complete.json")).exists():
        pytest.skip("T=12 check still pending")
    assert verify(PROBE)["valid_rows"]==49
    for case in LARGE:
        if (DATA/(case+".complete.json")).exists():
            verify(case)


def test_long_direct_recomputation():
    if not (DATA/"long_sources.json").exists():
        pytest.skip("all three complete long references required")
    for source,h in read(DATA/"long_sources.json").items():
        assert digest(HERE/source)==h
    windows = defaultdict(list)
    for r in rows(DATA/"window_spectra.csv"):
        if r["frame"]!="all" and 1<=int(r["shell"])<=64:
            for k in ("E","Z"):
                windows[int(r["frame"]),r["method"],k].append(float(r[k]))
    for j in STARTS:
        data = load_archive(f"{j:02d}-dns")[2]["spectra"]
        direct_mean = (data[100]+data[-1]+2*data[101:-1].sum(axis=0))/200
        for ix,key in enumerate(("E","Z")):
            np.testing.assert_allclose(direct_mean[ix,1:65],windows[j,"dns",key],rtol=2e-14)
    table = rows(DATA/"distances.csv")
    assert len(table)==8
    for r in table:
        for key in ("E","Z"):
            x = np.array([windows[j,r["method"],key] for j in STARTS])
            y = np.array([windows[j,"dns",key] for j in STARTS])
            err = lambda a,b:np.sqrt(np.sum((a-b)**2,axis=-1)/np.sum(b*b,axis=-1))
            expected = err(x,y).mean() if r["aggregation"]=="mean_distance" else err(x.sum(0),y.sum(0))
            np.testing.assert_allclose(expected,float(r[key]),rtol=1e-13,atol=1e-14)


def test_independent_windows_and_archived_les():
    import independent
    registry = {(r["frame"],r["method"]):r for r in read(HERE.parent/"data"/"les_sources.json")}
    check = independent.Compare()
    for j in STARTS:
        for model in independent.LES:
            x,obs = independent.trajectory(j,model,registry,check)
            for key,bounds in independent.WINDOWS.items():
                i,k,h = bounds
                y = x[i:k+1:h]
                direct = np.average(y,axis=0,weights=[1]+[2]*(len(y)-2)+[1])
                np.testing.assert_allclose(independent.average(x,bounds),direct,rtol=2e-14)
    assert check.count==12*201*4
    a = np.arange(201,dtype=float)
    for bounds in independent.WINDOWS.values():
        assert independent.average(a,bounds)==(bounds[0]+bounds[1])/2


def test_cost_episodes():
    from cost import compute
    report = compute()
    events = report["episodes"]
    assert len(events)>=6
    assert report["costs"]["dt_half"]["rhs"]==12000
    assert report["costs"]["all"]["rhs"]==(report["costs"]["dt_main"]["rhs"]+12000)
    if all((DATA/(case+".complete.json")).exists() for case in LARGE):
        if all(read(DATA/(case+".json"))["status"]=="complete" for case in LARGE):
            assert report["costs"]["dt_main"]["rhs"]==1200000
