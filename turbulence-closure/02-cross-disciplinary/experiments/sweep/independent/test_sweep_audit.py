"""Only generated arrays and static registration files. No native or public data."""
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy import fft

import audit_sweep as audit
from sweep_contract import (H, HERE, PROJECT, Window, array_id, failure_time, ledger,
                            registration, rows, sha, units, until)
from sweep_fields import Harmonics, errors, raw_stats, recover, summarize
from sweep_scores import binary_p, clock_weights, draws, marginal, pairs


def test_registration_and_charge():
    a, aj, _ = registration("pressure")
    b, bj, _ = registration("late")
    assert (len(aj),len(bj)) == (54,50)
    assert list(a.members()) == list(range(1,40)) and list(b.members()) == list(range(30))
    assert len(a.chunks()) == 20 and len(b.chunks()) == 45
    assert b.chunks()[12:14] == [(36,3),(39,5)] and b.origin+b.horizon == 499
    assert until(a,aj["edge"])[-1] == 36*66
    assert units(a,aj["edge"]) == 25
    assert until(b,bj["budget"])[-1] == 64*199
    np.testing.assert_allclose(units(b,bj["budget"]), 29*(100/96)**2*math.log(100,96))
    assert units(a,aj["wave_ngm6"])*240 == units(a,aj["ngm6"])*48
    assert units(a,aj["two"]) == 5 and units(b,bj["smag"]) == 45
    np.testing.assert_allclose(failure_time(a,aj["edge"],432), 6*H)
    np.testing.assert_allclose(failure_time(a,aj["edge"],433), (6+1/36)*H)
    assert failure_time(a,aj["edge"],0) is None


def test_signed_phase_and_shell_identity():
    grid = Harmonics(32)
    x,y = np.meshgrid(np.arange(64)*np.pi/32,np.arange(64)*np.pi/32,indexing="ij")
    signal = (9+2*np.cos(4*x-3*y)+np.sin(4*y)+.4*np.cos(15*x+15*y)
              +2*np.cos(16*x)+3*np.sin(16*y)+np.cos(20*x-y))
    state = grid.project(signal[None])
    exact = np.zeros_like(state)
    def coefficient(a,b,val):
        z = val*np.exp(-(4*np.pi/32)**2*(a*a+b*b)/24)
        exact[0,15+b,15+a] = z
        exact[0,15-b,15-a] = np.conj(z)
        return abs(z)**2
    z5 = coefficient(4,-3,1.)
    z4 = coefficient(0,4,-.5j)
    corner = coefficient(15,15,.2)
    np.testing.assert_allclose(state,exact,atol=2.e-15)
    packed = grid.fingerprint_input(signal)
    np.testing.assert_allclose(grid.complete(packed[None]),exact,atol=2.e-15)
    s,m = grid.sample(state)
    grid.check_bins(s,m)
    np.testing.assert_allclose(s[0,1,[4,5,21]], [z4,z5,corner], rtol=1.e-12)
    np.testing.assert_allclose(m[0,:3], [z4/16+z5/25+corner/450,z4+z5+corner,
                                        16*z4+25*z5+450*corner])
    assert s[0,1,1:17].sum() < m[0,1]
    corrupt = s.copy()
    corrupt[0,0,5] *= .01
    corrupt_m = m.copy()
    corrupt_m[0,0] = corrupt[0,0].sum()
    with pytest.raises(ValueError,match="per-shell"):
        grid.check_bins(corrupt,corrupt_m)


def test_input_checksum_matches_standard_half_plane():
    # Independently crop the two corners of a conventional real transform.
    raw = np.random.default_rng(346).normal(size=(256,256)).astype(np.float32)
    half = fft.rfft2(np.array(raw.T,order="C",dtype=float),norm="forward")
    cropped = np.zeros((64,33),complex)
    cropped[:32,:32],cropped[-31:,:32] = half[:32,:32],half[-31:,:32]
    cropped[0,0] = 0
    x = fft.rfftfreq(64,d=1/64)
    y = fft.fftfreq(64,d=1/64)
    g = np.exp(-((4*np.pi/64)**2/24)*(x[None,:]**2+y[:,None]**2))
    assert array_id(cropped*g) == array_id(Harmonics(64).fingerprint_input(raw))


def test_time_drift_and_missing_track():
    w = Window("pressure", "validate",1,2,0,12,2,32,2)
    g = Harmonics(32)
    x = np.zeros((13,31,31),complex)
    x[:,15,20] = x[:,15,10] = 1.
    s,m = g.sample(x)
    s, m = np.stack([s,s],axis=1), np.stack([m,m],axis=1)
    first = x[:2]
    ref = summarize(w,g,s,m,first,first,np.zeros(2,bool))
    assert ref["moments"][0,0,4] == pytest.approx(1.5)
    gain = np.arange(13)*.01+1
    s *= gain[:,None,None,None]
    m *= gain[:,None,None]
    pred = summarize(w,g,s,m,first*1.05,first,np.array([False,True]))
    a = errors(pred,ref,16)
    assert a["energy_drift"][0] == pytest.approx(.05)
    assert a["d_Z"][0] == pytest.approx(.07)
    assert a["omega1"][0] == pytest.approx(.05)
    assert a["log_E"][0] == pytest.approx(math.log(1.07)/4)
    assert np.isnan(a["log_E"][1])
    np.testing.assert_allclose(pred["moments"][0,1:].mean(0),pred["moments"][0,0])


def test_missing_peers_cannot_change_a_tie():
    w = Window("pressure","validate",1,39,0,60,10,8,2)
    g = Harmonics(8)
    rng = np.random.default_rng(6)
    s = rng.uniform(.001,1.,(61,39,2,g.count))
    m = rng.uniform(2.,8.,(61,39,6))
    x = np.ones((39,7,7),complex)
    all_ok = summarize(w,g,s,m,x,x,np.zeros(39,bool))
    for n in (1,3,13,34):
        keep = rng.permutation(39) < n
        some_ok = summarize(w,g,s,m,x,x,~keep)
        for q in ("moments","spectrum"):
            assert np.array_equal(all_ok[q][keep],some_ok[q][keep])


def test_paired_bootstrap_and_clocks():
    v = np.array([.3,.5,-.3,.4,.2])
    oracle = np.random.default_rng(251226).choice(v,size=(300,len(v))).mean(axis=1)
    np.testing.assert_allclose(draws(len(v),300) @ v,oracle,atol=1e-15)
    assert binary_p(0,0) == 1 and binary_p(0,6) == 1/32
    counts = clock_weights(20,[2],300)
    assert np.all(counts[:,:2] == 1)
    w = np.arange(20)+.5
    first = np.random.default_rng(261228).integers(0,18,size=(300,5))
    later = (first[:,:,None]+np.arange(4))%18+2
    oracle = w[:2].sum()+w[later.reshape(300,-1)[:,:18]].sum(axis=1)
    np.testing.assert_array_equal(counts @ w,oracle)


def csv_file(path, rows):
    with path.open("w",newline="") as h:
        writer = csv.DictWriter(h,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def synthetic(root):
    """Generate 4 trajectories and 3 methods, with a pulse and censored samples."""
    _,original,_ = registration("pressure")
    w = Window("pressure","validate",1,4,0,12,2,32,2)
    jobs = {t:original[t] for t in ("wave","ngm6","edge")}
    cfg = dict(window=asdict(w),primary="wave",comparators=["ngm6","edge"],
               detail=["wave","edge"],seed=26122617,jobs=list(jobs.values()))
    out,cache = root/"results"/w.name, root/"sweep-cache"/w.name
    out.mkdir(parents=True)
    cache.mkdir(parents=True)
    grid = Harmonics(32)
    raw = np.random.default_rng(451).normal(size=(4,13,64,64)).astype(np.float32)
    initial = np.stack([grid.fingerprint_input(v[0]) for v in raw])
    ids = [dict(trajectory=i,raw=array_id(v[0]),input=array_id(u))
           for i,v,u in zip(w.members(),raw,initial)]
    code = {name:sha(PROJECT/name) for name in ("DATA.md","LOCK.md","competition.py",
            "predict.py","schedule.py","assess_sweep.py","locked/pressure.json")}
    run = dict(config=cfg,source="synthetic",step_duration=H,input=array_id(initial),
               ids=ids,code=code,seed=26122617)
    (out/"run.json").write_text(json.dumps(run))
    def stream(*_):
        yield from zip(w.members(),raw)
    s,m,truth,fingerprints = raw_stats(w,grid,stream(),run)
    failure_steps = {"wave":[0]*4,"ngm6":[2,0,0,0],"edge":[0,433,0,0]}
    factors = {"wave":1.04,"ngm6":1.2,"edge":1.12}
    tracks = {t:[] for t in jobs}
    data = {"public":summarize(w,grid,s,m,truth,truth,np.zeros(4,bool))}
    failed = {"public":np.zeros(4,bool)}
    setups,times = [],[]
    last = dict.fromkeys(jobs,array_id(initial))
    for t,job in jobs.items():
        af = factors[t]
        ss,mm = s.copy(),m.copy()
        ss[1:] *= af**2
        mm[1:,:,:3] *= af**2
        mm[1:,:,5] *= af
        failed[t] = np.array(failure_steps[t])>0
        data[t] = summarize(w,grid,ss,mm,truth*af,truth,failed[t])
        steps = job["k"]*(12+job["pulse"])
        setups.append(dict(tag=t,k=job["k"],pulse=job["pulse"],steps=steps,setup_s=.2,
                            buffer_bytes=200,fft_units=steps*units(w,job)*4))
        for i,idrow in enumerate(ids):
            f = failure_steps[t][i]
            tracks[t].append(dict(tag=t,**idrow,steps_done=f or steps,failed_step=f,
                     failed_time=failure_time(w,job,f),peak=1.,rescales=0,min_factor=1.,
                     capped=0,gap=0.,attempts=None,largest_excess=None))
    for b,(start,nf) in enumerate(w.chunks()):
        loop = np.random.default_rng(26122617+b).permutation(list(jobs))
        for slot,t in enumerate(loop):
            job = jobs[t]
            af = factors[t]
            k = job["k"]*(2 if start < job["pulse"] else 1)
            times_h = np.arange(start+1,start+nf+1)
            marks = job["k"]*(times_h+np.minimum(times_h,job["pulse"]))
            f = np.array(failure_steps[t])
            alive = (f==0) | (f>marks[:,None])
            sh,mo = s[times_h]*af**2,m[times_h].copy()
            mo[:,:,:3] *= af**2
            mo[:,:,5] *= af
            sh[~alive],mo[~alive] = np.nan,np.nan
            mon = np.zeros((4,24))
            mon[:,4],mon[:,5] = np.where(alive[-1],marks[-1],f),np.where(alive[-1],0,f)
            mon[:,6],mon[:,8] = 1.,1.
            payload = dict(shells=sh,moments=mo,alive=alive,monitor=mon,checks=np.zeros((3,4)))
            if b==0:
                one = np.stack([grid.fingerprint_input(v[1]) for v in raw])*af
                one[~alive[0]] = 0.
                payload["one"] = one
            path = cache/f"{t}-{b:03d}.npz"
            np.savez(path,**payload)
            current = sha(path)
            transfer = .05 if start == job["pulse"] and start else 0.
            times.append(dict(tag=t,block=b,slot=slot,start=start,frames=nf,k=k,
                batch=4,dt=H/k,steps_done=marks[-1],failed=int((~alive[-1]).sum()),projects=0,
                wall_s=1.+transfer,device_s=.9+transfer,transfer_s=transfer,
                transfer_device_s=transfer,fft_units=k*nf*4*units(w,job),
                spectrum_check=0.,moments_check=0.,peak_sample=0.,hermitian=0.,
                first=last[t],last=current,forecast=current,reduced=current))
            last[t] = current
    csv_file(out/"times.csv",times)
    csv_file(out/"tracks.csv",[x for rs in tracks.values() for x in rs])
    csv_file(out/"setup.csv",setups)
    mark = {p.name:sha(p) for p in out.iterdir()}
    (out/"complete.json").write_text(json.dumps(dict(data=mark,resumed=False)))
    _,detail,cost = ledger(w,jobs,run,out,cache)
    losses,tables = marginal(w,data,failed,tracks)
    tables.update(pairs(w,jobs,cfg,losses,failed,cost,detail))
    tables.update(cost=[dict(tag=k,**v) for k,v in cost.items()],reference=fingerprints)
    for name,table in tables.items():
        csv_file(out/(name+".csv"),table)
    np.savez(out/"statistics.npz",**{t+"_"+k:v for t,d in data.items() for k,v in d.items()})
    (out/"statistics.sha256").write_text(sha(out/"statistics.npz")+"  statistics.npz\n")
    return w,jobs,cfg,out,cache,stream,run


def test_full_generated_audit(monkeypatch):
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        w,jobs,cfg,out,cache,stream,run = synthetic(root)
        monkeypatch.setattr(audit,"registration",lambda _: (w,jobs,cfg))
        monkeypatch.setattr(audit,"members",stream)
        result = audit.run("pressure",root,root/"results")
        assert not result["mismatches"], result["examples"]
        assert result["censored_samples"] == 18
        assert result["primary_survival"]["rescued"] == 1
        assert result["primary_survival"]["common"] == 3
        assert result["primary_survival"]["wins"] == 4
        target = 2*math.log(1.2/1.04)
        assert result["primary_log_E"]["gain"] == pytest.approx(target)
        json.dumps(result,allow_nan=False,default=lambda x:x.item())
        # Alter a scored value, not the inputs. A sealed forecast may still have a bad score.
        table = rows(out/"scores.csv")
        table[0]["energy_drift"] = "0.01"
        csv_file(out/"scores.csv",table)
        again = audit.run("pressure",root,root/"results")
        assert again["mismatches"] == 1 and again["sections"]["scores"]["max_abs"] == .01
        # Tamper with the synthetic cache and assert that no observation can be read.
        def fail_if_open(*args):
            raise AssertionError("Opened observations before verifying all blocks")
        monkeypatch.setattr(audit,"members",fail_if_open)
        (cache/"edge-003.npz").write_bytes(b"bad")
        with pytest.raises(ValueError,match="Bad archive"):
            audit.run("pressure",root,root/"results")


def test_censor_and_switch_errors():
    with TemporaryDirectory(dir=HERE) as tmp:
        w,jobs,cfg,out,cache,stream,run = synthetic(Path(tmp))
        tracks,timing,_ = ledger(w,jobs,run,out,cache)
        fees = rows(out/"times.csv")
        next(r for r in fees if r["tag"]=="edge" and r["start"]=="6")["transfer_s"] = 0
        csv_file(out/"times.csv",fees)
        with pytest.raises(ValueError, match="Timer error"):
            ledger(w,jobs,run,out,cache)
        g = Harmonics(32)
        s,m,_,_ = raw_stats(w,g,stream(),run)
        path = cache/"edge-002.npz"
        with np.load(path,allow_pickle=False) as z:
            arrays = dict(z)
        arrays["alive"][0,1] = True
        np.savez(path,**arrays)
        timing["edge"][2]["reduced"] = sha(path)
        with pytest.raises(ValueError,match="Failure censoring mismatch"):
            recover(w,g,cache,jobs["edge"],tracks["edge"],timing["edge"],s[0],m[0])


def test_no_joint_survivors_and_exact_ties():
    _, spec, _ = registration("pressure")
    w = Window("pressure","validate",1,4,0,12,2,32,2)
    jobs = {k:spec[k] for k in ("wave","ngm6")}
    cfg = dict(primary="wave",comparators=["ngm6"],detail=[])
    costs = {k:dict(wall_s=4.,device_s=3.,fft_units=100.,job_s=5.) for k in jobs}
    times = {k:[dict(wall_s=1.)]*4 for k in jobs}
    a = np.array([1.,1.,np.nan,np.nan])
    f = np.isnan(a)
    scores = {"wave":{"log_E":a}, "ngm6":{"log_E":a[::-1]}}
    outcome = pairs(w,jobs,cfg,scores,{"wave":f,"ngm6":~f},costs,times,reps=300)
    risk = outcome["survival"][0]
    assert outcome["pairs"] == [] and risk["common"] == 0
    assert risk["wins"] == risk["losses"] == 2 and risk["within"]
    scores["ngm6"]["log_E"] = a
    outcome = pairs(w,jobs,cfg,scores,{"wave":f,"ngm6":f},costs,times,reps=300)
    assert outcome["survival"][0]["ties"] == 4 and outcome["pairs"][0]["ties"] == 2
    assert outcome["pairs"][0]["high"] == outcome["pairs"][0]["low"] == 0.


def test_unreleased_source_frames_are_not_sliced(monkeypatch):
    import sweep_fields
    calls = []
    class FakeTest:
        shape = (30,500,256,256)
        dtype = np.float32
        def __getitem__(self, what):
            calls.append(what)
            return "synthetic"
    monkeypatch.setattr(sweep_fields.np, "load", lambda *a,**kw:FakeTest())
    w,_,_ = registration("late")
    found = list(sweep_fields.members(HERE,w,sweep_fields.TEST_ID))
    assert found == [(i,"synthetic") for i in range(30)]
    assert calls == [(i,slice(300,500)) for i in range(30)]


def test_fully_failed_ensemble():
    w = Window("pressure","validate",1,2,0,12,2,32,2)
    g = Harmonics(32)
    raw = np.random.default_rng(9012).normal(size=(13,64,64))
    x = g.project(raw)
    s,m = g.sample(x)
    s,m = np.stack((s,s),axis=1),np.stack((m,m),axis=1)
    ok,dead = np.zeros(2,bool),np.ones(2,bool)
    ref = summarize(w,g,s,m,x[:2],x[:2],ok)
    forecast = summarize(w,g,s,m,x[:2],x[:2],dead)
    assert all(np.isnan(t).all() for t in forecast.values())
    _,tables = marginal(w,dict(public=ref,wave=forecast),dict(public=ok,wave=dead),
                        dict(wave=[dict(failed_time=1.,min_factor=1.,rescales=0)]*2))
    item = tables["means"][1]
    assert item["rate_hi"] == item["rate"] == 1.
    assert item["log_E"] is None and item["pooled_d_Z"] is None
    assert tables["means"][0]["rate_hi"] == pytest.approx(1-math.sqrt(.025))
