"""Synthetic high-Re protocol and score regression. Does not open test data."""
from dataclasses import replace,asdict
import json
from pathlib import Path
import numpy as np
import pytest
import score_re as sc
from plan import jobs,settings,sequence,units,grid,project,PAIR,SIZES,array_id,digest,save,read


@pytest.mark.parametrize("n",SIZES)
def test_protocol(n):
    c=settings(n)
    assert (c.burn,c.horizon,c.steps,c.blocks)==(100,200,n//2,40)
    models=jobs(c)
    assert len(models)==16
    assert models["quick"].k*2==models["ngm6"].k==models["wave"].k//5
    assert units(c,models["wave"])<units(c,models["ngm6"])
    for b in range(c.blocks):
        assert sorted(sequence(c,b))==sorted(models)


def test_projection():
    w=np.zeros((3,128,65),np.complex128)
    w[:,1,4]=1.+1.j
    w[:,32,2]=3.
    w[:,3,32]=4.
    w[:,-2,7]=6.
    q=grid(64)[2]
    z=project(w,64)
    assert z.shape==(3,64,33)
    assert np.all(z[:,1,4]==(1.+1.j)*np.exp(-(4*np.pi/64)**2*q[1,4]/24))
    assert np.all(z[:,-2,7]==6.*np.exp(-(4*np.pi/64)**2*q[-2,7]/24))
    assert np.count_nonzero(z)==6


def test_leave_one():
    q=sc.describe_pair(np.array([1,3,7]),np.array([3,5,6]),np.array(PAIR))
    assert q["wins"]==2 and q["losses"]==1
    assert (q["omit_00"],q["omit_09"],q["omit_19"])==(.5,.5,2.)
    assert q["gain"]==1.
    q=sc.describe_pair(np.array([1,3]),np.array([3,5]),np.array([0,19]))
    assert q["omit_09"] is None and q["omit_19"]==2.


def write(f,obj):
    f.write_text(json.dumps(obj,sort_keys=True))


def fake(tmp,monkeypatch):
    """Two informative failure modes, including a member outside the paired subset."""
    monkeypatch.setattr(sc,"MASTER",tmp/"inputs")
    monkeypatch.setattr(sc,"TRUTH",tmp/"reference")
    out=tmp/"outputs"
    cache=tmp/"cache"
    for p in (out,cache,sc.MASTER,sc.TRUTH):
        p.mkdir()
    c=replace(settings(32),horizon=4,burn=2,block=1)
    models=jobs(c)
    u=np.fft.rfft2(np.random.default_rng(12).normal(size=(5,20,32,32)),norm="forward")
    u[:, :, 0, 0]=0.
    w=project(u,32)
    wids=[array_id(v) for v in w[0]]
    for i in range(20):
        entry=sc.MASTER/f"frame_{i:02d}"
        entry.mkdir()
        write(entry/"input.json",dict(setup=dict(file_sha256="case1"),info=dict(raw_sha256=str(i))))
    write(out/"run.json",dict(source="case1",condition=asdict(c),interval=.25,
            jobs=[asdict(j) for j in models.values()],paired=PAIR))
    qas={}
    hashes={}
    starts=[]
    setup=[]
    timing=[]
    for m,j in models.items():
        setup.append(dict(tag=m,setup_s=.1,buffer_bytes=4096))
        f=1. if m=="fast" else 1.05
        y=w.copy()
        y[1:]*=f
        bad=([3,9] if m=="ngm6" else [0,9,19] if m=="visible" else [])
        for i in range(20):
            fail=j.k+2 if i in bad else 0
            starts.append(dict(tag=m,trajectory=i,input=wids[i],raw=str(i),
                    steps_done=fail or 4*j.k,failed_step=fail,min_factor=1.,peak=1.,
                    rescales=0,capped_stages=0,gap=0.))
        from metrics_long import describe
        qas[m]=np.array([describe(z)[1] for z in y])
        qas[m][2:,bad]=np.nan
        y[2:,bad]=0.
        path=cache/(m+".npy")
        np.save(path,y[:,PAIR])
        hashes[m]=digest(path)
    for b in range(c.blocks):
        for i,m in enumerate(sequence(c,b)):
            j=models[m]
            failures=sum(int(r["failed_step"])>0 and r["tag"]==m for r in starts) if b>=1 else 0
            timing.append(dict(tag=m,k=j.k,slot=i,block=b,batch=20,dt=.25/j.k,failed=failures,
                      fft_units=20*units(c,j),device_s=2.,wall_s=2.1))
    np.savez_compressed(out/"diagnostics.npz",**qas)
    for key,v in (("times",timing),("setup",setup),("tracks",starts)):
        save(out/(key+".csv"),v)
    write(out/"complete.json",dict(data={k:digest(out/k) for k in sc.CHECKS},hashes=hashes))
    items={}
    for i in PAIR:
        k=f"{i:02d}-dns"
        f=sc.TRUTH/(k+".complete.json")
        write(f,{"synthetic":True})
        items[k]=digest(f)
    monkeypatch.setattr(sc,"reference",lambda *args:(w[:,PAIR],items))
    return c,out,cache


def test_complete(tmp_path,monkeypatch):
    c,out,cache=fake(tmp_path,monkeypatch)
    fail=sc.measured(out,c)
    sc.convert(out,c,None,cache)
    sc.tables(out,c,fail)
    r={r["tag"]:r for r in read(out/"means.csv")}
    assert r["fast"]["log_E"]=="0.0"
    assert r["visible"]["log_E"]==""
    assert int(r["ngm6"]["paired_failures"])==1
    q=next(r for r in read(out/"survival.csv") if r["tag"]=="fast" and r["base"]=="ngm6")
    assert int(q["common"])==18 and int(q["paired_available"])==2
    r=next(r for r in read(out/"pairs.csv") if r["tag"]=="fast" and r["base"]=="ngm6")
    assert float(r["gain"])==pytest.approx(2*np.log(1.05))
    assert r["omit_09"]==""
    (cache/"wave.npy").write_bytes(b"broken")
    with pytest.raises(ValueError):
        sc.convert(out,c,None,cache)
    (out/"times.csv").write_text("bad schedule")
    with pytest.raises(ValueError):
        sc.measured(out,c)
