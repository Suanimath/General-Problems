"""Pure CPU synthetic tests. Does not import the neural or accelerator runtimes."""
from dataclasses import replace
import numpy as np
import pytest
from rules import (CASES,STABLE,FULL,Interpolation,canonical,physical_check,order,
                   step_count,cheap,array_id,budget,OPERATIONS,H,weights,digest)
from grade import reduce_even,first_true,stricter
from records import audit_status,health_blocks
from competition_set import roster
from release import conservative
import proposals
import tune


def material(c):
    alt=proposals.proposed(dict(layer=None,ijh="ijh128_135",safe="safe163",rapid=None))
    m=dict(micro=cheap("micro",56,.165,1.),small=proposals.alias(tune.designs()["small145_200"],"small"))
    return roster(c,alt,m)


def field():
    r=np.random.default_rng(71)
    v=np.fft.rfft2(r.normal(size=(30,64,64)),norm="forward")
    v[:,32,:]=v[:,:,32]=v[:,0,0]=0.
    return canonical(v)[0]


def test_precisions_and_budgets():
    for c in CASES.values():
        jobs,cfg=material(c)
        assert len(jobs)==12 and cfg["precision"]==c.bits
        assert cfg["nominal_mac"]==OPERATIONS==1042808832
        assert abs(c.horizon*H/weights.DT+(.5 if c.horizon%2 else 0.)-step_count(c.horizon))<1.e-9
        assert cfg["learned_steps"]==step_count(c.horizon)
        assert budget(c,jobs["li"])==pytest.approx(
              sum(c.count*jobs["li"].charge(c.n,t,n) for t,n in c.blocks()))
        for tag in ("micro","small"):
            cost=c.count*sum(conservative(jobs[tag],c.n,t,n) for t,n in c.blocks())
            assert budget(c,jobs[tag])<=cost<budget(c,jobs["li"])
        assert all(set(order(c,jobs,n))==set(jobs) for n in range(len(c.blocks())))


def test_canonical_roundoff():
    v=field()
    v[:,3,0]+=.5j*1.e-6
    a,d=canonical(v)
    assert np.isclose(d,2.5e-7)
    assert np.array_equal(a,canonical(a)[0])
    for i,j in ((32,0),(1,32),(0,0),(2,0)):
        x=v.copy()
        x[:,i,j]+=.1j+.1
        with pytest.raises(ArithmeticError):
            canonical(x)


def test_peak_certificate():
    assert physical_check([4.],[0])[0]==28.
    assert np.isnan(physical_check([np.inf],[73])[0])
    for p in (np.inf,1.e6,np.nan,-.01):
        with pytest.raises(ArithmeticError):
            physical_check([p],[0])


def test_speed_bound_geometry():
    k=np.arange(32)[None,:]
    l=np.arange(-31,32)[:,None]
    q=k*k+l*l
    gain=np.sqrt((l/np.sinc(l/64))**2+(k/np.sinc(k/64))**2)*np.exp(-(4*np.pi/64)**2*q/24)
    assert 8.78<gain.max()/np.sqrt(2)<8.8


def test_odd_interpolation_never_changes_secondary_result():
    x=np.zeros((500,30,1))
    x[:,0,0]=np.arange(500.)
    x[1::2,0,0]=1.e8
    a=reduce_even(FULL,x,np.ones(30,bool))
    assert a[0,0]==(100+498)/2
    b=reduce_even(STABLE,x[:201],np.ones(30,bool))
    assert b[0,0]==120.
    assert not np.any(b[1:])


def test_energy_threshold():
    raw=[dict(failed_step=i,failed_time=H*i/142.5 if i else None) for i in (0,10,1800,0)]
    y=np.zeros((20,4),bool)
    y[5,:3]=True
    y[6:,2]=True
    f=first_true(y)
    assert list(f)==[6,6,6,0]
    h=stricter(STABLE,Interpolation(),raw,f)
    assert [a["failed_step"] for a in h]==[855,10,855,0]
    assert [a["native_step"] for a in h]==[0,10,1800,0]


def test_archive_roundoff(tmp_path):
    c=replace(STABLE,burn=2,horizon=8)
    records=[]
    ref=field()
    prev=ref
    times=[]
    for b,(t,n) in enumerate(c.blocks()):
        raw=np.repeat(ref[:,None],n,axis=1).astype(np.complex64)
        a,m=canonical(raw.swapaxes(0,1))
        y=np.concatenate([prev[None],a])
        obs=np.zeros((30,24))
        obs[:,11]=2.
        obs[:,12]=m
        path=tmp_path/f"li-{b:03d}.npz"
        np.savez(path,over=np.zeros((n,30),bool),li=raw,monitor=obs)
        times.append(dict(reduced=digest(path),forecast=array_id(y),
                          last=array_id(a[-1]),exceedances=0))
        prev=a[-1]
    for v in obs:
        records.append({k:str(s) for k,s in audit_status("li",v).items()})
    mask,peak=health_blocks(c,Interpolation(),records,times,tmp_path,ref)
    assert not mask.any() and mask.shape==(8,30) and peak==0.
    times[0]["forecast"]="0"*64
    with pytest.raises(ValueError):
        health_blocks(c,Interpolation(),records,times,tmp_path,ref)
