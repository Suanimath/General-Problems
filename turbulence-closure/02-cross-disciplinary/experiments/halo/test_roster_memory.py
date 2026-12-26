"""Control definitions, selection and budget gates on deterministic toy records."""
from dataclasses import asdict
import pytest
from calibrate_memory import options,measures,choose,FALLBACK,panel
from roster_memory import C,PRIMARY,configure,previous
from run_memory import compare
from lattice import Memory
from contract import KEYS,participants,order
from release import conservative


def dummy():
    jobs=options()
    rows=[];b=[]
    for tag,j in jobs.items():
        for i in panel.ORIGINS:
            rows.append(dict(tag=tag,origin=i,first_field=.35,
                log_E=.1,d_E=.2,d_Z=.3,drop_pool=.1))
        b.append(dict(tag=tag,failed=0,repairs=0,requests=0,wall_s=1.,device_s=.9,
                      units=j.work(C.n,panel.HORIZON)*8))
    return jobs,b,rows


def test_dev():
    j,b,r=dummy()
    assert len(j)==24
    s=measures(j,b,r)
    assert len(s)==24 and all(v["eligible"] for v in s)
    assert choose(s)==("odd112_145_100",True)
    for v in b:
        v["requests"]=v["repairs"]=1
    assert choose(measures(j,b,r))==(FALLBACK,False)
    b[0]["units"]+=1.
    with pytest.raises(ArithmeticError):
        measures(j,b,r)
    b[0]["units"]-=1.
    with pytest.raises(ValueError):
        measures(j,b,r[:-1])
    b[0]["requests"]+=2
    with pytest.raises(ValueError):
        measures(j,b,r)
    # The eligible set contains both cost and accuracy tradeoffs.
    s=[dict(r,loss=.100 if r["tag"]==FALLBACK else .1019) for r in s]
    assert choose(s)==("odd112_145_100",True)
    s=[dict(r,loss=.100 if r["tag"]==FALLBACK else .1021) for r in s]
    assert choose(s)==(FALLBACK,True)


def test_roster():
    old,_=previous.plan()
    source=participants(KEYS["whole"])[0]["flux"]
    for j in options().values():
        jobs=configure(j.main)
        assert len(jobs)==36
        assert set(order(C,jobs,3))==set(jobs)
        assert jobs[PRIMARY].main==j.main
        for tag in ("ngm6","jh","vector","band","lean","strip"):
            assert jobs[tag]==old[tag]
        for k in ("main","early"):
            obj=asdict(getattr(jobs["flux160"],k))
            assert obj.pop("subset")=="bare" and obj==asdict(getattr(source,k))
            assert getattr(jobs["twin_ngm6"],k).cap==getattr(j,k).cap
        for x in jobs.values():
            assert x.work(64,499)>0
            assert conservative(x,64,0,499)>=x.work(64,499)
            if isinstance(x.main,Memory):
                assert x.work(64,499)==4*(505*x.k+18)
                assert x.early.subset==x.main.subset
                assert (x.main.cap==0.)==(x.early.cap==0.)
        assert jobs["twin_ngm6"].channels==10
        assert jobs["twin_ngm6"].work(64,499)==10*(505*j.k+18)


def test_endpoints():
    base=dict(tag=PRIMARY,base="vector",common=30,low95=.001,high95=.003,
              wall_s_ratio=.96,device_s_ratio=.94,fft_units_ratio=.84)
    assert compare(base)["improved"]
    assert not compare(dict(base,low95=0.))["improved"]
    assert not compare(dict(base,low95=-.01))["within_tolerance"]
    assert compare(dict(base,low95=-.00999))["within_tolerance"]
    assert not compare(dict(base,common=29))["within_tolerance"]
    for key in ("wall_s_ratio","device_s_ratio","fft_units_ratio"):
        assert not compare(dict(base,**{key:1.}))["within_tolerance"]
