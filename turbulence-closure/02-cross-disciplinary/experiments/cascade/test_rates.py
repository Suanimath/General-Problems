"""No real trajectory is needed to test the budget and the coarse-only data path."""
from collections import Counter
from dataclasses import replace
import numpy as np
import pytest
from config import RUN,FALLBACK,BUDGET,Cascade,DT,options,common,family,panel,choose,law,physical
from select_rates import rows
from observe import evaluate,group
from transfer import ft,grid,jacobian,rates,resize
from validate_tail import templates


def crop(x,n,xp):
    return np.stack([resize(z,n) for z in x])


@pytest.mark.parametrize("n",[64,128])
def test_coarse_rhs(n):
    w=resize(ft(np.random.default_rng(n).normal(size=(n,n))),n)
    w[0,0]=0.
    g=grid(n)[5]
    z,y=evaluate(np.array([w*g]),n,np,crop)
    q=jacobian(w,n)
    assert np.linalg.norm(q-y[0])<1e-12*np.linalg.norm(q)
    power,flux=group(n,abs(z[0])**2,(z[0].conj()*y[0]).real)
    old=rates(w,q)
    assert np.allclose(power,old[0],atol=1.e-14)
    assert np.allclose(flux,old[7].sum(axis=1),atol=1.e-14)


def test_plan():
    jobs=options()
    assert len(templates())==172
    assert Counter(family(j) for j in jobs.values())==dict(ladder=25,jh=60,line=27,ngm6=12)
    assert set(FALLBACK.values())<=jobs.keys()
    assert set(common.order(RUN,jobs,4))==set(jobs)
    assert len(RUN.blocks())==101 and RUN.blocks()[-1]==(496,3)
    for j in jobs.values():
        assert j.steps(6)==6*j.early.k
        assert j.steps(499)==6*j.early.k+493*j.k
        assert np.isclose(j.first_time(j.steps(499)),499.*DT[j.src])
        assert j.first_time(j.steps(6))==6.*DT[j.src]
        assert np.isclose(sum(j.charge(64,t,l) for t,l in RUN.blocks()),j.work(64,499))
        assert (j.work(64,499)>BUDGET)==(family(j)=="ngm6" and j.k==32)
        if family(j)!="line":
            assert j.work(64,499)==j.channels*(j.steps(499)+18)
    with pytest.raises(ValueError):
        replace(j,multiple=1)


def test_choose():
    jobs=options()
    b=[];o=[]
    for k,j in jobs.items():
        b.append(dict(tag=k,failed=0,requests=0,repairs=0,units=j.work(64,panel.HORIZON)*8,
                      wall_s=1.,device_s=.9))
        for i in panel.ORIGINS:
            o.append(dict(tag=k,origin=i,first_field=.3,log_E=.1,d_E=.2,d_Z=.2,drop_pool=.22))
    table=rows(jobs,b,o)
    best=choose(table)
    assert [jobs[d["tag"]].k for d in best.values()]==[48,56,24,56]
    altered=[dict(v,first=.36 if jobs[v["tag"]].k<=56 else .3) for v in table]
    assert jobs[choose(altered)["ladder"]["tag"]].k==64
    assert choose([dict(v,within=False) for v in table])=={
        k:dict(tag=v,passed=False) for k,v in FALLBACK.items()}
    with pytest.raises(ValueError):
        rows(jobs,b[1:],o)


def test_transfer_path(monkeypatch):
    import config
    k=32
    fn=law.split
    data=np.arange(k,dtype=float)
    monkeypatch.setattr(config,"coefficients",lambda *args:data)
    with physical():
        p=Cascade("flux",64,.145,scheme="wide4")
        g,d=law.split("kf",64,p)
        assert np.all(g==1) and d[12,31]==d[-31,8]==31 and not d[32].any()
        assert d[1,-1]==0.
        assert np.all(law.scalar("kf",64,p).decay>0.)
    assert fn is law.split
    with pytest.raises(ValueError):
        replace(p,rate=1.25)


def test_blind_group():
    from run_tail import duplicates
    from roster_tail import configure,equiv
    from config import previous
    import study,tally
    jobs=options()
    methods=configure({k:jobs[v] for k,v in FALLBACK.items()})
    old=previous.plan()[0]
    assert len(methods)==45 and list(methods)[:2]==["ngm6","jh"]
    assert methods["ladder"].multiple==4
    for k in ("vector","ngm6","jh","band","strip"):
        assert methods[k]==old[k]
    assert 2.4<equiv(.32)<2.5
    for k,j in methods.items():
        assert j.tag==k
        assert j.work(64,499)==pytest.approx(sum(j.charge(64,t,l) for t,l in RUN.blocks()))
        assert j.k==j.rate(6)
    assert methods["ngm6_border"].work(64,499)<BUDGET
    data=[dict(trajectory=i,input=i%2,raw=i) for i in range(3)]
    r=duplicates(data,[("test",[dict(trajectory=0,input=10,raw=1)])])
    assert r==[dict(trajectory=1,field="raw",other="test",index=0),
               dict(trajectory=2,field="input",other="next50",index=0)]
    assert tally.__name__=="tally" and study.C!=RUN
