"""Small synthetic independent checks. No benchmark input or output files are read."""
from dataclasses import replace,asdict
import json
from pathlib import Path
import numpy as np
import pytest
from contract import GROUPS,KEYS,Entrant,Model,Trial,restore_spec,digest,save,order,SEED,DT
from release import conservative,verify
from tally import decision,affordable
from reader import tail_range
from competition import HEADER,BYTES,SIZE,block_summary,FullGrid,save_fields,status
from assess_sweep import recovered,reduce_group
from metrics_long import describe
from direct import fixture


def test_affordable_batches():
    assert affordable(-9.9,-1.)==(1,9)
    for fixed in (-6.,-3.,-.01,0.,1.,6.,8.75):
        for savings in (-3.,-1.,0.,1.,3.):
            start,stop=affordable(fixed,savings)
            assert [(start is not None and start<=n and (stop is None or n<=stop))
                    for n in range(1,41)]==[fixed<=n*savings for n in range(1,41)]


def coupled():
    p=Model("line",128,cap=.15,folded=True,every=4,scheme="wide4")
    return Entrant("strip","kf",p,replace(p,k=256,cap=.09))


@pytest.mark.parametrize("c",GROUPS)
def test_clock(c):
    if c.src=="kf":
        a=coupled()
    else:
        a=Entrant("joint",c.src,Model("joint",88))
    legacy=Trial("original","ngm6",48,"cn")
    b=Entrant("original",c.src,baseline=legacy)
    for j in (a,b):
        assert restore_spec(asdict(j))==j
        count=units=0
        for t,h in c.blocks():
            assert t==count and t+h<=c.horizon
            assert j.steps(t+h)-j.steps(t)==h*j.rate(t)
            assert abs(j.first_time(j.steps(t+h))-DT[c.src]*(t+h))<1e-12
            units+=j.charge(c.n,t,h)
            assert j.charge(c.n,t,h)<=conservative(j,c.n,t,h)
            count+=h
        assert np.isclose(units,j.work(c.n,count),rtol=1e-12)
        assert count==c.horizon
    assert b.work(c.n,c.horizon)==95*48*c.horizon
    assert a.work(c.n,c.horizon)<b.work(c.n,c.horizon)


def test_disallowed():
    j=coupled()
    for bad in (dict(src="case1"),dict(main=None),
                dict(early=replace(j.early,guard=False)),
                dict(early=replace(j.early,folded=False)),
                dict(early=replace(j.early,k=j.k)),dict(tag="public"),
                dict(baseline=Trial("strip","visible",50,"cn"))):
        with pytest.raises(ValueError):
            replace(j,**bad)
    with pytest.raises(ValueError):
        tail_range(0,241)
    with pytest.raises(ValueError):
        Entrant("sdmm2","case1",baseline=Trial("sdmm2","sdmm2",64,"cn"))


def test_public_overlap():
    last=0
    for i in KEYS["extended"].ids():
        a,b=tail_range(i,241)
        assert a>last and b<SIZE
        assert a==HEADER+(500*i+60)*BYTES
        assert b+1==HEADER+(500*i+242)*BYTES
        assert b-a+1==182*BYTES
        last=b


def test_failure_rule():
    c=KEYS["extended"]
    a="strip"
    b="ngm6"
    costs={tag:dict.fromkeys(("device_s","wall_s","fft_units","full_charge","job_s"),v)
                                      for tag,v in ((a,1.),(b,2.))}
    f=np.zeros(c.count,bool)
    g=np.arange(c.count)<12
    score={a:dict(log_E=np.full(c.count,.1)),b:dict(log_E=np.where(g,np.nan,.2))}
    z=decision(c,a,b,costs,score,{a:f,b:g})
    assert z["meets_joint"] and z["common"]==27 and z["registered"]
    assert z["rescued"]==12 and 49.9<z["reduction_pct"]<50.1
    g[:]=True
    z=decision(c,a,b,costs,score,{a:f,b:g})
    assert not z["meets_joint"] and z["common"]==0 and z["candidate"] is None
    score[b]["log_E"][:]=.2
    g[:]=False
    assert not decision(c,a,b,costs,score,{a:f,b:g})["meets_joint"]
    g[:12]=True
    costs[a]["wall_s"]=2.1
    assert not decision(c,a,b,costs,score,{a:f,b:g})["meets_joint"]


def test_cut_and_recover(tmp_path):
    """Failure before the first pulse change and in the second block."""
    n=32
    x=np.array([fixture(n,k) for k in range(3)])
    c=replace(KEYS["extended"],n=n,horizon=11,burn=3,count=len(x))
    j=coupled()
    y=np.array([x]*(c.horizon+1))
    y[3:,1]=0.
    y[7:,2]=0.
    f=np.array([0,3*256,6*256+53])
    full=FullGrid(n,2)
    init=describe(x)
    times=[]
    for b,(t,size) in enumerate(c.blocks()):
        o=np.zeros((3,24))
        last=j.steps(t+size)
        o[:,4]=np.where(f,np.minimum(f,last),last)
        o[:,5]=np.where(f<=last,f,0)
        o[:,8]=1.
        a=y[t:t+size+1]
        state=block_summary(c,j,t,a,o,init[1],full)
        r=save_fields(tmp_path,b,j,a,state)
        check=state["checks"].max(axis=0)
        times.append(dict(**r,spectrum_check=check[0],moments_check=check[1],
                       peak_sample=check[2],hermitian=check[3]))
    records=[{k:str(x) if x is not None else "" for k,x in status(j,v,c.horizon).items()}
            for v in o]
    u,v,w=recovered(tmp_path,c,j,records,times,init)
    data=reduce_group(u,v,w,x,f==0,c)
    assert data["first"][0,0]<1e-12
    assert np.isnan(data["spectrum"][1:]).all() and np.isnan(data["moments"][1:]).all()
    np.testing.assert_allclose(data["spectrum"][0,0],init[0][0],rtol=1e-12,atol=1e-12)
    records[1]["failed_step"]="0"
    with pytest.raises(ValueError):
        recovered(tmp_path,c,j,records,times,init)


def test_seal_and_time_checks(tmp_path):
    c=KEYS["extended"]
    j=coupled()
    jobs={j.tag:j}
    spec=dict(empty="synthetic")
    ident=[dict(trajectory=i,input=str(i)) for i in c.ids()]
    code={"contract.py":digest(Path(__file__).with_name("contract.py"))}
    hdr=dict(config=spec,seed=SEED,step_duration=DT[c.src],ids=ident,code=code)
    (tmp_path/"run.json").write_text(json.dumps(hdr))
    steps=j.steps(c.horizon)
    save(tmp_path/"setup.csv",[dict(tag=j.tag,k=j.k,pulse=j.pulse,steps=steps,
          buffer_bytes=100,fft_units=j.work(c.n,c.horizon)*c.count,setup_s=.1)])
    save(tmp_path/"tracks.csv",[dict(tag=j.tag,**r,failed_step=0,steps_done=steps,
      failed_time=None,rescales=0,min_factor=1.,requests=0,max_correction=0.,peak=2.) for r in ident])
    times=[]
    for b,(t,h) in enumerate(c.blocks()):
        times.append(dict(tag=j.tag,slot=0,block=b,start=t,frames=h,k=j.rate(t),batch=c.count,
                 steps_done=j.steps(t+h),failed=0,fft_units=j.charge(c.n,t,h)*c.count,
                 full_charge=conservative(j,c.n,t,h)*c.count,dt=DT[c.src]/j.rate(t),
                 first=b,last=b+1,projects=0,wall_s=1.,device_s=.9,
                 transfer_s=.01 if t==j.pulse else 0.,
                 transfer_device_s=.005 if t==j.pulse else 0.))
    def seal():
        save(tmp_path/"times.csv",times)
        files=("run.json","times.csv","setup.csv","tracks.csv")
        info=dict(data={f:digest(tmp_path/f) for f in files})
        (tmp_path/"complete.json").write_text(json.dumps(info))
    seal()
    r=verify(tmp_path,c,jobs,spec)[2][j.tag]
    assert r["wall_s"]==len(times)
    times[0]["fft_units"]-=1
    seal()
    with pytest.raises(ArithmeticError):
        verify(tmp_path,c,jobs,spec)
    (tmp_path/"times.csv").write_text("tampered")
    with pytest.raises(ValueError):
        verify(tmp_path,c,jobs,spec)


def test_distinguish_missing_reference_from_solver_failure():
    c=KEYS["viscous"]
    scores={}
    fail={}
    costs={}
    for m,x in (("base",.3),("new",.2)):
        z=np.full(c.count,x)
        z[8]=np.nan
        y=np.zeros(c.count,bool)
        if m=="base":
            z[11]=np.nan
            y[11]=True
        scores[m]=dict(log_E=z)
        fail[m]=y
        costs[m]=dict.fromkeys(("device_s","wall_s","fft_units","full_charge","job_s"),1.)
    a=decision(c,"new","base",costs,scores,fail)
    assert a["common"]==18 and a["rescued"]==1 and not a["registered"]
    np.testing.assert_allclose([a["low95"],a["high95"]],[.1,.1])


def test_frontier_tie_and_clustered_failures(tmp_path):
    from tally import frontier,risks
    from contract import read
    c=KEYS["viscous"]
    empty=np.zeros(c.count,bool)
    g=np.arange(c.count)<5
    r=risks(c,empty,g)
    assert r["failure_low"]==0. and r["failure_high"]==.6
    cost={k:dict.fromkeys(("wall_s","device_s","fft_units"),v) for k,v in (("a",2.),("b",1.))}
    scores={k:{"log_E":np.ones(c.count)} for k in cost}
    frontier(c,tmp_path,cost,scores,cost,{k:empty for k in cost})
    a,b=read(tmp_path/"frontier.csv")
    assert not a["frontier"]=="True" and a["best_within"]==b["tag"] and b["frontier"]=="True"


def test_no_shared_finishers(tmp_path):
    from tally import compare_kf
    from contract import read
    c=KEYS["extended"]
    f=np.arange(c.count)%2==0
    jobs=dict(a=1,b=2)
    cfg=dict(primary="a",comparators=["b"],detail=[])
    scores={k:{"log_E":np.full(c.count,np.nan)} for k in jobs}
    costs={k:dict.fromkeys(("wall_s","device_s","fft_units","job_s"),1.) for k in jobs}
    compare_kf(tmp_path,c,jobs,cfg,costs,None,scores,dict(a=f,b=~f))
    assert read(tmp_path/"pairs.csv")==[] and len(read(tmp_path/"survival.csv"))==2
