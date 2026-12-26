"""Synthetic fixtures only. No download, GPU, author data or native extension required."""
from dataclasses import replace
import numpy as np
import pytest
import cohort
from cohort import C, common, OrderedStream, check_duplicates, load_frames, array_id
from study import certify
from panel import ORIGINS,HORIZON,choose,loss,diagnostics_for,options,family,rank


def records(count):
    return [dict(trajectory=i,raw=str(i),input=f"x{i}") for i in range(count)]


def test_overlapping_sources():
    a=records(4)
    assert check_duplicates(a,[])==[]
    b=records(2)
    b[1]["raw"]="another"
    assert check_duplicates(b,[("old",a)])==[
        dict(trajectory=0,field="raw",other="old",index=0),
        dict(trajectory=0,field="input",other="old",index=0),
        dict(trajectory=1,field="input",other="old",index=1)]
    b[1]["raw"]="0"
    assert check_duplicates(b,[])==[dict(trajectory=1,field="raw",other="reserve",index=0)]


def test_stream_termination():
    end=[]
    def stream():
        yield 0,3
        yield 1,4
        end.append(1)
    c=replace(C,count=2)
    h=OrderedStream(stream())
    with pytest.raises(IndexError):
        h[1]
    assert h[0]==3 and h[1]==4 and not end
    h.finish(c)
    assert end
    with pytest.raises(ValueError):
        OrderedStream(stream()).finish(c)
    h=OrderedStream([(0,1),(1,2),(2,3)])
    assert h[0]==1 and h[1]==2
    with pytest.raises(ValueError):
        h.finish(c)


def test_new_group():
    assert len(C.blocks())==101
    assert C.blocks()[:2]==[(0,3),(3,3)]
    assert sum(f for t,f in C.blocks())==499
    for b in (0,10,35,75,100):
        tags = ['foo','test1','random','repeat']
        assert common.order(C,tags,b)==list(np.random.default_rng(2026125611+b).permutation(tags))


def test_load_initial_only():
    data=np.random.default_rng(7).standard_normal((2,4,256,256),dtype=np.float32)
    c=replace(C,count=2,horizon=3)
    info=dict(initial_sha256=[array_id(x[0]) for x in data])
    saved=load_frames(enumerate(data),info,c)
    data[:,1:]=np.nan
    np.testing.assert_array_equal(saved,load_frames(enumerate(data),info,c))
    with pytest.raises(ValueError):
        load_frames(enumerate(data[::-1]),info,c)
    with pytest.raises(ValueError):
        load_frames(enumerate(data[:1]),info,c)


def test_input_identity(tmp_path,monkeypatch):
    plan=tmp_path/"plan.json"
    cohort.write_j(plan,{"name":"synthetic"})
    monkeypatch.setattr(cohort,"LOCK",plan)
    w=np.zeros((C.count,64,33),dtype=np.complex128)
    w[:,1,2]=1.+.4j
    items=[dict(trajectory=i,raw="0"*64,input=array_id(v)) for i,v in enumerate(w)]
    p=tmp_path/"input.npy"
    np.save(p,w)
    cohort.write_j(tmp_path/"starts.json",dict(ids=items,input=array_id(w),source="1"*64,
                                                plan=cohort.digest(plan)))
    assert np.array_equal(w,cohort.launch_fields(tmp_path,C)[0])
    w[2,1,2]*=2
    np.save(p,w)
    with pytest.raises(ValueError):
        cohort.launch_fields(tmp_path,C)
    plan.write_text("changed")
    with pytest.raises(ValueError):
        cohort.launch_fields(tmp_path,C)


def test_registration():
    base=dict(base="ngm6",within=True,common=3,low975=.02,candidate_failed=0,
              base_failed=27,exact_two_sided=.0001)
    for name in ("ngm6","jh"):
        r=certify(dict(base,base=name))
        assert r["registered"] and r["meets_joint"]
    for patch in (dict(common=0,low975=None),dict(low975=0.),dict(within=False),
                  dict(base="alternate"),dict(candidate_failed=1),
                  dict(exact_two_sided=.025),dict(base_failed=0)):
        assert not certify({**base,**patch})["meets_joint"]


def test_registry_paths():
    from proposals import proposed,asdict
    for opt in (dict(layer=None,ijh=None,safe=None,rapid=None),
                dict(layer="layer112_185_150",ijh="ijh160_150",safe="safe200",rapid="rapid135")):
        jobs=proposed(opt)
        assert len(jobs)==51 and list(jobs)[:2]==["ngm6","jh"]
        assert jobs["lean"].main.guard and not jobs["lean_free"].main.guard
        assert jobs["lean"].k==jobs["jh_tuned_twin_clock"].k
        assert jobs["jh_tuned_twin_clock"].main.A==jobs["tuned_clock_jh"].main.A
        for j in jobs.values():
            assert common.restore_spec(asdict(j))==j
            assert sum(j.charge(64,t,n) for t,n in C.blocks())==pytest.approx(j.work(64,499))


def test_panel_criterion():
    r=[dict(origin=o,drop_pool=.1,log_E=.2,d_E=.04,d_Z=.06) for o in ORIGINS]
    assert loss(r)==pytest.approx(.14)
    r[2]["drop_pool"]=.2
    assert loss(r)==pytest.approx(.17)
    with pytest.raises(ValueError):
        loss(r[:-1])
    def values(tag,n,score,ok=True):
        return dict(category="layer",eligible=ok,units=n,criterion=score,tag=tag)
    q=choose([values("x",10,.1),values("y",8,.101),values("z",7,.103),values("w",1,.08,False)])
    assert q==dict(layer="y",ijh=None,safe=None,rapid=None)


def test_tournament(tmp_path):
    s=[]
    w=[]
    for i,j in enumerate(options().values()):
        s.append(dict(tag=j.tag,failed=0,requests=int(i%3==1),wall_s=33,device_s=32,
                      units=j.work(C.n,HORIZON)))
        for t in ORIGINS:
            w.append(dict(tag=j.tag,origin=t,log_E=.065,d_E=.08,d_Z=.05,first_field=.31,
                         drop_pool=.038))
    common.save(tmp_path/"batches.csv",s)
    common.save(tmp_path/"windows.csv",w)
    a=rank(tmp_path)
    assert len(a)==len(s)==57
    choices=choose(a)
    for g,t in choices.items():
        assert family(t)==g
        if g=="layer":
            assert options()[t].k==112
    common.save(tmp_path/"windows.csv",w[:-1])
    with pytest.raises(ValueError):
        rank(tmp_path)


def test_panel_diagnostics():
    rng=np.random.default_rng(4)
    x=rng.normal(size=(len(ORIGINS),C.n,C.n))
    a=np.fft.rfft2(x,norm="forward")
    a[:,0,0]=0.
    a[:,C.n//2]=0.
    a[:,:,C.n//2]=0.
    ref=np.broadcast_to(a,(HORIZON+1,*a.shape))
    mask=np.zeros((len(a),24))
    rows,m=diagnostics_for(ref,ref,mask)
    assert len(rows)==8 and loss(rows)==0. and m["pooled"]==0.
    mask[0,5]=1
    r,_=diagnostics_for(ref,ref,mask)
    assert len(r)==7 and r[0]["origin"]==40
    mask[:,5]=1
    assert diagnostics_for(ref,ref,mask)==([],{})
