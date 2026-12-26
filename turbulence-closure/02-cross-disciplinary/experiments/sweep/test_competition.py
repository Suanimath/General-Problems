"""Synthetic trajectories only. Ensure no late values are indexed by the forecast reader."""
import json
import numpy as np
import pytest
import competition as lib
import assess_sweep as m
from schedule import Trial,H,save,array_id,digest,read


def test_lengths():
    for c in lib.RESERVED:
        assert sum(n for _,n in c.blocks())==c.horizon
        assert c.blocks()[2][0]==6
        assert (c.horizon-c.burn)%2==0 and c.origin+c.horizon<500
        assert sorted(lib.order(c,{"a":0,"b":1},0))==["a","b"]
    assert lib.window("pressure").ids()==range(1,40)
    assert lib.window("late").origin+lib.window("late").burn==339


def test_only_one_frame():
    c=lib.window("late")
    ids=[]
    class Source:
        def __getitem__(self,i):
            ids.append(i)
            return {300:np.ones((256,256))}
    a,r=lib.initial(Source(),c)
    assert ids==list(c.ids()) and len(r)==c.count
    assert a.shape==c.shape()


def test_status():
    c=lib.window("pressure")
    j=Trial("j","fast",128,pulse=6)
    v=np.zeros(24)
    v[8]=.7
    v[4:6]=j.steps(6)+1
    v[7]=v[19]=1
    assert lib.status(j,v,8)["failed_time"]==pytest.approx((6+1/128)*H)
    with pytest.raises(ArithmeticError):
        lib.status(j,v,6)
    v[19]=0
    with pytest.raises(ArithmeticError):
        lib.status(j,v,8)


def test_rank():
    a,b=np.array([1.,2.,np.nan,np.nan,1.,1.]),np.array([2.,1.,3.,np.nan,np.nan,1.])
    r=m.ranking(a,b,np.isnan(a),np.isnan(b))
    assert (r["wins"],r["ties"],r["losses"],r["both_failed"])==(2,2,2,1)
    lo,hi=m.risk_interval(0,30)
    assert lo==0. and hi==pytest.approx(1.-.025**(1./30))
    assert m.risk_interval(30,30)[0]==pytest.approx(1.-hi)
    r=dict(wall_s=1.,job_s=2.,device_s=.9,fft_units=4)
    assert m.costs(r,r)["within"]
    assert not m.costs(r,{**r,"device_s":.8})["within"]
    assert not m.costs(r,{**r,"fft_units":3})["within"]


def test_clock_groups():
    arr=m.clock_plan(20,(2,))
    assert np.all(arr[:,:2]<2)
    assert np.all(arr[:,2:]>=2)
    assert arr.shape==(50000,20)


def test_group(tmp_path,monkeypatch):
    c=lib.Window("synthetic","test",0,4,0,9,1,32)
    monkeypatch.setattr(lib,"RESERVED",(c,))
    jobs={"new":Trial("new","fast",8,pulse=6),"base":Trial("base","ngm6",4,"cn")}
    cfg=dict(primary="new",comparators=["base"],detail=["new"])
    count=c.count
    root=tmp_path
    cache=tmp_path/"states"
    cache.mkdir()
    src=np.random.default_rng(444).normal(size=(count,10,64,64))
    w,ids=lib.initial(src,c)
    head=dict(ids=ids,config=cfg,step_duration=H,input=array_id(w),source="synthetic",
              seed=lib.SEED,code={})
    (root/"run.json").write_text(json.dumps(head))
    monkeypatch.setattr(m,"raw_source",lambda *_:(src,"synthetic"))
    full=lib.FullGrid(c.n,c.cells)
    _,base,_=lib.summarize_native(w,np.ones(count,bool),full)
    setup=[]
    times=[]
    out={}
    for name,j in jobs.items():
        setup.append(dict(tag=name,k=j.k,pulse=j.pulse,steps=j.steps(9),setup_s=.3,
                          buffer_bytes=1024,fft_units=j.work(32,9)*count))
        # One prediction fails after the switch in the last block.
        out[name]=np.stack([w*(1.-.03*i) for i in range(10)])
        if name=="base":
            out[name][8:,1]=0
    save(root/"setup.csv",setup)
    for b,(t,nf) in enumerate(c.blocks()):
        tracks=[]
        for slot,name in enumerate(lib.order(c,jobs,b)):
            j=jobs[name]
            y=out[name][t:t+nf+1]
            v=np.zeros((count,24))
            v[:,4]=j.steps(t+nf)
            v[:,8]=1.
            if name=="base" and t==6:
                v[1,4:6]=4*7+1
                z=y.copy()
                z[-1,1]=w[1]
                with pytest.raises(ArithmeticError):
                    lib.block_summary(c,j,t,z,v,base,full)
            for i in range(count):
                tracks.append(dict(tag=name,**ids[i],**lib.status(j,v[i],t+nf)))
            d=lib.block_summary(c,j,t,y,v,base,full)
            ch=d["checks"].max(axis=0)
            info=lib.save_fields(cache,b,j,y,d)
            extra=.002 if j.pulse==t and t else 0.
            times.append(dict(tag=name,block=b,slot=slot,start=t,frames=nf,k=j.rate(t),
                dt=H/j.rate(t),batch=count,steps_done=j.steps(t+nf),device_s=.2,wall_s=.3,
                transfer_s=extra,transfer_device_s=.5*extra,
                fft_units=j.fft(32)*j.rate(t)*nf*count,failed=int((v[:,5]>0).sum()),projects=0,
                spectrum_check=ch[0],moments_check=ch[1],peak_sample=ch[2],hermitian=ch[3],**info))
        save(root/"tracks.csv",tracks)
        save(root/"times.csv",times)
    files=("run.json","setup.csv","times.csv","tracks.csv")
    seal={"data":{f:digest(root/f) for f in files}}
    (root/"complete.json").write_text(json.dumps(seal))
    header,records,resources,t=m.verify_ledger(root,c,jobs,cfg)
    m.pack(c,root,cache,root,jobs,header,records,t)
    scores,failed=m.summarize(c,root,jobs,records,resources)
    m.comparisons(root,c,jobs,cfg,resources,t,scores,failed)
    r=read(root/"survival.csv")[0]
    assert int(r["common"])==3 and int(r["rescued"])==1
    assert np.isnan(scores["base"]["d_E"][1])
    assert np.all(scores["new"]["log_E"]>0.)
    from metrics_long import reduce_window
    with np.load(root/"statistics.npz") as z:
        for k,v in out.items():
            s,t,h=reduce_window(v,c.burn,~failed[k])
            np.testing.assert_allclose(z[k+"_spectrum"][:,0],s,equal_nan=True)
            np.testing.assert_allclose(z[k+"_moments"],t,equal_nan=True)
            np.testing.assert_allclose(z[k+"_history"],h,equal_nan=True)
    save(root/"times.csv",times[::-1])
    with pytest.raises(ValueError):
        m.verify_ledger(root,c,jobs,cfg)
