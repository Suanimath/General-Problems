"""A synthetic full pipeline with failed forecasts, absent truth and archive tampering."""
from hashlib import sha256
import json
import numpy as np
import pytest
import score_extended as ex
import score_re as sc
from test_re import fake,write
from plan import digest,jobs,project
from metrics_long import describe


def scenario(tmp_path,monkeypatch,missing):
    c,out,cache=fake(tmp_path,monkeypatch)
    u=np.fft.rfft2(np.random.default_rng(12).normal(size=(5,20,32,32)),norm="forward")
    u[:,:,0,0]=0.
    w=project(u,32)
    extra={}
    for m,j in jobs(c).items():
        y=w.copy()
        if m!="fast":
            y[1:]*=1.05
        sp=np.array([describe(z)[0] for z in y])
        bad=([3,9] if m=="ngm6" else [0,9,19] if m=="visible" else [])
        sp[2:,bad]=np.nan
        for key,arr in (("first",y[1]),("shells",sp)):
            p=cache/(m+"-"+key+".npy")
            np.save(p,arr)
            extra[p.name]=digest(p)
    header=json.loads((out/"complete.json").read_text())
    write(out/"complete.json",dict(**header,supplemental=extra))
    sc.measured(out,c)
    sc.convert(out,c,None,cache)
    header,tracks=sc.check(out,c)
    orig=json.loads((out/"reference.json").read_text())["inputs"]
    ids={str(i):dict(seal=orig.get(f"{i:02d}-dns",sha256(str(i).encode()).hexdigest()),
                     verified=i!=missing,status="complete" if i!=missing else "aborted")
         for i in range(20)}
    if missing is not None:
        w[:,missing]=0.
    monkeypatch.setattr(ex,"references",lambda *args:(w,ids))
    monkeypatch.setattr(ex,"identity",lambda i,h:(None,None,ids[str(i)]))
    ex.convert(out,c,None,cache,header,tracks)
    return c,out,cache,header,tracks


@pytest.mark.parametrize("missing",[None,15])
def test_expanded(tmp_path,monkeypatch,missing):
    c,out,cache,header,tracks=scenario(tmp_path,monkeypatch,missing)
    obs,good=ex.open_summary(out,c,tracks)
    values,raw,means,pool=ex.outcomes(c,obs,good,tracks)
    pairs,blocks=ex.compare(values,good,tracks,choices=("fast",),metrics=("log_E","energy_abs"))
    assert len(raw)==340 and len(means)==34 and len(pool)>0
    assert len(pairs)==2*2*15 and len(blocks)==5*2*15
    for r in pairs:
        if r["base"]=="ngm6" and r["metric"]=="log_E":
            assert r["common"]==(18 if r["cohort"]=="all" else 16)-(missing is not None)
            assert r["wins"]==r["common"]
            assert r["gain"]==pytest.approx(2*np.log(1.05))
            assert r["low"]==pytest.approx(r["gain"])
            assert r["high"]==pytest.approx(r["gain"])
    if missing is not None:
        assert not good["dns"][15]
        assert not good["ngm6"][15]
        assert all(not r["success"] for r in raw if r["trajectory"]==15)
    (cache/"ngm6-shells.npy").write_bytes(b"inconsistent")
    with pytest.raises(ValueError):
        ex.convert(out,c,None,cache,header,tracks)
    (out/ex.REDUCED).write_bytes(b"damaged")
    with pytest.raises(ValueError):
        ex.open_summary(out,c,tracks)
