"""Small synthetic checks of archive validation. No long integrations."""
import json
import numpy as np
import pytest
from simulate import fail_reason,STEPS,DT,GAP,sha
from summarize_long import SPAN,trapezoid,spectra_check,error,trajectory,FIELDS


def test_window():
    times=np.arange(0,STEPS+1,GAP)*DT
    assert times[-SPAN]==25 and times[-1]==50
    assert trapezoid(times[-SPAN:])==37.5
    assert np.isclose(trapezoid(np.eye(SPAN)[:,0]),.005)
    assert np.allclose(trapezoid(np.column_stack([times,times*2])[-SPAN:]),[37.5,75.])
    with pytest.raises(ValueError):
        trapezoid(times[-SPAN+1:])


def test_distance_band():
    ref=np.ones((2,92))
    a=ref.copy()
    a[:,65:]=a[:,0:1]=1000
    assert error(a,ref)==dict(distance_E=0.,distance_Z=0.)
    a[0,64]=9
    a[1,1]=5
    assert error(a,ref)==dict(distance_E=1.,distance_Z=.5)


def test_tail():
    a=np.zeros((1,2,92))
    a[:,:,32:34]=[3,1]
    f=[dict(energy=4.,enstrophy=4.,e_hi=.25,z_hi=.25)]
    spectra_check(a,f)
    f[0]["e_hi"]=.2
    with pytest.raises(ArithmeticError):
        spectra_check(a,f)
    a[0,1,0]=np.nan
    with pytest.raises(ValueError):
        spectra_check(a,f)


def test_stop():
    start=dict(filtered=dict(energy=.5,enstrophy=6.))
    assert not fail_reason(np.array([1.e4]),start,start)
    assert fail_reason(np.array([10001]),start)
    assert fail_reason(np.array([np.nan]),start)
    assert fail_reason(np.array([1.]),start,dict(filtered=dict(energy=49.,enstrophy=601.)))


def test_partial_failure_is_recorded(tmp_path):
    f={k:0. for k in FIELDS}
    f.update(energy=1.,enstrophy=1.)
    spectra=np.zeros((1,2,92))
    spectra[:,:,1]=1.
    path=tmp_path/"00-band"
    np.savez(path.with_suffix(".npz"),spectra=spectra)
    info=dict(frame=0,method="band",dt=DT,steps=STEPS,gap=GAP,status="overflow",attempted=42,
              max_good_peak=6.,cpu_s=1.,wall_s=2.,job_s=2.,spectra_sha256=sha(path.with_suffix(".npz")),
              trace=[dict(t=0.,step=0,filtered=f,field_id="same")])
    path.with_suffix(".json").write_text(json.dumps(info))
    ref=tmp_path/"frame_00"
    ref.mkdir()
    (ref/"band_main.json").write_text('{"status":"complete"}')
    fields=[dict(field_id="same")]
    row,x,y=trajectory(path,0,"band",fields,tmp_path)
    assert row["status"]=="overflow" and len(x)==len(y)==1
    assert row["hash_match_at_500"] is None
    info["status"]="complete"
    path.with_suffix(".json").write_text(json.dumps(info))
    with pytest.raises(ValueError):
        trajectory(path,0,"band",fields,tmp_path)
    info["spectra_sha256"]="corrupt"
    path.with_suffix(".json").write_text(json.dumps(info))
    with pytest.raises(ValueError):
        trajectory(path,0,"band",fields,tmp_path)
