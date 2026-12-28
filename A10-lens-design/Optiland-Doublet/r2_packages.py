"""Constrained comparison against the frozen round-one tracks."""
from pathlib import Path
import json,csv,math


def read(name):
    q=json.loads(Path("models/"+name+".report.json").read_text())
    v=json.loads(Path("runs/independent_"+name+".json").read_text())
    assert q["official"] and q["eligible"] and not q["violations"]
    assert abs(q["score"]-v["independent_score"])<1.e-9
    return q


def evaluate():
    data=[]
    for length in (120,130,140,150,180,200):
        orig="r2ref%d"%length
        new=("r2half"if length<=150 else"r2fit")+str(length)
        before=read(orig)
        after=read(new)
        assert Path("models/"+orig+".json").read_bytes()==Path("models/track%d.json"%length).read_bytes()
        for trial in (before,after):
            assert trial["geometry"]["total_track_mm"]<=length-.00199
            assert trial["geometry"]["bfd_mm"]>=60.00999
            assert abs(trial["paraxial"]["efl_mm"]-100.)<=.990001
            assert abs(trial["paraxial"]["entrance_pupil_diameter_mm"]-12.5)<1.e-9
        gain=100.*(1.-after["score"]/before["score"])
        assert gain>0.
        fields=[u["rms_mm"]*1.e3 for u in after["field_metrics"]]
        print(length,before["score"],after["score"],round(gain,4),fields)
        data.append(dict(ttl_limit_mm=length,old=orig,new=new,old_score=before["score"],new_score=after["score"],
                  reduction_pct=gain,old_rms_um=20.*math.sqrt(before["score"]),
                  new_rms_um=20.*math.sqrt(after["score"]),new_0_um=fields[0],new_15_um=fields[1],new_30_um=fields[2],
                  old_TTL_mm=before['geometry']['total_track_mm'],new_TTL_mm=after['geometry']['total_track_mm']))
    with Path("runs/r2_packages.csv").open("w")as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader();w.writerows(data)


if __name__=="__main__":evaluate()
