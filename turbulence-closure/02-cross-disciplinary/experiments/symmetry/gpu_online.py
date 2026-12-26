"""Continue the two symmetry repairs on the validated Case 1 GPU solver."""
import argparse
import csv
import json
import sys
from math import log
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from online import (HERE,DT,STEPS,CACHE,HOLD,EXPECTED,LES,Grid,input_frame,
                    audit_reference,average_error,score,measure,fail_reason,
                    array_hash,sha,save_rows)
from phase_grid import axes,phase
sys.path.insert(0,str(HERE.parent/"gpu"))
import cuda_solver as gs


class Fix(gs.Band):
    def __init__(self,source,name):
        super().__init__(source)
        self.min_taper=self.iq.new_ones(())
        self.name=name
        if name=="twice":
            self.pad=2*self.n   # only the nonpolynomial generating gate
        elif name=="aligned":
            self.xy=[(gs.device(x).double(),gs.device(y).double())
                     for x,y in (axes(self.n),axes(self.ext))]
        else:
            raise ValueError(name)

    def extension(self,v):
        if self.name=="twice":
            return super().extension(v)
        # First Fourier moments of the square of the real, deconvolved v.
        c=v.conj()
        u=(v[:,1:]*c[:,:-1]).sum()*2
        links=(v[1:]*c[:-1]).sum(dim=0)+v[0]*c[-1]
        t=links[1:].sum()*2+links[0]
        den=gs.positive_denominator((v.abs().square()*self.weights).sum())
        r=(4096*torch.stack((u.abs(),t.abs()))/den).clamp_max(1.)
        taper=(r*(2.-r)).prod()
        self.min_taper.copy_(torch.minimum(self.min_taper,taper))
        a,b=u.angle(),t.angle()
        def phase(i):
            x,y=self.xy[i]
            return torch.exp(1j*a*x)[None,:]*torch.exp(1j*b*y)[:,None]
        z=super().extension(v*phase(0).conj())
        return taper*phase(1)*z


def evolve(w,name):
    g=Grid(LES)
    with patch.object(gs,"Band",lambda source:Fix(source,name)):
        st=gs.CudaStepper(g,"band",DT,w,True)
    st.band.min_taper.fill_(1.)
    stream=torch.cuda.current_stream()
    first=measure(g,w,DT,0.,0)
    data=[w]
    elapsed=device_s=0.
    stream.synchronize()
    for j in range(100,STEPS+1,100):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start=perf_counter()
        a.record()
        for t in range(j-99,j+1):
            st.advance(first=t==1)
        b.record()
        b.synchronize()
        elapsed+=perf_counter()-start
        device_s+=a.elapsed_time(b)/1000
        if int(st.failed):
            failure="spectral peak exceeded 1e4 or became non-finite"
            break
        v=st.w.cpu().numpy()
        data.append(v)
        failure=fail_reason(v,first,measure(g,v,DT,j*DT,j))
        if failure:
            break
    active,capped,excess=st.band.stats.tolist()
    unit=lambda m:(m/192)**2*log(m)/log(192)
    return data,dict(backend="cuda-graph",status=failure or "complete",
                     attempted=int(st.failed) or j,min_taper=float(st.band.min_taper),
                     max_excess=excess,active=int(active),capped=int(capped),
                     cpu_s=None,gpu_s=device_s,wall_s=elapsed,
                     ffts=5+10*unit(200)+4*unit(256 if name=="twice" else 200))


def compare(j,w,root,cache,verify=False):
    g=Grid(LES)
    names=("aligned","twice") if j%2==0 else ("twice","aligned")
    predictions={m:evolve(w,m) for m in names}
    if verify:
        p=phase(LES,(0,8))
        others={m:evolve(w*p,m) for m in names}
    truth,base=audit_reference(j,w,root,cache)
    def record(name,status):
        return dict(frame=j,method=name,start=array_hash(w),**status,
                    mean_E=None,mean_Z=None,velocity=None,vorticity=None,cc=None,
                    last_hash="",shifted_status="",shifted_rel=None)
    band=record("band",dict(backend=base.get("backend","cpu-fftw"),status=base["status"],
                     attempted=base["attempted"],min_taper=1.,max_excess=base["excess"],
                     active=base["triggers"],capped=base["capped"],cpu_s=base.get("cpu_s"),
                     gpu_s=base.get("gpu_s"),wall_s=base["wall_s"],
                     ffts=base["nominal_fft192"]/STEPS))
    keys=("velocity","vorticity","cc")
    if base["status"]=="complete":
        last=base["trace"][-1]
        band.update(mean_E=base["mean_E"],mean_Z=base["mean_Z"],last_hash=last["field_id"],
                    **{k:last["error"][k] for k in keys})
    rows=[band]
    for name in ("aligned","twice"):
        pred,meta=predictions[name]
        row=record(name,meta)
        if meta["status"]=="complete":
            term=score(g,pred[-1],truth[-1])
            row.update(**average_error(g,pred,truth),last_hash=array_hash(pred[-1]),
                       **{k:term[k] for k in keys})
            if verify:
                other,stats=others[name]
                row["shifted_status"]=stats["status"]
                row["shifted_rel"]=score(g,other[-1],pred[-1]*p)["vorticity"]
                if stats["status"]!="complete" or row["shifted_rel"]>1.e-9:
                    raise ArithmeticError("loss of translation equivariance")
        rows.append(row)
    return rows



def main(file,out,frames,check,holdout,cache):
    if sha(file)!=EXPECTED:
        raise ValueError("bad Case1 source")
    sources={p.name:sha(p) for p in (Path(__file__),Path(gs.__file__),HERE/"online.py",
                                      HERE/"phase_grid.py")}
    gate=out/"cuda_validation.json"
    if check:
        frames=[0]
    elif not frames or json.loads(gate.read_text())["sources"]!=sources:
        raise ValueError("need a successful archived CPU cross-check before continuing")
    for j in frames:
        dest=out/f"online{j:02d}.csv"
        if dest.exists() and not check:
            raise FileExistsError(dest)
        raw,_=input_frame(file,j)
        w=Grid(LES).project(raw)
        rows=compare(j,w,holdout,cache,check)
        if check:
            with dest.open() as f:
                prev=list(csv.DictReader(f))
            diffs={}
            for a,b in zip(prev,rows,strict=True):
                if a["start"]!=b["start"] or a["method"]!=b["method"] or b["status"]!="complete":
                    raise ValueError("wrong validation inputs or method status")
                if a["method"]=="band":
                    continue   # the existing baseline was read from the main archive
                d={k:abs(float(a[k])-float(b[k])) for k in
                   ("mean_E","mean_Z","velocity","vorticity","cc","min_taper","shifted_rel")}
                if max(d.values())>1.e-10:
                    raise ArithmeticError(d)
                diffs[a["method"]]=d
            meta=dict(sources=sources,hardware=torch.cuda.get_device_name(),torch=torch.__version__,
                      cuda=torch.version.cuda,frame=0,steps=STEPS,maximum=max(max(d.values())
                       for d in diffs.values()),differences=diffs,measurements=rows[1:])
            gate.write_text(json.dumps(meta,indent=2)+"\n")
            print("checked",meta["maximum"])
        else:
            save_rows(dest,rows)
            print("frame",j,[(r["method"],r["status"],r["gpu_s"]) for r in rows],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--frames",nargs="+",type=int,choices=range(20))
    p.add_argument("--check",action="store_true")
    p.add_argument("--holdout",type=Path,default=HOLD)
    p.add_argument("--cache",type=Path,default=CACHE)
    with torch.cuda.stream(torch.cuda.Stream()),torch.no_grad():
        main(**vars(p.parse_args()))

