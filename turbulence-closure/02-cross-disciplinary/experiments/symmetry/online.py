"""Compare equivariance repairs using only the precomputed reference for scoring."""
import argparse
from math import log
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from phase_grid import align,unit,phase,HERE
from ring import DynamicRing
from solver import Grid,Stepper,LES
from fastfft import RealFFTs
from run import save_rows
from holdout import (array_hash,fail_reason,load,input_frame,EXPECTED,sha,score,
                     average_error,measure)

NAMES=("band","aligned","twice")
HOLD=HERE.parent/"rollout"/"holdout"
CACHE=HERE.parent/"rollout"/"tmp"/"holdout"
DT=.0005
STEPS=500


class Repair(DynamicRing):
    def __init__(self,g,method):
        super().__init__(g,regularized=True)
        if g.backend!="fftw" or method not in NAMES:
            raise ValueError(method)
        self.method=method
        self.min_taper=1.
        if method=="twice":
            # This plan is used only by Ring.extension(). The separately
            # instantiated Jacobian plans in self.pe.fft keep their old size.
            self.fft=RealFFTs(2*g.n,2)

    def extension(self,w):
        if self.method!="aligned":
            return super().extension(w)
        a,b=align(w)
        self.min_taper=min(b,self.min_taper)
        y=super().extension(w*unit(len(w),a).conj())
        return b*unit(len(y),a)*y


def stepper(g,method):
    s=Stepper(g,"band",DT,"E1")
    s.op.ring=Repair(g,method)
    return s


def evolve(w,name):
    g=Grid(LES,backend="fftw")
    solver=stepper(g,name)
    ring=solver.op.ring
    solver.op(w)
    ring.steps=ring.triggers=ring.caps=0
    ring.max_excess=0.
    cpu=wall=0.
    first=measure(g,w,DT,0.,0)
    fields=[w]
    for j in range(1,STEPS+1):
        t,c=perf_counter(),process_time()
        w=solver.advance(w)[0]
        cpu+=process_time()-c
        wall+=perf_counter()-t
        failure=fail_reason(w,first)
        if failure:
            break
        if j%100==0:
            fields.append(w)
            row=measure(g,w,DT,j*DT,j)
            failure=fail_reason(w,first,row)
            if failure:
                break
    units=lambda q:(q/192)**2*log(q)/log(192)
    return fields,dict(status=failure or "complete",attempted=j,min_taper=ring.min_taper,
                       max_excess=ring.max_excess,active=ring.triggers,capped=ring.caps,
                       cpu_s=cpu,wall_s=wall,ffts=5+10*units(200)+4*units(256 if name=="twice" else 200))


def audit_reference(j,w0,root,cache):
    folder=root/f"frame_{j:02d}"
    manifest=load(folder/"complete.json")
    meta=load(folder/"dns.json")
    if (manifest["id"]!=meta["id"] or meta["status"]!="complete" or
            sha(folder/"dns.json")!=manifest["files"]["dns.json"]):
        raise ValueError("missing or inconsistent reference")
    truth=np.load(cache/(meta["id"]+".npy"),allow_pickle=False)
    if (array_hash(truth)!=meta["field_stack_id"] or not np.array_equal(truth[0],w0)
            or len(truth)!=6):
        raise ValueError("wrong field or time")
    short=load(folder/"band_main.json")
    if sha(folder/"band_main.json")!=manifest["files"]["band_main.json"]:
        raise ValueError("bad original band record")
    return truth,short


def compare(j,w0,root=HOLD,cache=CACHE):
    g=Grid(LES)
    order=NAMES[j%3:]+NAMES[:j%3]
    predictions={m:evolve(w0,m) for m in order}
    if not j:
        p=phase(LES,(0,8))
        shifted={m:evolve(w0*p,m) for m in order}
    truth,short=audit_reference(j,w0,root,cache)
    records=[]
    for name in NAMES:
        fields,stats=predictions[name]
        report=dict(frame=j,method=name,start=array_hash(w0),**stats,mean_E=None,mean_Z=None,
                    velocity=None,vorticity=None,cc=None,last_hash="",shifted_status="",shifted_rel=None)
        if stats["status"]=="complete":
            terminal=score(g,fields[-1],truth[-1])
            report.update(**average_error(g,fields,truth),last_hash=array_hash(fields[-1]),
                          **{k:terminal[k] for k in ("velocity","vorticity","cc")})
            if name=="band":
                for key in ("mean_E","mean_Z"):
                    if abs(short[key]-report[key])>2.e-12:
                        raise ValueError((key,"changed reference result"))
            if not j:
                ss,ms=shifted[name]
                report["shifted_status"]=ms["status"]
                if ms["status"]=="complete":
                    report["shifted_rel"]=score(g,ss[-1],fields[-1]*p)["vorticity"]
                    if name!="band" and report["shifted_rel"]>1.e-9:
                        raise ArithmeticError((name,"equivariance failure",report["shifted_rel"]))
        records.append(report)
    return records


def main():
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path,help="Path to Case1-test.mat")
    p.add_argument("out",type=Path)
    p.add_argument("--holdout",type=Path,default=HOLD)
    p.add_argument("--cache",type=Path,default=CACHE)
    p.add_argument("--frames",type=int,nargs="+",default=list(range(20)))
    opt=p.parse_args()
    if sha(opt.file)!=EXPECTED:
        raise ValueError("wrong input file")
    opt.out.mkdir(parents=True,exist_ok=True)
    g=Grid(LES)
    for j in opt.frames:
        raw,meta=input_frame(opt.file,j)
        print("frame",j,flush=True)
        records=compare(j,g.project(raw),opt.holdout,opt.cache)
        save_rows(opt.out/f"online{j:02d}.csv",records)


if __name__=="__main__":
    main()
