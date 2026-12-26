"""Immutable panel, analytic costs and compatibility gates for LC and EPD."""
from dataclasses import dataclass,asdict
from pathlib import Path
import os
import sys
import json
import numpy as np
from objects import HERE,PINS,DT,LAYERS,H,conv_macs
BASE=HERE.parent
LOCK=HERE/"locked"/"next50.json"
SEED=2026122712
SPECTRAL=("ladder","low_line","micro","flux","band","low_jh","low_ngm6")
sys.path.insert(0,str(BASE/"li50"))
import paired50
from paired50 import (C,inputs,rules,bind,physical,engines,common,grade,run_tail,blind,
                      step_count,digest,array_id,records)
from rules import Interpolation
from release import conservative


@dataclass(frozen=True)
class Network(Interpolation):
    family:str="native"

    def __post_init__(self):
        if self.tag not in PINS or self.k!=142.5 or self.pulse or self.src!="kf":
            raise ValueError("invalid time step or object")

    def charge(self,n,t,size):
        if self.tag=="lc":
            return super().charge(n,t,size)
        if n!=64 or t<0 or size<1 or t+size>C.horizon:
            raise ValueError("spectral work")
        # No FFT in the EPD stencil. Only initialize faces and extract the curl.
        return float((2*size+2*(t==0))*rules.PRICE)


def order(jobs,b):
    return [str(tag) for tag in np.random.default_rng(SEED+b).permutation(list(jobs))]


def plan(selected):
    jobs={k:Network(k) for k in PINS}
    jobs.update((k,selected[k]) for k in SPECTRAL)
    if any(v.tag!=k for k,v in jobs.items()) or len(jobs)!=9:
        raise ValueError("unexpected transfer")
    catalog={k:dict(sha=p.digest,step=DT,conv=LAYERS[k],step_mac=conv_macs(k),
                    mac_total=step_count(C.horizon)*C.count*conv_macs(k)) for k,p in PINS.items()}
    cfg=dict(group=asdict(C),primary="ladder",comparators=list(PINS),seed=SEED,detail=list(jobs),
             jobs=[asdict(j) for j in jobs.values()],architecture=catalog,
             learned_steps=step_count(C.horizon),precision=C.bits)
    return jobs,cfg


def required(write=False):
    selected,_=paired50.required(C)
    jobs,cfg=plan(selected)
    cfg.update(li50=digest(paired50.LOCK),solve=digest(HERE/"REGISTER.md"))
    data=json.dumps(cfg,indent=2,allow_nan=False)+"\n"
    if write:
        LOCK.parent.mkdir(exist_ok=True)
        if not LOCK.exists():
            with LOCK.open("x") as f:
                f.write(data)
    if LOCK.read_text()!=data:
        raise ValueError("altered roster")
    return jobs,cfg


def gate():
    dst=HERE/"validation"
    proof=json.loads((dst/"gpu32.json").read_text())
    ref=json.loads((dst/"cpu32.json").read_text())
    oracle=[json.loads((dst/f"oracle-{m}.json").read_text()) for m in ("host","device")]
    if oracle[0]["samples"]!=oracle[1]["samples"]:
        raise ValueError("different synthetic probes")
    for evidence,runtime in zip(oracle,("cpu","gpu"),strict=True):
        if (evidence["oracle"]!=digest(HERE/"independent"/"oracle.py") or
            evidence["backend"]["backend"]!=runtime):
            raise ValueError("oracle version")
        for key,r in evidence["observations"].items():
            if (not (len(r["relative"])==4 and max(r["relative"])<8.e-6 and
                     max(r["increment_relative"])<2.e-4) or
                r["ref"]!=oracle[0]["observations"][key]["ref"]):
                raise ArithmeticError("oracle disagreement")
        if set(evidence["observations"])!=set(PINS):
            raise ValueError("missing graph")
    if (proof["cpu"]!=digest(dst/"cpu32.json") or proof["batch"]!=C.count or
        proof["step"]!=DT or not proof["inputs"] or
        any(digest(HERE/k)!=h for k,h in proof["inputs"].items())):
        raise ValueError("invalid device proof")
    for key,p in PINS.items():
        ft=3 if key=="lc" else 0
        for g,host in ((proof["checks"][key],False),(ref[key],True)):
            if ((g["bits"],g["precision"],g["graph_mac"],g["conv"],g["fft"],g["ifft"],
                g["raw"],g["restart"],g["steps"])!=(32,"highest",conv_macs(key),LAYERS[key],
                     ft,ft,p.digest,True,285) or g["backend"]!=("cpu" if host else "gpu")):
                raise ValueError("backend configuration mismatch")
        test=proof["overhead"][key]
        if (not max(proof["checks"][key]["consistency"])<5.e-5 or
             not ref[key]["agreement"]<8.e-6 or len(test["rows"])!=6 or
             test["relative"]>5.e-5):
            raise ArithmeticError("preflight failed")
    paired50.approved()


def pins():
    gate()
    stamp=paired50.pins(C)
    paths=[LOCK]
    paths.extend(HERE/p for p in ("field.py","deploy.py","judge.py","REGISTER.md","native.py",
             "reporting.py","bindings.py","objects.py","manifest.json","calibrate.py",
             "validation/gpu32.json","validation/cpu32.json","parity.py","independent/oracle.py",
             "validation/oracle-host.json","validation/oracle-device.json","OVERHEAD.md"))
    stamp.update({os.path.relpath(f,paired50.MATCH):digest(f) for f in paths})
    return stamp


def extra(tag,v):
    is_ai=tag in PINS
    return dict(peak_is_bound=is_ai,max_speed_squared=v[11] if is_ai else None,
        roundoff=v[12] if is_ai else None,checked_steps=int(v[13]) if is_ai else None,
        nonfinite=int(v[14]) if is_ai else None,extra_batches=int(v[15]) if is_ai else 0)


def actual(j,t,n,extra):
    if (extra<0 or extra>j.steps(t+n)-j.steps(t) or extra and j.tag not in PINS):
        raise ValueError("invalid diagnostic batch count")
    return (j.charge(C.n,t,n)+2*extra*rules.PRICE)*C.count


if __name__=="__main__":
    jobs,_=required(write=True)
    print(digest(LOCK))
    for k,j in jobs.items():
        print(k,j.work(C.n,C.horizon),j.steps(C.horizon))
