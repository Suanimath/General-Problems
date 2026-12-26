"""Input contract, observables and restart-safe archives for the GPU DNS."""
import hashlib
import json
from pathlib import Path
import platform
import sys

import cupy as cp
import h5py
import numpy as np
import scipy

from engine import DT, N, M, GROUP, NEVER, SHAPE, fft_version, peak

HERE = Path(__file__).resolve().parent
ROLLOUT = HERE.parent/"rollout"
ARCHIVE = ROLLOUT/"holdout"
DATA = HERE/"data"
sys.path.insert(0,str(ROLLOUT))
from holdout import (EXPECTED, array_hash, atomic, encode, input_frame, load, publish, sha)
from run import diagnostics, budget, shells
from solver import Grid, LES, truncate

FILES = ("PLAN.md","engine.py","dns.cu","records.py","run50.py",
         "../rollout/holdout.py","../rollout/solver.py","../rollout/run.py")
FIELD_TOL = 1e-10
SHELL_TOL = 1e-11
DEFECT_TOL = 1e-9
STEPS = 400000
GAP = 2000
CHECKPOINT = 20000
FRAMES = (0,9,19)
ENV = {"dt":DT,"n":N,"m":M,"group":GROUP,"nu":1/20000,"drag":.1,"les":LES}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signature():
    device = cp.cuda.runtime.getDeviceProperties(0)
    return dict(protocol="faac7e4", parameters=ENV, precision="complex128/float64",
                file_sha256=EXPECTED,sources={k:sha(HERE/k) for k in FILES},
                device=device["name"].decode(), cc=[device["major"],device["minor"]],
                cupy=cp.__version__,cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
                cuda_driver=cp.cuda.runtime.driverGetVersion(),cufft=fft_version(),
                python=platform.python_version(),numpy=np.__version__,
                scipy=scipy.__version__,h5py=h5py.__version__)


def provenance(path, frame, version, validation):
    require(frame in FRAMES, "unexpected start")
    folder = ARCHIVE/f"frame_{frame:02d}"
    done = load(folder/"complete.json")
    for key in ("input.json","dns.json"):
        require(sha(folder/key)==done["files"][key],"changed short archive")
    inp, old = load(folder/"input.json"), load(folder/"dns.json")
    require(done["id"]==old["id"]==inp["id"] and inp["setup"]["file_sha256"]==EXPECTED
            and inp["setup"]["protocol"]=="faac7e4","different short protocol")
    require(old["n"]==N and old["dt"]==DT and old["status"]=="complete"
            and [t["step"] for t in old["trace"]]==list(range(0,2001,400)),
            "unavailable short reference")
    for key in ("solver.py","holdout.py","run.py"):
        require(inp["setup"]["sources"][key]==version["sources"]["../rollout/"+key],
                "reader or measurement definitions changed")
    raw, info = input_frame(path,frame)
    require(info["raw_sha256"]==inp["info"]["raw_sha256"] and info["frame"]==frame,
            "different raw input")
    initial = Grid(LES).project(raw)
    original = ROLLOUT/"tmp"/"holdout"/(done["id"]+".npy")
    if original.exists():
        fields = np.load(original,allow_pickle=False)
        require(array_hash(fields)==done["reference_id"]==old["field_stack_id"]
                and fields.shape==(6,128,65),"short reference cache mismatch")
        require(all(array_hash(v)==r["field_id"] for v,r in zip(fields,old["trace"],strict=True)),
                "changed cached field")
        require(np.array_equal(fields[0],initial),"different initial projection")
    else:
        # The original six arrays may be absent on a new machine. Validation
        # needs them, but a previously validated long run still checks spectra.
        require(not validation, "validation needs the archived six filtered fields")
        fields = None
    require(array_hash(initial)==inp["w0_id"] and array_hash(raw)==inp["info"]["spectrum_sha256"],
            "different initial Fourier representation")
    meta = dict(frame=frame,signature=version,info=info,
                original_id=done["id"],original_dns_sha256=done["files"]["dns.json"],
                original_device=inp["setup"].get("backend","cpu"),
                original_reference_id=done["reference_id"],initial_field_id=inp["w0_id"],
                mode="validation" if validation else "long",
                steps=2000 if validation else STEPS,gap=400 if validation else GAP)
    meta["id"] = hashlib.sha256(encode(meta).encode()).hexdigest()
    return raw,meta,old["trace"],fields


class Observe:
    """Only called at sample times; all time stepping stays on the GPU."""
    def __init__(self, old, fields):
        self.dns = Grid(N,filtered=False)
        self.les = Grid(LES)
        self.old = {row["step"]:(row,None if fields is None else fields[i])
                    for i,row in enumerate(old)}
        self.high = np.maximum(self.dns.x,np.abs(self.dns.y))>=.75*(N//2)

    def sample(self, step, w, monitor, history=None, previous=None, older=None):
        g = self.dns
        require(w.shape==SHAPE and w.dtype==np.complex128 and np.isfinite(w).all()
                and w[0,0]==0 and not w[g.h].any() and not w[:,g.h].any(),
                "invalid field support or precision")
        raw = truncate(w,LES)
        filtered = raw*self.les.g
        condition = diagnostics(self.les,filtered,DT)[0]
        unfiltered = diagnostics(self.les,raw,DT)[0]
        native = diagnostics(g,w,DT)[0]
        native["outer_Z_fraction"] = .5*np.sum(g.sqweights*np.abs(w)**2*self.high)/native["enstrophy"]
        item = dict(step=step,t=DT*step,field_id=array_hash(filtered),visible_id=array_hash(raw),
                    native_id=array_hash(w),native=native,filtered=condition,visible=unfiltered,
                    max_spectral_peak=peak(monitor),budget=None)
        spec = [np.stack(shells(self.les,v)) for v in (filtered,raw)]
        spec.append(np.stack(shells(g,w)))
        if step:
            nonlinear = 1.5*history-.5*older
            item["budget"] = budget(g,previous,(w,nonlinear,history,None),DT)
        if step in self.old:
            oracle, field = self.old[step]
            err = max(abs(s-oracle["shell"][key+str(j)])
                      for key,line in zip(("E","Z"),spec[0]) for j,s in enumerate(line))
            diff = None
            if field is not None:
                diff = np.sqrt(self.les.dot(filtered-field,filtered-field)/self.les.dot(field,field))
                require(diff<FIELD_TOL, f"field disagreement at {step} = {diff}")
            require(err<SHELL_TOL, f"shell disagreement at {step} = {err}")
            item["short_comparison"] = dict(max_abs_shell=err,relative_field=diff,
                                           original_field_id=oracle["field_id"])
        return item,[filtered,raw],spec


def initialize(meta):
    return dict(**meta,method="dns",backend="cupy-cufft-graph",n=N,dt=DT,trace=[],
                attempted=0,executed=0,restarts=0,status="running",gpu_s=0.,wall_s=0.,
                diagnostic_s=0.,setup_s=0.,total_wall_s=0.,checkpoint_s=0.)


def exceed(first,item):
    for key in ("energy","enstrophy"):
        if item["filtered"][key] > 100*first["filtered"][key]:
            return f"filtered {key} exceeded 100 times its initial value"
    return None


class Archive:
    names = ("filtered","visible")
    spectrum_names = ("spectra","visible_spectra","native_spectra")

    def __init__(self, work, meta):
        self.validation = meta["mode"]=="validation"
        self.name = "validation" if self.validation else f"{meta['frame']:02d}-dns"
        self.base = work/"reference50"/("validation" if self.validation else f"frame_{meta['frame']:02d}")
        self.base.mkdir(parents=True,exist_ok=True)
        self.frame = meta["frame"]
        self.id = meta["id"]
        self.rows = meta["steps"]//meta["gap"]+1
        self.marker = DATA/(self.name+".complete.json")
        self.checkpoint = self.base/"resume.npz"
        self.session = self.base/"input.json"
        self.paths = {k:self.base/(k+".npy") for k in self.names}
        self.fields = {}
        self.spec = [[],[],[]]

    def complete(self):
        if not self.marker.exists():
            return False
        done = load(self.marker)
        require(done["id"]==self.id and all(sha(DATA/k)==s for k,s in done["files"].items()),
                "different previous archive")
        for k,s in done["scratch_sha256"].items():
            require(self.paths[k].exists() and sha(self.paths[k])==s,"missing or altered field cache")
        require(done["status"]=="complete", "a previous failed attempt is archived")
        return True

    def open(self,meta):
        if self.session.exists():
            require(load(self.session)["id"]==self.id,"different checkpoint version")
        else:
            require(not self.checkpoint.exists() and not any(p.exists() for p in self.paths.values()),
                    "unidentified preexisting files")
            publish(self.session,meta)
        mode = "r+" if self.checkpoint.exists() else "w+"
        for k,p in self.paths.items():
            self.fields[k] = np.lib.format.open_memmap(
                p,mode=mode,shape=(self.rows,LES,LES//2+1),dtype=np.complex128)
            require(self.fields[k].shape==(self.rows,LES,LES//2+1) and
                    self.fields[k].dtype==np.complex128, "invalid field cache")

    def store(self, fields, spectra):
        j = len(self.spec[0])
        for name,w in zip(self.names,fields,strict=True):
            self.fields[name][j] = w
        for stack,v in zip(self.spec,spectra,strict=True):
            stack.append(v)

    def save(self,log,w,history,monitor):
        for arr in self.fields.values():
            arr.flush()
        header = dict(log=log,state_id=array_hash(w),history_id=array_hash(history),
                      monitor_id=array_hash(monitor))
        header = np.frombuffer(encode(header).encode(),dtype=np.uint8)
        spectra = {k:np.stack(v) for k,v in zip(self.spectrum_names,self.spec,strict=True)}
        atomic(self.checkpoint,lambda f:np.savez(f,header=header,w=w,history=history,
                                                monitor=monitor,**spectra))

    def restore(self):
        with np.load(self.checkpoint,allow_pickle=False) as p:
            h = json.loads(p["header"].tobytes().decode())
            log = h["log"]
            w,hist,mon = p["w"],p["history"],p["monitor"]
            self.spec = [list(p[k]) for k in self.spectrum_names]
        require(h["state_id"]==array_hash(w)==log["trace"][-1]["native_id"] and
                h["history_id"]==array_hash(hist) and h["monitor_id"]==array_hash(mon),
                "checkpoint array integrity failure")
        require(log["id"]==self.id and log["status"]=="running" and mon[1]==NEVER
                and int(mon[0])==log["trace"][-1]["step"]==log["executed"]==log["attempted"],
                "invalid checkpoint or history")
        require(all(len(x)==len(log["trace"]) for x in self.spec),"truncated spectra")
        for i,r in enumerate(log["trace"]):
            require(array_hash(self.fields["filtered"][i])==r["field_id"] and
                    array_hash(self.fields["visible"][i])==r["visible_id"],
                    "truncated field cache")
        return log,w,hist,mon

    def finish(self,log):
        DATA.mkdir(exist_ok=True)
        require(log["status"]!="running","no final status")
        valid = len(log["trace"])
        if log["status"]=="complete":
            require(valid==self.rows, "incomplete sample window")
        for a in self.fields.values():
            a.flush()
        log["field_stack_id"] = array_hash(self.fields["filtered"][:valid])
        log["visible_stack_id"] = array_hash(self.fields["visible"][:valid])
        log["valid_rows"] = valid
        specpath = DATA/(self.name+".npz")
        jsonpath = DATA/(self.name+".json")
        spectra = {k:np.stack(v) for k,v in zip(self.spectrum_names,self.spec,strict=True)}
        atomic(specpath,lambda f:np.savez_compressed(f,**spectra))
        log["spectra_sha256"] = sha(specpath)
        publish(jsonpath,log)
        publish(self.marker,dict(id=self.id,status=log["status"],valid_rows=valid,
                                files={p.name:sha(p) for p in (specpath,jsonpath)},
                                scratch_sha256={k:sha(p) for k,p in self.paths.items()}))
        if log["status"]=="complete":
            self.checkpoint.unlink(missing_ok=True)
