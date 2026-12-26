"""Read-only inputs, observables and restart records shared by RK4 runs."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from gpu import HERE, DT, GROUP, N, SHAPE, NEVER, peak
import records
from records import (EXPECTED, FRAMES, LES, Grid, truncate, diagnostics, shells, array_hash,
                     load, atomic, encode, publish, sha, require, exceed, DEFECT_TOL)
from solver import inv

GAP, STEPS, CHECKPOINT = 500,100000,5000
PROBE = 24000
DATA = HERE/"data"
FILES = ("PLAN.md","gpu.py","rk.cu","common.py","check.py","../engine.py","../dns.cu",
         "../records.py","../../rollout/solver.py","../../rollout/run.py","../../rollout/holdout.py")
SPEC = ("spectra","visible_spectra","native_spectra")
MAPS = ("filtered","visible")


def utc():
    return datetime.now(timezone.utc).isoformat()


def signature(dt):
    version = records.signature()
    version["protocol"] = "reference50.rk4-v1"
    version["sources"] = {k:sha(HERE/k) for k in FILES}
    version["parameters"] = {**version["parameters"],"dt":dt,"group":GROUP,
                             "scheme":"classical RK4","stages":4}
    return version


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def get_input(work,frame):
    path = work/"dns"/"Case1-test.mat"
    require(sha(path)==EXPECTED,"different Case1-test.mat")
    raw,meta,_,fields = records.provenance(path,frame,records.signature(),True)
    for k in ("signature","mode","steps","gap","id"):
        del meta[k]
    return raw,meta,fields


def scratch(work):
    path = work/"reference50"/"rk"
    path.mkdir(exist_ok=True,parents=True)
    return path


def initialize(meta):
    return dict(**meta,scheme="RK4",method="dns",backend="cupy-cufft-graph",n=N,trace=[],
                attempted=0,executed=0,rhs=0,restarts=0,status="running",gpu_s=0.,wall_s=0.,
                diagnostic_s=0.,setup_s=0.,total_wall_s=0.,checkpoint_s=0.,warnings=[],
                started_utc=utc(),episodes=[])


def polynomial(z):
    return 1+z+z*z/2+z**3/6+z**4/24


def budget(g,new,stage,dt):
    """Discrete midpoint pairing of the RK4 increment and instantaneous <w,A(w)>."""
    old,avg,adv,A0 = stage
    mid = .5*(new+old)
    rate = (new-old)/dt
    remainder = rate-adv-g.force+(g.drag+g.nu*g.q)*avg
    out = dict(native_E=.5*g.dot(new*g.iq,new), native_Z=.5*g.dot(new,new),
               max_abs_rhs_defect=np.max(np.abs(remainder)))
    for name,mult in (("E",g.iq),("Z",1)):
        b = mid*mult
        out.update({name+"_resolved":g.dot(old*mult,A0),name+"_sgs":0.,
                    name+"_dt":g.dot(b,rate),name+"_nl_step":g.dot(b,adv),
                    name+"_injection":g.dot(b,g.force),name+"_drag":g.drag*g.dot(b,avg),
                    name+"_visc":g.nu*g.dot(b,g.q*avg),name+"_defect":g.dot(b,remainder)})
    return out


def warnings(native,prev):
    items = []
    if native["outer_Z_fraction"]>1e-3:
        items.append("outer_Z_fraction > 1e-3")
    if prev is not None and native["outer_Z_fraction"]>10*prev["outer_Z_fraction"]:
        items.append("outer_Z_fraction increased more than 10x")
    if native["sigma"]>np.sqrt(8.):
        items.append("sigma > sqrt(8)")
    if native["rk4_gain"]>1.:
        items.append("frozen-coefficient RK4 gain > 1")
    return items


class Observe:
    def __init__(self):
        self.dns = Grid(N,filtered=False)
        self.les = Grid(LES)
        self.high = np.maximum(self.dns.x,abs(self.dns.y))>=384

    def sample(self,step,w,dt,monitor,stage,prev):
        g = self.dns
        require(w.shape==SHAPE and w.dtype==np.complex128 and np.isfinite(w).all()
                and w[0,0]==0 and not w[g.h].any() and not w[:,g.h].any(),
                "invalid native state")
        raw = truncate(w,LES)
        filtered = raw*self.les.g
        native = diagnostics(g,w,dt)[0]
        native["outer_Z_fraction"] = .5*np.sum(g.sqweights*abs(w)**2*self.high)/native["enstrophy"]
        v = inv(1j*w*g.iq*np.stack(np.broadcast_arrays(g.y,-g.x)))
        native["vmax"] = np.sqrt(np.max(v[0]**2+v[1]**2))
        sigma = native["sigma"] = 724*dt*native["vmax"]
        native["rk4_gain"] = abs(polynomial(-dt*(g.drag+g.nu*724**2)+1j*sigma))
        item = dict(step=step,t=step*dt,field_id=array_hash(filtered),visible_id=array_hash(raw),
                    native_id=array_hash(w),native=native,filtered=diagnostics(self.les,filtered,dt)[0],
                    visible=diagnostics(self.les,raw,dt)[0],max_spectral_peak=peak(monitor),
                    budget=budget(g,w,stage,dt) if step else None,alerts=warnings(native,prev))
        spec = [np.stack(shells(self.les,v)) for v in (filtered,raw)]
        spec.append(np.stack(shells(g,w)))
        return item,[filtered,raw],spec


def advance(rk,count,log):
    monitor,sec,wall = rk.advance(count)
    end = log["executed"]+count
    require(int(monitor[0])==4*end,"incorrect RHS counter")
    log["gpu_s"] += sec
    log["wall_s"] += wall
    log.update(executed=end,rhs=4*end,attempted=end)
    if monitor[1]!=NEVER:
        first = int(monitor[1])
        log.update(attempted=(first+3)//4,first_failed_rhs=first,first_failed_stage=1+(first-1)%4,
                   status="spectral peak nonfinite or above 1e4")
    return monitor,sec,wall


def sample(log,obs,w,monitor,stage,sec=0.,wall=0.):
    trace = log["trace"]
    entry,fields,spec = obs.sample(log["executed"],w,log["dt"],monitor,stage,
                                   trace[-1]["native"] if trace else None)
    if trace:
        entry.update(interval_gpu_s=sec,interval_wall_s=wall)
    trace.append(entry)
    if entry["alerts"]:
        log["warnings"].append(dict(step=entry["step"],alerts=entry["alerts"]))
        print(log["frame"],log["warnings"][-1],flush=True)
    failure = exceed(trace[0],entry)
    if failure:
        log["status"] = failure
    return fields,spec


def summarize(log):
    trace = log["trace"]
    log.update(ended_utc=utc(),valid_rows=len(trace),
               max_abs_budget_defect=max((abs(r["budget"][k+"_defect"])
                      for r in trace[1:] for k in ("E","Z")),default=0.),
               max_abs_rhs_defect=max((r["budget"]["max_abs_rhs_defect"] for r in trace[1:]),default=0.))
    for k in ("cfl","outer_Z_fraction","vmax","sigma","rk4_gain"):
        log["max_native_"+k] = max(r["native"][k] for r in trace)
    log["validated"] = (not log["warnings"] and log["status"]=="complete"
                        and log["max_abs_budget_defect"]<DEFECT_TOL and
                        log["max_abs_rhs_defect"]<DEFECT_TOL)


def record(name,log,spectra,paths):
    DATA.mkdir(exist_ok=True)
    valid = log["valid_rows"]
    require(len(log["trace"])==valid and all(len(x)==valid for x in spectra),"missing outputs")
    if log["status"]=="complete":
        require(valid==1+log["steps"]//log["gap"] and log["executed"]==log["steps"],"truncated")
    for key in MAPS:
        stack = np.load(paths[key],mmap_mode="r",allow_pickle=False)
        require(stack.shape[1:]==(128,65) and stack.dtype==np.complex128 and len(stack)>=valid,
                "bad archive layout")
        col = "field" if key=="filtered" else key
        require(all(array_hash(stack[i])==r[col+"_id"] for i,r in enumerate(log["trace"])),
                "field cache mismatch")
        log[col+"_stack_id"] = array_hash(stack[:valid])
    jsonpath,specpath,marker = (DATA/(name+k) for k in (".json",".npz",".complete.json"))
    require(not marker.exists(),"refuse overwriting a published record")
    arrays = {k:np.stack(v) for k,v in zip(SPEC,spectra,strict=True)}
    atomic(specpath,lambda f:np.savez_compressed(f,**arrays))
    log["spectra_sha256"] = sha(specpath)
    publish(jsonpath,log)
    publish(marker,dict(id=log["id"],status=log["status"],valid_rows=valid,
                        files={p.name:sha(p) for p in (specpath,jsonpath)},
                        scratch_sha256={k:sha(p) for k,p in paths.items()}))


def previous(name,paths=None):
    marker = load(DATA/(name+".complete.json"))
    log = load(DATA/(name+".json"))
    require(log["id"]==marker["id"] and log["status"]==marker["status"] and
            log["valid_rows"]==marker["valid_rows"] and
            all(sha(DATA/f)==h for f,h in marker["files"].items()),"archived trajectory stale")
    if paths is not None:
        require(set(paths)==set(marker["scratch_sha256"]) and
                all(sha(paths[k])==h for k,h in marker["scratch_sha256"].items()),
                "missing or damaged scratch data")
    return log


def save_state(path,w,monitor):
    atomic(path,lambda f:np.savez(f,w=w,monitor=monitor))


def get_state(path,log):
    with np.load(path,allow_pickle=False) as f:
        w,mon = f["w"],f["monitor"]
    require(array_hash(w)==log["trace"][-1]["native_id"] and int(mon[0])==log["rhs"]
            and mon[1]==NEVER and peak(mon)==log["trace"][-1]["max_spectral_peak"],
            "stale restart state")
    return w,mon


def check_name(frame,dt):
    return f"check-{frame:02d}-"+("main" if dt==DT else "half")


def check_paths(work,name):
    base = scratch(work)/name
    base.mkdir(exist_ok=True)
    return dict(filtered=base/"filtered.npy",visible=base/"visible.npy",state=base/"final.npz")
