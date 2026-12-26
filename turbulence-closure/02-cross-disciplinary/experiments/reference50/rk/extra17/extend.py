"""Sequential continuation of the preselected additional 17 Case 1 starts."""
import argparse
import fcntl
import os
from pathlib import Path
import resource
import signal
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
RKDIR = ROOT.parent
DATA = ROOT/"data"
sys.path.insert(0,str(RKDIR))
from gpu import RK, DT, NEVER, peak
from common import (GAP, STEPS, CHECKPOINT, SPEC, MAPS, EXPECTED, Observe, signature, digest, require,
                    initialize, advance, sample, summarize, save_state, get_state, scratch,
                    sha, load, publish, array_hash, atomic, Grid)
from common import utc
from long import Archive
from records import ARCHIVE, ROLLOUT, input_frame

ORDER = (4,14,2,7,12,17,1,10,5,15,3,13,6,16,8,18,11)
STOP = False


def terminate(signum,frame):
    global STOP
    STOP = True


def extension():
    return {p:sha(ROOT/p) for p in ("PLAN.md","extend.py","../long.py","../../../high_re/EXPANSION.md")}


def identity(work,frame,version):
    folder = ARCHIVE/f"frame_{frame:02d}"
    done = load(folder/"complete.json")
    require(all(sha(folder/k)==done["files"][k] for k in ("input.json","dns.json")),"short hashes")
    inp,base = load(folder/"input.json"),load(folder/"dns.json")
    require(inp["id"]==base["id"]==done["id"] and inp["setup"]["file_sha256"]==EXPECTED
            and inp["setup"]["protocol"]=="faac7e4" and base["status"]=="complete" and
            base["dt"]==.000125 and base["n"]==1024 and
            [r["step"] for r in base["trace"]]==list(range(0,2001,400)),"different short reference")
    for k in ("holdout.py","solver.py","run.py"):
        require(inp["setup"]["sources"][k]==version["sources"]["../../rollout/"+k],"changed reader")
    w,info = input_frame(work/"dns"/"Case1-test.mat",frame)
    initial = Grid(128).project(w)
    fields = np.load(ROLLOUT/"tmp"/"holdout"/(done["id"]+".npy"),allow_pickle=False)
    require(digest(info)==digest(inp["info"]) and array_hash(w)==info["spectrum_sha256"]
            and array_hash(initial)==inp["w0_id"] and np.array_equal(fields[0],initial),
            "changed frame, axes, or projection")
    require(fields.shape==(6,128,65) and fields.dtype==np.complex128 and
            array_hash(fields)==done["reference_id"]==base["field_stack_id"] and
            all(array_hash(x)==r["field_id"] for x,r in zip(fields,base["trace"],strict=True)),
            "different AB2 samples")
    meta = dict(mode="extra17",frame=frame,dt=DT,gap=GAP,steps=STEPS,signature=version,
                extension=extension(),order=list(ORDER),info=info,original_id=done["id"],
                original_dns_sha256=done["files"]["dns.json"],
                original_device=inp["setup"].get("backend","cpu"),
                original_reference_id=done["reference_id"],initial_field_id=inp["w0_id"])
    meta["id"] = digest(meta)
    # JSON roundtrip-compatible array dimensions are required on resume.
    meta["info"]["field_shape"] = list(meta["info"]["field_shape"])
    return w,meta,fields


class Store(Archive):
    def __init__(self,work,name,meta):
        self.name,self.meta = name,meta
        base = scratch(work)/"extra17"/name
        base.mkdir(exist_ok=True,parents=True)
        self.paths = {k:base/(k+".npy") for k in MAPS}
        self.paths["state"] = base/"final.npz"
        self.resume = base/"resume.npz"
        self.rows = STEPS//GAP+1
        self.fields,self.spec = {},[[],[],[]]
        self.marker = DATA/(name+".complete.json")

    def previous(self):
        if not self.marker.exists():
            return None
        seal = load(self.marker)
        require(seal["id"]==self.meta["id"] and
                all(sha(DATA/k)==s for k,s in seal["files"].items()) and
                all(sha(self.paths[k])==s for k,s in seal["scratch_sha256"].items()),
                "changed prior trajectory")
        return load(DATA/(self.name+".json"))

    def finish(self,log,w,mon):
        require(not self.marker.exists(),"refusing overwrite")
        save_state(self.paths["state"],w,mon)
        for k,v in self.fields.items():
            v.flush()
            label = "field" if k=="filtered" else "visible"
            require(all(array_hash(v[i])==r[label+"_id"] for i,r in enumerate(log["trace"])),
                    "invalid field cache")
            log[label+"_stack_id"] = array_hash(v[:len(log["trace"])])
        summarize(log)
        if log["status"]=="complete":
            require(log["valid_rows"]==201 and log["executed"]==STEPS and log["rhs"]==4*STEPS,
                    "truncated completion")
            get_state(self.paths["state"],log)
        arrays = {k:np.stack(x) for k,x in zip(SPEC,self.spec,strict=True)}
        require(all(len(x)==log["valid_rows"] for x in arrays.values()),"bad sample count")
        a,b = DATA/(self.name+".npz"),DATA/(self.name+".json")
        atomic(a,lambda f:np.savez_compressed(f,**arrays))
        log["spectra_sha256"] = sha(a)
        publish(b,log)
        publish(self.marker,dict(id=log["id"],status=log["status"],valid_rows=log["valid_rows"],
                                files={p.name:sha(p) for p in (a,b)},
                                scratch_sha256={k:sha(p) for k,p in self.paths.items()}))


def short(obs,w,reference,step):
    coarse = obs.les.project(w)
    d = coarse-reference
    relative = np.sqrt(obs.les.dot(d,d)/obs.les.dot(reference,reference))
    require(np.isfinite(relative) and (step!=0 or relative==0.),"invalid short projection")
    return dict(step=step,t=DT*step,native_id=array_hash(w),field_id=array_hash(coarse),
                original_field_id=array_hash(reference),relative_vorticity=relative)


def run(work,frame,version,rk,obs):
    t0,stamp = perf_counter(),utc()
    name = f"{frame:02d}-dns"
    raw,meta,base = identity(work,frame,version)
    store = Store(work,name,meta)
    previous = store.previous()
    if previous is not None:
        print(utc(),name,"archived",previous["status"],sha(store.marker),flush=True)
        return previous["validated"]
    store.open()
    if store.resume.exists():
        log,w,mon = store.restore()
        rk.load(w,mon)
    else:
        log = initialize(meta)
        w = raw
        mon = rk.load(w)
        store.store(*sample(log,obs,w,mon,None))
        log["short_trace"] = [short(obs,w,base[0],0)]
    origin = log["executed"]
    start_gpu = log["gpu_s"]
    start_clock = log["total_wall_s"]
    episode = dict(source=name,started_utc=stamp,from_step=origin)
    log["episodes"].append(episode)
    log["memory"] = rk.memory
    log["setup_s"] += perf_counter()-t0
    print(utc(),name,log["id"][:16],"from",origin,"to",STEPS,flush=True)

    def update():
        wall = perf_counter()-t0
        log["total_wall_s"] = start_clock+wall
        episode.update(ended_utc=utc(),to_step=log["executed"],total_wall_s=wall,
                       gpu_s=log["gpu_s"]-start_gpu)

    for end in range(origin+GAP,STEPS+1,GAP):
        sec=elapsed=0.
        for count in ([100]*5 if end==GAP else [GAP]):
            mon,cost,wall = advance(rk,count,log)
            sec += cost
            elapsed += wall
            t1 = perf_counter()
            w,stage = rk.snapshots()
            if log["status"]!="running":
                break
            if end==GAP:
                step = log["executed"]
                log["short_trace"].append(short(obs,w,base[step//100],step))
            log["diagnostic_s"] += perf_counter()-t1
        if log["status"]!="running":
            break
        require(log["executed"]==end,"step count mismatch")
        t1 = perf_counter()
        store.store(*sample(log,obs,w,mon,stage,sec,elapsed))
        log["diagnostic_s"] += perf_counter()-t1
        if log["status"]!="running":
            break
        save = end==GAP or end%CHECKPOINT==0 or STOP
        if save and end<STEPS:
            update()
            t1 = perf_counter()
            store.save(log,w,mon)
            log["checkpoint_s"] += perf_counter()-t1
            if STOP:
                print(utc(),name,"stopped after checkpoint",end,flush=True)
                return None
        if save:
            n = log["trace"][-1]["native"]
            print(f"{utc()} {name} {end}/{STEPS} E={n['energy']:.7g} Z={n['enstrophy']:.7g} "
                  f"outer={n['outer_Z_fraction']:.5g} sigma={n['sigma']:.5g} "
                  f"peak={peak(mon):.6g} gpu={log['gpu_s']:.3f}s",flush=True)
    else:
        log["status"] = "complete"
    update()
    log["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(version==signature(DT) and meta["extension"]==extension(),"changed source")
    store.finish(log,w,mon)
    print(utc(),name,"finished",log["status"],"validated",log["validated"],
          "GPU",log["gpu_s"],"seal",sha(store.marker),flush=True)
    return log["validated"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=os.environ.get("work"),required="work" not in os.environ)
    args = p.parse_args()
    work = args.work.resolve()
    DATA.mkdir(exist_ok=True)
    root = scratch(work)/"extra17"
    root.mkdir(exist_ok=True)
    require(sorted(ORDER+(0,9,19))==list(range(20)),"not a partition")
    require(sha(work/"dns"/"Case1-test.mat")==EXPECTED,"wrong dataset")
    version = signature(DT)
    for j in (0,9,19):
        path = RKDIR/"data"/f"{j:02d}-dns.json"
        old = load(path)
        seal = load(path.with_suffix(".complete.json"))
        require(sha(path)==seal["files"][path.name] and old["signature"]==version and
                old["validated"] and old["status"]=="complete","unverified parent solver")
    signal.signal(signal.SIGTERM,terminate)
    failures = []
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup = perf_counter()
        obs,rk = Observe(),RK(DT)
        print(utc(),"setup",perf_counter()-setup,"order",ORDER,flush=True)
        try:
            for j in ORDER:
                if STOP:
                    break
                valid = run(work,j,version,rk,obs)
                if valid is False:
                    failures.append(j)
        finally:
            rk.close()
    if STOP:
        raise SystemExit(143)
    require(not failures,f"failed trajectories {failures}")


if __name__=="__main__":
    main()
