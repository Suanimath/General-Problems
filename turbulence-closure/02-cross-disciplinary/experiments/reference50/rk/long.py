"""Continue verified RK4 prefixes, preserving all completed prefixes independently."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from gpu import RK, DT, NEVER, SHAPE, HERE, peak
from common import (DATA, FRAMES, MAPS, SPEC, PROBE, CHECKPOINT, STEPS, GAP,
                    Observe, advance, sample, warnings, summarize, signature, digest, require,
                    initialize, scratch, previous, record, save_state, get_state, check_name,
                    check_paths, load, publish, sha, array_hash, atomic, encode, utc)


def complete_prefix(work,frame,probe):
    name = check_name(frame,DT) if probe or frame else "probe-00"
    paths = check_paths(work,name)
    log = previous(name,paths)
    require(log["signature"]==signature(DT) and log["validated"] and log["frame"]==frame
            and log["status"]=="complete" and log["dt"]==DT and log["rhs"]==4*log["steps"]
            and log["steps"]==(PROBE if name=="probe-00" else GAP),"unverified prefix")
    if name=="probe-00":
        require(log["driver"]==sha(HERE/"long.py") and
                log["comparisons"]==sha(DATA/"comparisons.json"),"probe source changed")
    return name,paths,log


def checked_config(frame,probe,source):
    cross = load(DATA/"comparisons.json")
    require(all(sha(DATA/k)==h for k,h in cross["files"].items())
            and sha(HERE/"compare.py")==cross["source_sha256"],"comparison source missing or changed")
    log = previous(check_name(frame,DT))
    require([r["frame"] for r in cross["rows"]]==list(FRAMES)
            and next(r["records"]["rk4"] for r in cross["rows"] if r["frame"]==frame)==log["id"],
            "unverified source in prefix comparison")
    keys = ("frame","dt","info","signature","original_id","original_dns_sha256","original_device",
            "original_reference_id","initial_field_id","refined_id","refine_source","refine_archive")
    require(all(source[k]==log[k] for k in keys),"different prefix input")
    meta = {k:log[k] for k in keys}
    meta.update(mode="probe" if probe else "long",steps=PROBE if probe else STEPS,gap=GAP,
                prefix_id=source["id"],prefix_steps=source["steps"],driver=sha(HERE/"long.py"),
                comparisons=sha(DATA/"comparisons.json"))
    meta["id"] = digest(meta)
    return meta


class Archive:
    def __init__(self,work,name,meta):
        self.name,self.meta = name,meta
        self.paths = check_paths(work,name)
        base = self.paths["state"].parent
        self.resume = base/"resume.npz"
        self.rows = meta["steps"]//GAP+1
        self.fields,self.spec = {},[[],[],[]]

    def open(self):
        session = self.resume.parent/"input.json"
        if session.exists():
            require(load(session)==self.meta,"different scratch prefix")
        else:
            require(not any(p.exists() for p in (*self.paths.values(),self.resume)),
                    "unexpected scratch data")
            publish(session,self.meta)
        for k in MAPS:
            self.fields[k] = np.lib.format.open_memmap(
                self.paths[k],mode="r+" if self.resume.exists() else "w+",
                shape=(self.rows,128,65),dtype=np.complex128)
            a = self.fields[k]
            require(a.shape==(self.rows,128,65) and a.dtype==np.complex128,"scratch layout changed")

    def store(self,fields,spectra):
        i = len(self.spec[0])
        for k,w in zip(MAPS,fields,strict=True):
            self.fields[k][i] = w
        for stack,v in zip(self.spec,spectra,strict=True):
            stack.append(v)

    def seed(self,name,paths,source):
        stride = GAP//source["gap"]
        trace = source["trace"][::stride]
        require(source["gap"]*stride==GAP and trace[-1]["step"]==source["steps"],"unaligned prefix")
        fields = [np.load(paths[k],mmap_mode="r",allow_pickle=False) for k in MAPS]
        with np.load(DATA/(name+".npz"),allow_pickle=False) as f:
            spectra = [f[k] for k in SPEC]
        log = initialize(self.meta)
        for i,row in enumerate(trace):
            j = i*stride
            require(row["step"]==i*GAP and row["t"]==i*.25,"misaligned sampling")
            if i:
                row["alerts"] = warnings(row["native"],trace[i-1]["native"])
                if row["alerts"]:
                    log["warnings"].append(dict(step=row["step"],alerts=row["alerts"]))
                for k in ("interval_gpu_s","interval_wall_s"):
                    row[k] = sum(x[k] for x in source["trace"][j-stride+1:j+1])
            self.store([x[j] for x in fields],[x[j] for x in spectra])
        log["trace"] = trace
        for k in ("attempted","executed","rhs","gpu_s","wall_s","setup_s","diagnostic_s",
                  "checkpoint_s","total_wall_s","started_utc","episodes","restarts"):
            log[k] = source[k]
        if not log["episodes"]:
            log["episodes"].append(dict(source=name,started_utc=source["started_utc"],
                                     ended_utc=source["ended_utc"],from_step=0,to_step=source["steps"],
                                     gpu_s=source["gpu_s"],total_wall_s=source["total_wall_s"]))
        log["reused_gpu_s"] = source["gpu_s"]
        log["reused_wall_s"] = source["total_wall_s"]
        w,mon = get_state(paths["state"],log)
        return log,w,mon

    def save(self,log,w,mon):
        for a in self.fields.values():
            a.flush()
        spectra = {k:np.stack(v) for k,v in zip(SPEC,self.spec,strict=True)}
        description = dict(log=log,monitor_id=array_hash(mon),
                           spec_ids={k:array_hash(v) for k,v in spectra.items()})
        header = np.frombuffer(encode(description).encode(),dtype=np.uint8)
        atomic(self.resume,lambda f:np.savez(f,w=w,monitor=mon,header=header,**spectra))

    def restore(self):
        with np.load(self.resume,allow_pickle=False) as f:
            header = json.loads(f["header"].tobytes().decode())
            log = header["log"]
            arrays = [f[k] for k in SPEC]
        w,mon = get_state(self.resume,log)
        require(log["id"]==self.meta["id"] and log["executed"]==log["attempted"]==int(mon[0])//4
                and len(log["trace"])==1+log["executed"]//GAP and log["status"]=="running"
                and array_hash(mon)==header["monitor_id"],"invalid saved state")
        for k,a in zip(SPEC,arrays,strict=True):
            require(len(a)==len(log["trace"]) and array_hash(a)==header["spec_ids"][k],
                    "damaged restart spectra")
        self.spec = [list(a) for a in arrays]
        for i,r in enumerate(log["trace"]):
            require(array_hash(self.fields["filtered"][i])==r["field_id"] and
                    array_hash(self.fields["visible"][i])==r["visible_id"],"corrupt cached fields")
        log["restarts"] += 1
        return log,w,mon


def run(work,frame,probe):
    start = perf_counter()
    stamp = utc()
    name = "probe-00" if probe else f"{frame:02d}-dns"
    parent,paths,source = complete_prefix(work,frame,probe)
    meta = checked_config(frame,probe,source)
    store = Archive(work,name,meta)
    if (DATA/(name+".complete.json")).exists():
        prior = previous(name,store.paths)
        require(prior["id"]==meta["id"],"different archived dataset")
        print(name,"already archived",prior["status"])
        return prior["validated"]
    store.open()
    if store.resume.exists():
        log,w,monitor = store.restore()
    else:
        log,w,monitor = store.seed(parent,paths,source)
    require(w.shape==SHAPE and w.dtype==np.complex128 and np.isfinite(w).all() and
            int(monitor[0])==4*log["executed"] and monitor[1]==NEVER,"invalid seed")
    resumed = log["total_wall_s"]
    gpu_base = log["gpu_s"]
    episode = dict(source=name,started_utc=stamp,from_step=log["executed"])
    log["episodes"].append(episode)
    rk = RK(DT)
    rk.load(w,monitor)
    obs = Observe()
    log["memory"] = rk.memory
    log["setup_s"] += perf_counter()-start
    end = log["steps"]
    print(utc(),name,log["id"][:16],"from",log["executed"],"to",end,flush=True)

    def time_update():
        cost = perf_counter()-start
        log["total_wall_s"] = resumed+cost
        episode.update(ended_utc=utc(),to_step=log["executed"],gpu_s=log["gpu_s"]-gpu_base,
                       total_wall_s=cost)

    try:
        for j in range(log["executed"]+GAP,end+1,GAP):
            monitor,sec,wall = advance(rk,GAP,log)
            t0 = perf_counter()
            w,stage = rk.snapshots()
            if log["status"]!="running":
                break
            fields,spec = sample(log,obs,w,monitor,stage,sec,wall)
            store.store(fields,spec)
            log["diagnostic_s"] += perf_counter()-t0
            if log["status"]!="running":
                break
            if j%CHECKPOINT==0 and j<end:
                time_update()
                t0 = perf_counter()
                store.save(log,w,monitor)
                log["checkpoint_s"] += perf_counter()-t0
            if j%1000==0 or j==end:
                r = log["trace"][-1]["native"]
                print(f"{utc()} {name} {j}/{end} E={r['energy']:.7g} Z={r['enstrophy']:.7g} "
                      f"outer={r['outer_Z_fraction']:.4g} sigma={r['sigma']:.5g} "
                      f"peak={peak(monitor):.6g} gpu={log['gpu_s']:.3f}s "
                      f"wall={resumed+perf_counter()-start:.3f}s",flush=True)
        else:
            log["status"] = "complete"
    finally:
        rk.close()
    for f in store.fields.values():
        f.flush()
    save_state(store.paths["state"],w,monitor)
    time_update()
    log["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summarize(log)
    require(meta["signature"]==signature(DT) and meta["driver"]==sha(HERE/"long.py")
            and meta["comparisons"]==sha(DATA/"comparisons.json"),"sources changed during integration")
    record(name,log,store.spec,store.paths)
    print(utc(),name,log["status"],"validated",log["validated"],"GPU",log["gpu_s"],flush=True)
    return log["validated"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=os.environ.get("work"),required="work" not in os.environ)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe",action="store_true")
    mode.add_argument("--long",action="store_true")
    p.add_argument("--frames",nargs="+",type=int,choices=FRAMES)
    args = p.parse_args()
    if args.probe and args.frames or args.long and tuple(args.frames or ())!=FRAMES:
        p.error("--probe is frame 0 only. --long uses --frames 0 9 19")
    with (scratch(args.work)/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        outcomes = [run(args.work,f,args.probe) for f in ((0,) if args.probe else FRAMES)]
    require(all(outcomes),"incomplete or flagged trajectory")


if __name__=="__main__":
    main()
