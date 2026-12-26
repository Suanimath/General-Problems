"""Three matched T=.25 prefixes at two RK4 steps. Original AB2 inputs are read-only."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from gpu import RK, GROUP, SHAPE, DT, HERE, NEVER
from common import (FRAMES, MAPS, DATA, Observe, advance, summarize, signature, digest, require,
                    initialize, get_input, sample, scratch, previous, record, save_state, get_state,
                    check_name, check_paths, sha, array_hash, atomic, polynomial, utc)


def check_ab2(refine,info,base):
    frame = info["frame"]
    folder = HERE.parent.parent/"refine"
    src = folder/"refine.py"
    runs = folder/"data"/"runs.csv"
    with runs.open() as f:
        rows = {int(r["steps"]):r for r in csv.DictReader(f) if int(r["frame"])==frame}
    alt = refine/f"frame_{frame:02d}_4000.npz"
    with np.load(alt,allow_pickle=False) as p:
        require(tuple(p["identity"])==(sha(src),info["spectrum_sha256"],str(frame),"4000")
                and int(p["start"])==4000,"different refined input")
        fine = p["fields"]
    require(np.array_equal(base[0],fine[0]),"inconsistent AB2 initial conditions")
    for n,fields in ((2000,base),(4000,fine)):
        require(rows[n]["status"]=="complete" and fields.shape==(6,128,65) and
                fields.dtype==np.complex128 and array_hash(fields)==rows[n]["projected_sha256"],
                "changed AB2 samples")
    return fine,dict(refined_id=array_hash(fine),refine_source=sha(src),refine_archive=sha(runs))


def scalar(rk):
    """The k=(4,0) invariant subspace has exactly zero nonlinear advection."""
    w = np.zeros(SHAPE,dtype=np.complex128)
    w[0,4] = .33+.17j
    rk.load(w)
    steps = GROUP*2
    mon,sec,wall = rk.advance(steps)
    state,diag = rk.snapshots()
    loss = .1+16/20000
    z = -loss*rk.dt
    exact = -2/loss+(w[0,4]+2/loss)*polynomial(z)**steps
    err = abs(exact-state[0,4])
    state[0,4] = 0.
    leak = np.max(np.abs(state))
    require(err<1e-12 and leak<1e-14 and not diag[2:].any() and
            int(mon[0])==4*steps and mon[1]==NEVER,"scalar RK4 check failed")
    return dict(steps=steps,err=err,leak=leak,gpu_s=sec,wall_s=wall)


def run(work,base,raw,dt,obs):
    start = perf_counter()
    frame = base["frame"]
    name = check_name(frame,dt)
    paths = check_paths(work,name)
    version = signature(dt)
    meta = dict(**base,mode="check",dt=dt,steps=round(.25/dt),gap=round(.05/dt),signature=version)
    meta["id"] = digest(meta)
    if (DATA/(name+".complete.json")).exists():
        old = previous(name,paths)
        require(old["id"]==meta["id"],"different prior validation")
        return old["validated"]
    log = initialize(meta)
    rk = RK(dt)
    log["memory"] = rk.memory
    log["scalar"] = scalar(rk)
    monitor = rk.load(raw)
    fields,spec = sample(log,obs,raw,monitor,None)
    require(array_hash(fields[0])==base["initial_field_id"],"mismatched initial projection")
    stacks = [[v] for v in fields]
    spectra = [[v] for v in spec]
    log["setup_s"] = perf_counter()-start
    print(utc(),name,log["id"][:16],flush=True)
    state = raw
    try:
        for i in range(1,6):
            extra = spent = 0.
            count = meta["gap"]
            if frame==0 and i==2:
                # Compare a cold restart to one extra uninterrupted graph.
                trial = paths["state"].with_name("probe.npz")
                save_state(trial,state,monitor)
                test,sec,wall = rk.advance(GROUP)
                hashes = [array_hash(x) for x in rk.snapshots()]
                rk.close()
                state,monitor = get_state(trial,log)
                rk = RK(dt)
                rk.load(state,monitor)
                again,extra,spent = advance(rk,GROUP,log)
                require(np.array_equal(again,test) and hashes==[array_hash(x) for x in rk.snapshots()],
                        "GPU restart was not bitwise identical")
                log["restart"] = dict(exact=True,graph_steps=GROUP,step=meta["gap"],
                                      hashes=hashes,extra_gpu_s=sec,extra_wall_s=wall)
                count -= GROUP
            monitor,sec,wall = advance(rk,count,log)
            state,diag = rk.snapshots()
            if log["status"]!="running":
                break
            t0 = perf_counter()
            fields,spec = sample(log,obs,state,monitor,diag,sec+extra,wall+spent)
            for stack,v in zip(stacks,fields,strict=True):
                stack.append(v)
            for stack,v in zip(spectra,spec,strict=True):
                stack.append(v)
            log["diagnostic_s"] += perf_counter()-t0
            if log["status"]!="running":
                break
        else:
            log["status"] = "complete"
    finally:
        rk.close()
    save_state(paths["state"],state,monitor)
    for k,stack in zip(MAPS,stacks,strict=True):
        atomic(paths[k],lambda f:np.save(f,np.stack(stack)))
    log["total_wall_s"] = perf_counter()-start
    summarize(log)
    require(log["signature"]==signature(dt),"changed sources or CUDA environment")
    record(name,log,spectra,paths)
    print(utc(),name,log["status"],"valid",log["validated"],"gpu_s",log["gpu_s"],
          "max sigma",log["max_native_sigma"],"max defect",log["max_abs_budget_defect"],flush=True)
    return log["validated"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=os.environ.get("work"),required="work" not in os.environ)
    p.add_argument("--refine",type=Path,required=True)
    args = p.parse_args()
    obs = Observe()
    ok = []
    with (scratch(args.work)/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for frame in FRAMES:
            raw,meta,base = get_input(args.work,frame)
            fine,ab2 = check_ab2(args.refine,meta["info"],base)
            meta.update(ab2)
            for dt in (DT,DT/2):
                ok.append(run(args.work,meta,raw,dt,obs))
    require(all(ok),"one or more validations failed")


if __name__=="__main__":
    main()
