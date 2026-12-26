"""Case 1 DNS. --validate runs the 2,000-step archived prefix. --long is separate."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
             "BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import fcntl
from pathlib import Path
import resource
from time import perf_counter

import cupy as cp
import numpy as np

from engine import Engine, GROUP, NEVER, empty_monitor, peak
from records import (FRAMES, STEPS, GAP, CHECKPOINT, DATA, EXPECTED, FIELD_TOL, SHELL_TOL,
                     DEFECT_TOL, Archive, Observe, signature, provenance, initialize, require,
                     exceed, sha, load, array_hash)


def validated(version):
    done = load(DATA/"validation.complete.json")
    require(done["status"]=="complete" and
            all(sha(DATA/f)==h for f,h in done["files"].items()),"invalid short-run signature")
    record = load(DATA/"validation.json")
    require(record["signature"]==version and record["frame"]==0 and record["steps"]==2000
            and record["valid_rows"]==6 and record["validation"]["passed"]
            and record["probe"]["exact"],"GPU implementation has not passed the short-window test")


def cold_restart(engine,store,log,work,meta):
    """One extra graph produces the control state before discarding GPU buffers."""
    t0 = perf_counter()
    monitor, extra, elapsed = engine.advance(GROUP)
    hashes = [array_hash(v) for v in engine.snapshots(True)]
    engine.close()
    restored = Archive(work,meta)
    restored.open(meta)
    saved,w,a,m = restored.restore()
    require(saved["id"]==log["id"] and saved["executed"]==800, "wrong validation checkpoint")
    new = Engine()
    new.load(w,a,m)
    test, seconds, wall = new.advance(GROUP)
    again = [array_hash(v) for v in new.snapshots(True)]
    require(np.array_equal(test,monitor) and hashes==again,"GPU restart was not bitwise identical")
    log["probe"] = dict(step=800,steps=GROUP,exact=True,hashes=hashes,
                        extra_gpu_s=extra,extra_wall_s=elapsed,total_wall_s=perf_counter()-t0)
    return new,restored,seconds,wall


def integrate(work, path, frame, version, validation):
    start = perf_counter()
    raw,meta,short,fields = provenance(path,frame,version,validation)
    store = Archive(work,meta)
    if store.complete():
        print("verified existing trajectory",store.name,flush=True)
        return
    store.open(meta)
    diagnostic = Observe(short,fields)
    engine = Engine()
    was_running = store.checkpoint.exists()
    if was_running:
        log,w,a,monitor = store.restore()
        engine.load(w,a,monitor)
        log["restarts"] += 1
    else:
        log = initialize(meta)
        engine.load(raw)
        monitor = empty_monitor()
        monitor[2] = np.asarray(np.max(abs(raw))**2,dtype=np.float64).view(np.uint64)
        initial, coarse, spectra = diagnostic.sample(0,raw,monitor)
        store.store(coarse,spectra)
        log["trace"].append(initial)
    resumed = log["total_wall_s"]
    log["memory"] = engine.memory
    log["setup_s"] += perf_counter()-start
    steps,gap = log["steps"],log["gap"]
    print(f"{store.name} {log['id'][:16]} from step {log['attempted']}/{steps}",flush=True)
    try:
        for end in range(log["executed"]+gap,steps+1,gap):
            advanced = 0
            extra = extra_wall = 0.
            if validation and end==1200:
                engine,store,extra,extra_wall = cold_restart(engine,store,log,work,meta)
                advanced = GROUP
            monitor,seconds,wall = engine.advance(gap-advanced)
            seconds += extra
            wall += extra_wall
            require(int(monitor[0])==end,"incorrect graph step count")
            log["gpu_s"] += seconds
            log["wall_s"] += wall
            log["executed"] = end
            if monitor[1]!=NEVER:
                log.update(attempted=int(monitor[1]),status="spectral peak nonfinite or above 1e4")
                break
            log["attempted"] = end
            t0 = perf_counter()
            w,a,old,older = engine.snapshots(True)
            item,coarse,spectra = diagnostic.sample(end,w,monitor,a,old,older)
            item.update(interval_gpu_s=seconds,interval_wall_s=wall)
            store.store(coarse,spectra)
            log["trace"].append(item)
            log["diagnostic_s"] += perf_counter()-t0
            failure = exceed(log["trace"][0],item)
            if failure:
                log["status"] = failure
                break
            save = end<steps and (end%CHECKPOINT==0 or validation and end==800)
            if save:
                log["total_wall_s"] = resumed+perf_counter()-start
                t0 = perf_counter()
                store.save(log,w,a,monitor)
                log["checkpoint_s"] += perf_counter()-t0
            if validation or end==gap or end%CHECKPOINT==0:
                e,z = item["filtered"]["energy"],item["filtered"]["enstrophy"]
                print(f"{store.name} {end}/{steps} E={e:.7g} Z={z:.7g} "
                      f"peak={peak(monitor):.6g} gpu={log['gpu_s']:.3f}s "
                      f"wall={resumed+perf_counter()-start:.3f}s",flush=True)
        else:
            log["status"] = "complete"
    finally:
        engine.close()
    log["total_wall_s"] = resumed+perf_counter()-start
    log["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    trace = log["trace"]
    log["max_abs_budget_defect"] = max((abs(r["budget"][key+"_defect"])
                          for r in trace[1:] for key in ("E","Z")),default=0.)
    log["max_native_cfl"] = max(r["native"]["cfl"] for r in trace)
    if validation and log["status"]=="complete":
        agreement = [r["short_comparison"] for r in trace]
        err = max(x["relative_field"] for x in agreement)
        shells = max(x["max_abs_shell"] for x in agreement)
        require(log["probe"]["exact"] and err<FIELD_TOL and shells<SHELL_TOL
                and log["max_abs_budget_defect"]<DEFECT_TOL, "short trajectory validation failed")
        log["validation"] = dict(passed=True,field_tol=FIELD_TOL,shell_tol=SHELL_TOL,
                                 defect_tol=DEFECT_TOL,max_relative_field=err,max_abs_shell=shells)
    require(version==signature(), "source files or CUDA environment changed")
    store.finish(log)
    print(f"{store.name}: {log['status']}, GPU {log['gpu_s']:.4f}s, "
          f"host diagnostic {log['diagnostic_s']:.4f}s, total {log['total_wall_s']:.4f}s",flush=True)
    if validation:
        print(log.get("validation"),flush=True)
    return log["status"]=="complete"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,default=os.environ.get("work"))
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--validate",action="store_true")
    group.add_argument("--long",action="store_true")
    p.add_argument("--frames",type=int,nargs="+",choices=FRAMES)
    args = p.parse_args()
    if not args.work:
        p.error("set work or supply --work")
    if args.validate and args.frames is not None:
        p.error("validation uses frame 0 only")
    starts = [0] if args.validate else (args.frames or list(FRAMES))
    require(len(starts)==len(set(starts)), "duplicate frame")
    work = args.work.resolve()
    base = work/"reference50"
    base.mkdir(parents=True,exist_ok=True)
    with (base/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(cp.cuda.runtime.getDeviceCount()==1,"expected one GPU")
        path = work/"dns"/"Case1-test.mat"
        require(sha(path)==EXPECTED,"input file mismatch")
        version = signature()
        print("GPU",version["device"],"cuFFT",version["cufft"],flush=True)
        if args.long:
            validated(version)
        failed = []
        for frame in starts:
            require(signature()==version,"version changed")
            if integrate(work,path,frame,version,args.validate) is False:
                failed.append(frame)
        if failed:
            raise RuntimeError(f"incomplete trajectories {failed}")


if __name__=="__main__":
    main()
