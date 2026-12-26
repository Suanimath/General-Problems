"""Read the last atomically released RK4 checkpoint independently."""
from pathlib import Path
import argparse
import json
import numpy as np

from inspect_records import (HERE, DATA, PROBE, LARGE, read, require, array_id, digest, KEYS,
                             initial)
from stability import shell_weights, velocity_correction


def inspect(work,name):
    folder = work/"reference50"/"rk"/name
    with np.load(folder/"resume.npz",allow_pickle=False) as f:
        header = json.loads(f["header"].tobytes().decode())
        w,m = f["w"],f["monitor"]
        spectra = {k:f[k] for k in KEYS}
    log = header["log"]
    trace = log["trace"]
    last = trace[-1]["step"]
    initial(log)
    require(digest(HERE/"long.py")==log["driver"] and
            all(digest(HERE/k)==h for k,h in log["signature"]["sources"].items()) and
            log["comparisons"]==digest(DATA/"comparisons.json"),"changed implementation")
    require(read(folder/"input.json")["id"]==log["id"] and
            log["status"]=="running" and log["dt"]==.0005 and log["gap"]==500,"wrong protocol")
    require(last==log["executed"]==log["attempted"] and last%5000==0 and
            log["rhs"]==int(m[0])==4*last and m[1]==2**63-1,"invalid checkpoint timing")
    require(w.shape==(1024,513) and w.dtype==np.complex128 and np.isfinite(w).all()
            and array_id(w)==trace[-1]["native_id"] and array_id(m)==header["monitor_id"],
            "checkpoint integrity")
    for k in KEYS:
        require(array_id(spectra[k])==header["spec_ids"][k] and len(spectra[k])==len(trace),
                "spectral integrity")
    for key,col in (("filtered","field_id"),("visible","visible_id")):
        fields = np.load(folder/(key+".npy"),allow_pickle=False,mmap_mode="r")
        require(all(array_id(fields[i])==r[col] for i,r in enumerate(trace)),"field integrity")
    weights = shell_weights(1024)
    bounds = [724*log["dt"]*(r["native"]["vmax"]+velocity_correction(shell,weights,1024))
              for r,shell in zip(trace,spectra["native_spectra"][:,1],strict=True)]
    summary = dict(name=name,step=last,t=trace[-1]["t"],rows=len(trace),gpu_s=log["gpu_s"],
                   total_wall_s=log["total_wall_s"],warnings=log["warnings"],
                   max_defect=max(abs(r["budget"][k+"_defect"]) for r in trace[1:] for k in ("E","Z")),
                   max_sigma=max(r["native"]["sigma"] for r in trace),
                   max_sigma_bound=max(bounds),
                   max_outer=max(r["native"]["outer_Z_fraction"] for r in trace))
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("name",choices=[PROBE,*LARGE])
    opts = p.parse_args()
    print(inspect(opts.work,opts.name))
