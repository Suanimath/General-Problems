"""Independent read-only checks of each extra DNS and the latest local checkpoint."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
RKDIR = ROOT.parent
DATA = ROOT/"data"
sys.path.insert(0,str(RKDIR))
from inspect_records import (SHORT, SOURCE, KEYS, read, digest, close, array_id, require,
                             diagnostics, verify_cache)
from stability import shell_weights, velocity_correction

ORDER = (4,14,2,7,12,17,1,10,5,15,3,13,6,16,8,18,11)
NAME = lambda j:f"{j:02d}-dns"


def scratch(work,j):
    return work/"reference50"/"rk"/"extra17"/NAME(j)


def provenance(j,r):
    require(j in ORDER and r["frame"]==j and r["mode"]=="extra17" and tuple(r["order"])==ORDER
            and r["method"]=="dns" and r["scheme"]=="RK4","wrong scope")
    require(r["dt"]==.0005 and r["n"]==1024 and r["steps"]==100000 and r["gap"]==500
            and r["rhs"]==4*r["executed"],"changed numerics")
    require(all(digest(ROOT/p)==s for p,s in r["extension"].items()),"extension source")
    sig = r["signature"]
    require(sig["file_sha256"]==SOURCE and all(digest(RKDIR/k)==h for k,h in sig["sources"].items()),
            "changed kernel, data, or conventions")
    for parent in (0,9,19):
        f = RKDIR/"data"/(NAME(parent)+".json")
        seal = read(f.with_suffix(".complete.json"))
        require(digest(f)==seal["files"][f.name] and read(f)["signature"]==sig
                and seal["status"]=="complete","different parent engine")
    identity = ("mode","frame","dt","gap","steps","signature","extension","order","info","original_id",
                "original_dns_sha256","original_device","original_reference_id","initial_field_id")
    serialized = json.dumps({k:r[k] for k in identity},sort_keys=True,separators=(",",":"),
                            allow_nan=False)+"\n"
    require(hashlib.sha256(serialized.encode()).hexdigest()==r["id"],"run identity")
    hold = SHORT/"holdout"/f"frame_{j:02d}"
    seal = read(hold/"complete.json")
    x = read(hold/"input.json")
    dns = read(hold/"dns.json")
    require(all(digest(hold/k)==seal["files"][k] for k in ("input.json","dns.json")) and
            seal["id"]==x["id"]==dns["id"]==r["original_id"] and x["info"]==r["info"] and
            dns["field_stack_id"]==r["original_reference_id"] and
            r["original_dns_sha256"]==seal["files"]["dns.json"],"short archive changed")
    first = r["trace"][0]
    require(first["field_id"]==r["initial_field_id"]==x["w0_id"] and
            first["native_id"]==r["info"]["spectrum_sha256"],"different initial conditions")
    short = r["short_trace"]
    require(short[0]["relative_vorticity"]==0 and short[0]["field_id"]==first["field_id"] and
            short[0]["native_id"]==first["native_id"],"short initial condition")
    for ix,item in enumerate(short):
        require(item["step"]==ix*100 and item["t"]==.0005*ix*100 and
                item["original_field_id"]==dns["trace"][ix]["field_id"] and
                math.isfinite(item["relative_vorticity"]),"short time or hash")
    if len(r["trace"])>1:
        require(len(short)==6 and short[-1]["field_id"]==r["trace"][1]["field_id"]
                and short[-1]["native_id"]==r["trace"][1]["native_id"],"lost .25 endpoint")
    last = 0
    for e in r["episodes"]:
        require(e["from_step"]==last and e["to_step"]>=last and e["ended_utc"]>=e["started_utc"],
                "non-contiguous trajectory")
        last = e["to_step"]
    require(last==r["executed"],"truncated accounting")
    for k in ("gpu_s","total_wall_s"):
        close(math.fsum(e[k] for e in r["episodes"]),r[k],"episode costs")


def inspect_checkpoint(work,j):
    folder = scratch(work,j)
    with np.load(folder/"resume.npz",allow_pickle=False) as f:
        header = json.loads(f["header"].tobytes().decode())
        r = header["log"]
        arrays = {k:f[k] for k in KEYS}
        w,m = f["w"],f["monitor"]
    provenance(j,r)
    require(read(folder/"input.json")["id"]==r["id"] and r["status"]=="running"
            and r["rhs"]==int(m[0]) and m[1]==2**63-1 and
            r["attempted"]==r["executed"]==r["trace"][-1]["step"],"checkpoint step")
    require(array_id(w)==r["trace"][-1]["native_id"] and np.isfinite(w).all()
            and array_id(m)==header["monitor_id"] and w.dtype==np.complex128
            and w.shape==(1024,513),"invalid native restart")
    for k,a in arrays.items():
        require(array_id(a)==header["spec_ids"][k] and len(a)==len(r["trace"]),"restart spectra")
    for key,col in (("filtered","field_id"),("visible","visible_id")):
        x = np.load(folder/(key+".npy"),allow_pickle=False,mmap_mode="r")
        require(all(array_id(x[i])==item[col] for i,item in enumerate(r["trace"])),"partial cache")
    return summary(j,r,arrays)


def summary(j,r,arrays):
    trace = r["trace"]
    require([item["step"] for item in trace]==[500*i for i in range(len(trace))]
            and [item["t"] for item in trace]==[i/4 for i in range(len(trace))],"temporal grid")
    weights = shell_weights(1024)
    bounds = [.362*(item["native"]["vmax"]+velocity_correction(z,weights,1024))
              for item,z in zip(trace,arrays["native_spectra"][:,1],strict=True)]
    return dict(frame=j,id=r["id"],status=r["status"],validated=r.get("validated"),
                steps=r["executed"],rhs=r["rhs"],t=trace[-1]["t"],rows=len(trace),
                restarts=r["restarts"],warnings=len(r["warnings"]),
                max_sigma=max(t["native"]["sigma"] for t in trace),
                max_sigma_bound=float(max(bounds)),uncovered=sum(bool(x>math.sqrt(8)) for x in bounds),
                max_outer=max(t["native"]["outer_Z_fraction"] for t in trace),
                max_defect=max((abs(t["budget"][k+"_defect"]) for t in trace[1:] for k in ("E","Z")),
                               default=0.),
                max_short_diff=max(t["relative_vorticity"] for t in r["short_trace"]),
                gpu_s=r["gpu_s"],wall_s=r["total_wall_s"],started_utc=r["started_utc"],
                ended_utc=r["episodes"][-1]["ended_utc"])


def verify(j,work=None):
    name = NAME(j)
    marker = DATA/(name+".complete.json")
    seal = read(marker)
    require(set(seal["files"])=={name+".json",name+".npz"} and
            all(digest(DATA/k)==h for k,h in seal["files"].items()),"archive hashes")
    r = read(DATA/(name+".json"))
    require(r["id"]==seal["id"] and r["status"]==seal["status"] and
            r["valid_rows"]==seal["valid_rows"]==len(r["trace"]) and
            r["spectra_sha256"]==seal["files"][name+".npz"],"archive identity")
    provenance(j,r)
    with np.load(DATA/(name+".npz"),allow_pickle=False) as f:
        arrays = dict(f)
    for k,n in zip(KEYS,(92,92,725),strict=True):
        a = arrays[k]
        require(a.shape==(r["valid_rows"],2,n) and a.dtype==np.float64 and
                np.isfinite(a).all() and a.min()>=0 and not a[:,:,0].any(),"invalid spectra")
    diagnostics(r,arrays)
    result = summary(j,r,arrays)
    if r["status"]=="complete":
        require(r["attempted"]==r["executed"]==100000 and result["rows"]==201,"truncated run")
        for tag in ("wall_s","gpu_s"):
            close(math.fsum(item["interval_"+tag] for item in r["trace"][1:]),r[tag],"step costs")
    elif "first_failed_rhs" in r:
        require(r["first_failed_rhs"]==4*(r["attempted"]-1)+r["first_failed_stage"],"failure stage")
    result.update(seal=digest(marker),visible_sha256=seal["scratch_sha256"]["visible"],
                  filtered_sha256=seal["scratch_sha256"]["filtered"])
    if work is not None:
        folder = scratch(work,j)
        error = verify_cache(folder,r,seal,arrays)
        base = np.load(SHORT/"tmp"/"holdout"/(r["original_id"]+".npy"),allow_pickle=False)
        require(array_id(base)==r["original_reference_id"],"changed original cache")
        coarse = np.load(folder/"filtered.npy",allow_pickle=False,mmap_mode="r")
        require(np.array_equal(coarse[0],base[0]),"mismatched real input")
        if r["valid_rows"]>1:
            y = np.fft.irfft2(base[-1])
            x = np.fft.irfft2(coarse[1])
            close(np.linalg.norm(x-y)/np.linalg.norm(y),r["short_trace"][-1]["relative_vorticity"],
                  "short projected vorticity",1e-14)
        result["max_reconstructed_spectrum_error"] = error
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache",type=Path)
    p.add_argument("--checkpoint",type=int,choices=ORDER)
    p.add_argument("--frames",nargs="+",type=int,choices=ORDER)
    opts = p.parse_args()
    if opts.checkpoint is not None:
        if not opts.cache:
            p.error("checkpoint inspection requires --cache")
        print(json.dumps(inspect_checkpoint(opts.cache,opts.checkpoint)))
    else:
        for j in opts.frames or ORDER:
            print(json.dumps(verify(j,opts.cache)),flush=True)
