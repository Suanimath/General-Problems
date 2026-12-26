"""Independent NumPy audit. No GPU, solver, or simulation imports."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from audit import SHORT, SOURCE, array_id, close, read, require, digest, full_spectrum

DATA = HERE/"data"
STARTS = (0,9,19)
CHECKS = [f"check-{j:02d}-{h}" for j in STARTS for h in ("main","half")]
LARGE = [f"{j:02d}-dns" for j in STARTS]
PROBE = "probe-00"
KEYS = ("spectra","visible_spectra","native_spectra")


def load_archive(name):
    marker = read(DATA/(name+".complete.json"))
    info = read(DATA/(name+".json"))
    require(set(marker["files"])=={name+".json",name+".npz"} and
            all(digest(DATA/k)==d for k,d in marker["files"].items()),"archive hashes")
    require(marker["id"]==info["id"] and marker["status"]==info["status"] and
            marker["valid_rows"]==info["valid_rows"]==len(info["trace"]) and
            info["spectra_sha256"]==marker["files"][name+".npz"],"archive provenance")
    with np.load(DATA/(name+".npz"),allow_pickle=False) as f:
        arrays = dict(f)
    require(set(arrays)==set(KEYS),"archived keys")
    for k,n in zip(KEYS,(92,92,725),strict=True):
        x = arrays[k]
        require(x.shape==(info["valid_rows"],2,n) and x.dtype==np.float64
                and np.isfinite(x).all() and x.min()>=0 and not x[:,:,0].any(),"spectrum format")
    return info,marker,arrays


def initial(info):
    prev = SHORT/"holdout"/f"frame_{info['frame']:02d}"
    original = read(prev/"input.json")
    dns = read(prev/"dns.json")
    require(original["info"]==info["info"] and original["id"]==dns["id"]==info["original_id"]
            and original["setup"]["file_sha256"]==SOURCE and
            info["original_dns_sha256"]==digest(prev/"dns.json") and
            info["original_reference_id"]==dns["field_stack_id"],"wrong short source")
    root = SHORT.parent/"refine"
    require(info["refine_source"]==digest(root/"refine.py") and
            info["refine_archive"]==digest(root/"data"/"runs.csv"),"changed refinement records")
    runs = list(csv.DictReader((root/"data"/"runs.csv").read_text().splitlines()))
    expected = [r["projected_sha256"] for r in runs if int(r["frame"])==info["frame"]]
    require(expected==[info["original_reference_id"],info["refined_id"]],"wrong AB2 cache")
    r = info["trace"][0]
    require(r["native_id"]==info["info"]["spectrum_sha256"] and
            r["field_id"]==info["initial_field_id"]==original["w0_id"]==dns["trace"][0]["field_id"],
            "different starting state")


def structure(name,info,arrays):
    frame = info["frame"]
    require(frame in STARTS and info["n"]==1024 and info["scheme"]=="RK4" and info["method"]=="dns",
            "frame, solver or grid")
    sig = info["signature"]
    require(sig["file_sha256"]==SOURCE and sig["protocol"]=="reference50.rk4-v1" and
            all(digest(HERE/source)==s for source,s in sig["sources"].items()),"solver provenance")
    if name in CHECKS:
        half = name.endswith("half")
        dt,steps,gap = (.00025,1000,200) if half else (.0005,500,100)
        require(name.startswith(f"check-{frame:02d}-") and info["mode"]=="check" and
                info["scalar"]["err"]<1e-12 and info["scalar"]["leak"]<1e-14,"validation failed")
        if frame==0:
            require(info["restart"]["exact"] and info["restart"]["graph_steps"]==4,
                    "missing cold restart")
    else:
        probe = name==PROBE
        require((probe and frame==0 and info["mode"]=="probe") or
                (not probe and name==f"{frame:02d}-dns" and info["mode"]=="long"),"unknown archive")
        dt,steps,gap = .0005,24000 if probe else 100000,500
        require(info["driver"]==digest(HERE/"long.py") and
                info["comparisons"]==digest(DATA/"comparisons.json"),"changed implementation")
        parent = PROBE if frame==0 and not probe else f"check-{frame:02d}-main"
        p,_,data = load_archive(parent)
        require(info["prefix_id"]==p["id"] and info["prefix_steps"]==p["steps"] and
                p["validated"] and p["status"]=="complete" and p["signature"]==sig,
                "unvalidated parent")
        every = gap//p["gap"]
        for k in KEYS:
            ref = data[k][::every]
            require(np.array_equal(arrays[k][:len(ref)],ref),"different prefix data")
        for prefix,r in zip(p["trace"][::every],info["trace"]):
            for k in ("step","t","field_id","visible_id","native_id","native","filtered","visible","budget"):
                require(prefix[k]==r[k],"resumed record mismatch")
        cost = 0.
        step = 0
        for ep in info["episodes"]:
            require(ep["from_step"]==step and ep["to_step"]>=step and
                    ep["started_utc"]<=ep["ended_utc"],"non-contiguous episodes")
            step = ep["to_step"]
            cost += ep["gpu_s"]
        require(step==info["executed"],"wrong episode length")
        close(cost,info["gpu_s"],"GPU cost")
    require((info["dt"],info["steps"],info["gap"])==(dt,steps,gap) and
            info["rhs"]==4*info["executed"] and
            sig["parameters"]==dict(dt=dt,n=1024,m=1536,group=4,nu=.00005,drag=.1,les=128,
                                    scheme="classical RK4",stages=4),"parameters")
    if info["status"]=="complete":
        require(info["attempted"]==info["executed"]==steps and len(info["trace"])==1+steps//gap,
                "truncated path")
        for k in ("gpu_s","wall_s"):
            close(math.fsum(row["interval_"+k] for row in info["trace"][1:]),info[k],k)
    elif "first_failed_rhs" in info:
        require(info["first_failed_rhs"]==4*(info["attempted"]-1)+info["first_failed_stage"]
                and info["attempted"]<=info["executed"],"failure location")


def diagnostics(info,arrays):
    trace = info["trace"]
    defect = rhs = 0.
    prev = None
    notes = []
    for i,r in enumerate(trace):
        require(r["step"]==i*info["gap"],"step order")
        close(r["t"],i*info["gap"]*info["dt"],"time")
        if info["status"]=="complete":
            require(r["max_spectral_peak"]<=1e4 and
                    all(r["filtered"][k]<=100*trace[0]["filtered"][k] for k in ("energy","enstrophy")),
                    "numerical guard violation")
        if prev is not None:
            require(prev["max_spectral_peak"]<=r["max_spectral_peak"],"peak history")
        for j,(key,total,tail) in enumerate((("E","energy","e_hi"),("Z","enstrophy","z_hi"))):
            for field,spec in zip(("filtered","visible","native"),KEYS,strict=True):
                y = arrays[spec][i,j]
                close(math.fsum(y),r[field][total],"sum of shells")
                close(math.fsum(y[33:])/math.fsum(y),r[field][tail],"high-frequency share")
            if i:
                b = r["budget"]
                close(r["native"][total],b["native_"+key],"native total")
                recovered = b[key+"_nl_step"]+b[key+"_injection"]-b[key+"_visc"]-b[key+"_drag"]
                close(recovered+b[key+"_defect"],b[key+"_dt"],"discrete budget",1e-10)
                defect = max(defect,abs(b[key+"_defect"]))
                rhs = max(rhs,b["max_abs_rhs_defect"])
        n = r["native"]
        z = arrays["native_spectra"][i,1]
        # Every shell r>=544 is outside the square |kx|,|ky|<=383.
        # Conversely a mode outside this square has r>=384.
        f = n["outer_Z_fraction"]
        require(z[544:].sum()/z.sum()-1e-14<=f<=z[384:].sum()/z.sum()+1e-14,"outer fraction")
        h = info["dt"]
        sigma = n["vmax"]*h*724
        close(sigma,n["sigma"],"frozen velocity bound")
        vmax_l1 = 2*math.pi*n["cfl"]/(h*1024)
        require(n["vmax"]<=vmax_l1+1e-12 and vmax_l1<=math.sqrt(2)*n["vmax"]+1e-12,
                "inconsistent velocity norms")
        arg = complex(-h*(.1+724**2/20000),sigma)
        gain = abs(sum(arg**j/math.factorial(j) for j in range(5)))
        close(gain,n["rk4_gain"],"RK4 amplification")
        flags = []
        if f>1e-3:
            flags.append("outer_Z_fraction > 1e-3")
        if prev is not None and f>10*prev["native"]["outer_Z_fraction"]:
            flags.append("outer_Z_fraction increased more than 10x")
        if sigma>math.sqrt(8.):
            flags.append("sigma > sqrt(8)")
        if n["rk4_gain"]>1.:
            flags.append("frozen-coefficient RK4 gain > 1")
        require(flags==r["alerts"],"missing warning")
        if flags:
            notes.append(dict(step=r["step"],alerts=flags))
        prev = r
    require(notes==info["warnings"],"warning summary")
    close(defect,info["max_abs_budget_defect"],"peak budget residual",1e-20)
    close(rhs,info["max_abs_rhs_defect"],"peak RHS residual",1e-20)
    require(info["validated"]==(not notes and info["status"]=="complete" and defect<1e-9 and rhs<1e-9),
            "status disagrees with numerical diagnostics")
    for k in ("cfl","outer_Z_fraction","vmax","sigma","rk4_gain"):
        close(max(row["native"][k] for row in trace),info["max_native_"+k],k)


def verify_cache(folder,info,marker,arrays):
    values = {}
    valid = info["valid_rows"]
    for k,s in marker["scratch_sha256"].items():
        if k=="state":
            require(digest(folder/"final.npz")==s,"restart state hash")
            continue
        p = folder/(k+".npy")
        require(digest(p)==s,"cached file hash")
        a = np.load(p,allow_pickle=False,mmap_mode="r")
        require(a.dtype==np.complex128 and a.shape[1:]==(128,65) and len(a)>=valid,"cache dimensions")
        values[k] = a[:valid]
    raw,x = values["visible"],values["filtered"]
    require(array_id(raw)==info["visible_stack_id"] and array_id(x)==info["field_stack_id"],
            "cache stack hash")
    q = np.fft.fftfreq(128,1/128)[:,None]**2+np.arange(65)[None,:]**2
    g = np.exp(-q*(4*np.pi/128)**2/24)
    largest = 0.
    for i,row in enumerate(info["trace"]):
        require(array_id(x[i])==row["field_id"] and array_id(raw[i])==row["visible_id"]
                and np.allclose(x[i],raw[i]*g,rtol=5e-15,atol=1e-16),"projection or hash")
        for field,spec in ((x[i],"spectra"),(raw[i],"visible_spectra")):
            require(field[0,0]==0 and not field[64].any() and not field[:,64].any(),"coarse support")
            old = arrays[spec][i]
            rem = full_spectrum(field)-old
            err = np.linalg.norm(rem,axis=1)/np.linalg.norm(old,axis=1)
            largest = max(largest,float(err.max()))
    require(largest<1e-12,"cache spectrum")
    with np.load(folder/"final.npz",allow_pickle=False) as f:
        w,m = f["w"],f["monitor"]
    require(int(m[0])==info["rhs"] and w.shape==(1024,513),"terminal state")
    if info["status"]=="complete":
        end = info["trace"][-1]
        require(m[1]==2**63-1 and array_id(w)==end["native_id"] and np.isfinite(w).all()
                and w[0,0]==0 and not w[512].any() and not w[:,512].any(),"terminal digest/support")
        close(math.sqrt(m[2:].view(float)[0]),end["max_spectral_peak"],"peak")
        old = arrays["native_spectra"][-1]
        err = np.linalg.norm(full_spectrum(w)-old,axis=1)/np.linalg.norm(old,axis=1)
        require(err.max()<1e-12,"terminal native spectrum")
        largest = max(largest,float(err.max()))
        z = np.fft.fft2(np.fft.irfft2(w,norm="forward"),norm="forward")
        k = np.fft.fftfreq(1024,1/1024)
        kx,ky = k[None,:],k[:,None]
        high = np.maximum(abs(kx),abs(ky))>=384
        mag = abs(z)**2
        close(mag[high].sum()/mag.sum(),end["native"]["outer_Z_fraction"],"terminal outer fraction")
        psi = z/np.maximum(kx**2+ky**2,1)
        u,v = (np.fft.ifft2(1j*a*psi,norm="forward").real for a in (ky,-kx))
        close(np.max(np.hypot(u,v)),end["native"]["vmax"],"terminal velocity norm")
    return largest


def verify(name,cache=None):
    info,marker,arrays = load_archive(name)
    initial(info)
    structure(name,info,arrays)
    diagnostics(info,arrays)
    result = dict(name=name,status=info["status"],steps=info["attempted"],rhs=info["rhs"],
                  valid_rows=info["valid_rows"],warnings=len(info["warnings"]),
                  sigma=info["max_native_sigma"],outer=info["max_native_outer_Z_fraction"],
                  defect=info["max_abs_budget_defect"],gpu_s=info["gpu_s"])
    if cache is not None:
        result["max_cache_error"] = verify_cache(cache/"reference50"/"rk"/name,info,marker,arrays)
    return result


def compare_audit():
    report = read(DATA/"comparisons.json")
    require(report["source_sha256"]==digest(HERE/"compare.py") and
            all(digest(DATA/k)==h for k,h in report["files"].items()),"changed comparison files")
    inst = list(csv.DictReader((DATA/"compare_times.csv").read_text().splitlines()))
    avg = list(csv.DictReader((DATA/"compare_avg.csv").read_text().splitlines()))
    require(len(inst)==108 and len(avg)==18,"incomplete comparisons")
    for j in STARTS:
        a,_,x = load_archive(f"check-{j:02d}-main")
        b,_,y = load_archive(f"check-{j:02d}-half")
        r = next(item for item in report["rows"] if item["frame"]==j)
        require(r["records"]=={"rk4":a["id"],"rk4half":b["id"]}
                and r["field_ids"]==dict(ab2=a["original_reference_id"],ab2half=a["refined_id"],
                                        rk4=a["field_stack_id"],rk4half=b["field_stack_id"]),
                "wrong samples in comparison")
        for data in (inst,avg):
            rows = [e for e in data if int(e["frame"])==j and e["numerator"]=="rk4"
                    and e["denominator"]=="rk4half"]
            require(len(rows)==(6 if data is inst else 1),"missing RK4 pair")
            for i,item in enumerate(rows):
                f = lambda z:z["spectra"][i] if data is inst else np.average(
                    z["spectra"],axis=0,weights=[1,2,2,2,2,1])
                p,q = f(x),f(y)
                for k,field in enumerate(("E","Z")):
                    u,v = p[k,1:65],q[k,1:65]
                    error = math.sqrt(math.fsum((u-v)**2)/math.fsum(v**2))
                    close(error,float(item[field]),"RK4 time-discretization comparison",1e-15)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--require-all",action="store_true")
    opts = parser.parse_args()
    compare_audit()
    for case in (*CHECKS,PROBE,*LARGE):
        if opts.require_all or case in CHECKS or (DATA/(case+".complete.json")).exists():
            print(verify(case,opts.cache),flush=True)
