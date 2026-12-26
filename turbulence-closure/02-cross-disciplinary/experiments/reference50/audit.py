"""Read-only checks. No GPU imports, integration, or model calls."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE/"data"
SHORT = HERE.parent/"rollout"
SOURCE = "fc4a690c1b92ab1cd8fb7d3caa48a3949ebdb3f39fd44f43670326c88f442ffe"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def array_id(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def read(p):
    return json.loads(p.read_text())


def require(ok,message):
    if not ok:
        raise ValueError(message)


def close(a,b,label,tol=2e-12):
    require(math.isclose(a,b,rel_tol=2e-12,abs_tol=tol),f"{label}: {a} != {b}")


def full_spectrum(y):
    # Recompute with the full complex FFT and explicit conjugate modes.
    raw = np.fft.irfft2(y,norm="forward")
    z = np.fft.fft2(raw,norm="forward")
    k = np.fft.fftfreq(len(z),1/len(z))
    q = k[:,None]**2+k[None,:]**2
    shell = np.floor(np.sqrt(q)+.5).astype(int)
    mag = np.abs(z)**2*.5
    return np.stack([np.bincount(shell.ravel(),weights=a.ravel())
                     for a in (mag/np.maximum(q,1.),mag)])


def cache_audit(directory,marker,meta,arrays):
    available = meta["valid_rows"]
    expected = meta["steps"]//meta["gap"]+1
    values = {}
    for name in ("visible","filtered"):
        path = directory/(name+".npy")
        require(digest(path)==marker["scratch_sha256"][name],"field cache file digest")
        full = np.load(path,allow_pickle=False,mmap_mode="r")
        require(full.shape==(expected,128,65) and full.dtype==np.complex128,"field shape")
        values[name] = full[:available]
    raw,x = values["visible"],values["filtered"]
    require(array_id(raw)==meta["visible_stack_id"] and array_id(x)==meta["field_stack_id"],
            "field stack digest")
    q = np.fft.fftfreq(128,1/128)[:,None]**2+np.arange(65,dtype=float)**2
    response = np.exp(-(4*np.pi/128)**2*q/24)
    oldfile = SHORT/"tmp"/"holdout"/(meta["original_id"]+".npy")
    old = None
    if oldfile.exists():
        old = np.load(oldfile,allow_pickle=False)
        require(array_id(old)==meta["original_reference_id"],"original reference stack")
    max_relative = 0.
    for j,row in enumerate(meta["trace"]):
        require(array_id(x[j])==row["field_id"] and array_id(raw[j])==row["visible_id"],
                "individual field digest")
        require(np.allclose(x[j],raw[j]*response,rtol=5e-15,atol=1e-16),"filter mismatch")
        for field,key in ((x[j],"spectra"),(raw[j],"visible_spectra")):
            require(field[0,0]==0 and not field[64].any() and not field[:,64].any(),"band support")
            reconstructed = full_spectrum(field)
            expected = arrays[key][j]
            err = np.linalg.norm(reconstructed-expected,axis=1)/np.linalg.norm(expected,axis=1)
            max_relative = max(max_relative,float(err.max()))
        if old is not None and row["step"]<=2000:
            source = old[row["step"]//400]
            x1, x2 = (np.fft.irfft2(v,norm="forward") for v in (x[j],source))
            rel = np.linalg.norm(x1-x2)/np.linalg.norm(x2)
            require(rel<1e-10,"archived field disagreement")
            stored = row["short_comparison"]["relative_field"]
            if stored is not None:
                close(stored,rel,"archived field norm",1e-14)
    require(max_relative<1e-12,"full spectrum mismatch")
    return max_relative


def verify(name,work=None):
    marker = read(DATA/(name+".complete.json"))
    info = read(DATA/(name+".json"))
    require(set(marker["files"])=={name+".json",name+".npz"},"archive contents")
    for file,d in marker["files"].items():
        require(digest(DATA/file)==d,f"hash mismatch {file}")
    signature = info["signature"]
    for source,sha in signature["sources"].items():
        require(digest(HERE/source)==sha,f"changed source {source}")
    require(info["id"]==marker["id"] and info["spectra_sha256"]==marker["files"][name+".npz"],
            "provenance mismatch")
    require(signature["file_sha256"]==SOURCE and signature["protocol"]=="faac7e4",
            "input file or protocol mismatch")
    require(info["frame"] in (0,9,19) and info["n"]==1024 and info["dt"]==.000125,
            "resolution, frame or time step changed")
    prefix = name=="validation"
    steps,gap = (2000,400) if prefix else (400000,2000)
    require((info["steps"],info["gap"])==(steps,gap),"window or sample cadence changed")
    trace = info["trace"]
    require(len(trace)==info["valid_rows"]==marker["valid_rows"] and
            info["status"]==marker["status"],"inconsistent output count")
    if info["status"]=="complete":
        require(info["attempted"]==info["executed"]==steps and len(trace)==steps//gap+1,
                "truncated trajectory")
    if prefix:
        require(info["frame"]==0 and info["validation"]["passed"] and info["probe"]["exact"]
                and info["probe"]["step"]==800 and info["probe"]["steps"]==8,"validation missing")
    else:
        require(name==f"{info['frame']:02d}-dns" and
                signature==read(DATA/"validation.json")["signature"],"unexpected production signature")
    origin = SHORT/"holdout"/f"frame_{info['frame']:02d}"
    old = read(origin/"dns.json")
    require(digest(origin/"dns.json")==info["original_dns_sha256"] and
            old["field_stack_id"]==info["original_reference_id"] and old["id"]==info["original_id"],
            "different short trajectory")
    require(trace[0]["field_id"]==old["trace"][0]["field_id"]==info["initial_field_id"],
            "different initial field")
    with np.load(DATA/(name+".npz"),allow_pickle=False) as npz:
        arrays = dict(npz)
    for key,n in (("spectra",92),("visible_spectra",92),("native_spectra",725)):
        require(arrays[key].shape==(len(trace),2,n) and np.all(np.isfinite(arrays[key]))
                and arrays[key].min()>=0.,"invalid spectra")
    defect = 0.
    for j,row in enumerate(trace):
        require(row["step"]==j*gap,"sample spacing")
        close(row["t"],j*gap*info["dt"],"sample time")
        if info["status"]=="complete":
            require(row["max_spectral_peak"]<=1e4,"failed numerical threshold")
            for key in ("energy","enstrophy"):
                require(row["filtered"][key]<=100*trace[0]["filtered"][key],"unstable magnitudes")
        if row["step"]<=2000:
            previous = old["trace"][row["step"]//400]
            mx = max(abs(x-previous["shell"][k+str(i)]) for k,s in
                     zip(("E","Z"),arrays["spectra"][j]) for i,x in enumerate(s))
            require(mx<1e-11 and mx==row["short_comparison"]["max_abs_shell"],"short spectrum")
        for ix,(key,total) in enumerate((("E","energy"),("Z","enstrophy"))):
            for group,series in (("native","native_spectra"),("filtered","spectra"),
                                 ("visible","visible_spectra")):
                close(math.fsum(arrays[series][j,ix]),row[group][total],"shell sum")
            if j:
                b = row["budget"]
                close(b["native_"+key],row["native"][total],"native total")
                rate = b[key+"_nl_step"]+b[key+"_injection"]-b[key+"_drag"]-b[key+"_visc"]
                close(rate+b[key+"_defect"],b[key+"_dt"],"discrete budget",1e-10)
                defect=max(defect,abs(b[key+"_defect"]))
    close(defect,info["max_abs_budget_defect"],"worst defect")
    if prefix:
        require(defect<1e-9,"excess validation budget residual")
    if info["status"]=="complete":
        for key in ("gpu_s","wall_s"):
            close(math.fsum(r["interval_"+key] for r in trace[1:]),info[key],key)
    result = dict(name=name,status=info["status"],samples=len(trace),attempted=info["attempted"],
                  gpu_s=info["gpu_s"],max_budget_defect=defect)
    if work is not None:
        directory = work/"reference50"/("validation" if prefix else f"frame_{info['frame']:02d}")
        result["max_cache_spectrum_relative_error"] = cache_audit(directory,marker,info,arrays)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,help="verify caches in the specified work root")
    p.add_argument("--require-all",action="store_true")
    args = p.parse_args()
    cases = ["validation",*[f"{j:02d}-dns" for j in (0,9,19)]]
    for key in cases:
        if key=="validation" or args.require_all or (DATA/(key+".complete.json")).exists():
            print(verify(key,args.cache))
