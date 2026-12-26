"""Recreate both calibration tables from the half-records, including prior controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from lattice import SUBSETS,HERE,FIT,TRANSPORT,read,load
from identify import collect,digest,save

GROUPS=(("kf",64,490),("case1",128,100))


def fingerprints(base,hashes):
    if not hashes or any(digest(base/file)!=value for file,value in hashes.items()):
        raise ValueError("recorded file mismatch")


def recompute(folder=FIT):
    context=json.loads((folder/"provenance.json").read_text())
    fingerprints(HERE,context["code"])
    fingerprints(TRANSPORT,context["shared"])
    fingerprints(folder,context["files"])
    tests=read(folder/"validation.csv")
    fits=read(folder/"calibration.csv")
    if len(fits)!=2 or len(tests)!=18:
        raise ValueError("missing fits or validations")
    if any(not 0.<=float(r[k])<=1.e-11 for r in tests for k in ("field","moments")):
        raise ArithmeticError("unverified moment or field")
    rows=[];diagnostics=[];checks=[]
    with np.load(folder/"moments.npz",allow_pickle=False) as z:
        if set(z.files)!={src+"_"+s for src,_,_ in GROUPS for s in SUBSETS}:
            raise ValueError("incomplete calibration records")
        for src,n,length in GROUPS:
            [cost]=[r for r in fits if r["src"]==src]
            if (int(cost["states"])!=length or int(cost["n"])!=n or
                any(not float(cost[k])>0. for k in ("total_s","units","device_s","fit_s"))):
                raise ArithmeticError("bad calibration provenance")
            validation={(r["subset"],int(r["index"])) for r in tests if
                r["src"]==src and int(r["n"])==n}
            if validation!={(s,i) for s in SUBSETS for i in (0,length//2,length-int(cost["batch"]))}:
                raise ArithmeticError("missing comparisons")
            parts={s:z[src+"_"+s] for s in SUBSETS}
            k=n//2
            if any(x.shape!=(2,9,k+1,k+1) or not np.isfinite(x).all() for x in parts.values()):
                raise ValueError("bad moment arrays")
            layer,details=collect(src,n,parts)
            rows.extend(layer);diagnostics.extend(details)
            for method in ("joint","flux"):
                old=load(src,n,method)
                ref={"gain":old.gain,"extra":old.extra}
                observed=[r for r in layer if r["method"]==method and r["subset"]=="bare"]
                if method=="joint":
                    ang=[r for r in read(TRANSPORT/"fit"/"angular.csv") if
                      r["source"]==src and int(r["n"])==n and r["method"]=="joint"]
                    if [int(r["normal"]) for r in ang]!=list(range(k)):
                        raise ValueError("missing angular profile")
                    ref.update({v:np.array([float(r[v]) for r in ang]) for v in ("center","slope")})
                for name,x in ref.items():
                    y=np.array([float(r[name]) for r in observed[:-1]])
                    err=float(np.max(abs(x-y)))
                    if not err<=1.e-9:
                        raise ValueError((src,n,method,name,err))
                    checks.append(dict(src=src,n=n,method=method,field=name,max_abs=err))
    with TemporaryDirectory() as tmp:
        for name,records in (("check",diagnostics),("layers",rows)):
            f=Path(tmp)/(name+".csv")
            save(f,records)
            # Floating point roundoff may differ slightly between FFT/NumPy builds.
            saved=read(folder/f.name)
            for a,b in zip(read(f),saved,strict=True):
                if a.keys()!=b.keys():
                    raise ValueError("calibration schema")
                for k in a:
                    if a[k]!=b[k] and not np.isclose(float(a[k]),float(b[k]),atol=1.e-13,rtol=1.e-10):
                        raise ArithmeticError((name,k,a[k],b[k]))
    return checks


if __name__=="__main__":
    checks=recompute()
    print("recomputed",len(checks),"controls, max difference",max(r["max_abs"] for r in checks))
    print(json.dumps(checks,indent=1))
