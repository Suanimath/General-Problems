"""Generate synchronized, quantized views of all public holdout frames.

No fields are fitted or scored at display precision. Every selected full-field
correlation is compared to the frozen data before quantization. The output is
a disposable local cache for build.py, not the original velocity data.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"experiments"/"public_dns"
sys.path.insert(0,str(SOURCE))
from fields import SIZES,case_samples,reference,cc,transfers,geometry
from timing import make,python_reference
from assess import raw_digest
from summarize import collect,save

METHODS=("NGM4","NGM6","LL","tight","patch","patch9","band")


def quantize(x,limit):
    return np.rint(127*np.clip(x/limit,-1,1)).astype(np.int8)


def generate(src,dns,dest,lib):
    cases,_,table,hashes=collect(src/"data/test","test")
    dest.mkdir(exist_ok=True,parents=True)
    report=[]
    for c in cases:
        n=SIZES[c]
        start=(n-128)//2
        crop=(slice(start,start+128),)*2
        kernels={m:make(lib,n,m) for m in METHODS} if lib else {}
        try:
            for j,o in case_samples(dns,c,"test",range(20)):
                if raw_digest(o)!=hashes[c,j]:
                    raise ValueError("raw input mismatch")
                w,t=reference(o,n)
                w=np.ascontiguousarray(w)
                geom=geometry(w)
                p=transfers(t,geom)[0]
                limit=np.quantile(abs(p[crop]),.99)
                if not 0.<limit<np.inf:
                    raise ValueError("degenerate color scale")
                maps={"FDNS":quantize(p[crop],limit)}
                worst=0.
                for m in METHODS:
                    fields=kernels[m](w) if lib else python_reference(w,m)
                    a=transfers(fields,geom)[0]
                    ref=table["point",m][c][j]
                    delta=abs(cc(a,p)-float(ref["pt_cc"]))
                    if not delta<1.e-8:
                        raise ArithmeticError((m,c,j,"full-resolution score changed"))
                    worst=max(worst,delta)
                    maps[m]=quantize(a[crop],limit)
                if j==0:
                    with np.load(src/f"data/diagnostics/case{c}-preview.npz",allow_pickle=False) as prev:
                        for name in set(maps)&set(prev.files):
                            if not np.array_equal(maps[name],prev[name]):
                                raise ArithmeticError((name,c,"preview and new samples disagree"))
                np.savez_compressed(dest/f"{c}-{j:02d}.npz",**maps,limit=limit)
                digest=sha256(b"".join(a.tobytes() for a in maps.values())).hexdigest()
                report.append(dict(case=c,index=j,grid=n,center_width=128,abs_p99=limit,
                                   max_cc_discrepancy=worst,display_sha256=digest))
                if not (j+1)%5:
                    print(c,j+1,"full-grid check",worst,flush=True)
        finally:
            for kernel in kernels.values():
                kernel.close()
    save(dest/"maps.csv",report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dns",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("--lib",type=Path)
    args=p.parse_args()
    generate(SOURCE,args.dns,args.cache,args.lib.resolve() if args.lib else None)
