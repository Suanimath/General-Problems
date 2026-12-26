"""Build the standalone research report entirely from the checked project archives."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
DIR=Path(__file__).resolve().parent
BASE=DIR.parent
EX=BASE/"experiments"
P=EX/"public_dns"
K=EX/"kf256"
C=EX/"climate"
S=EX/"sweep"
sys.path.insert(0,str(K))
from paired import paired
from run_kf import digest

MAPS=("FDNS","NGM4","NGM6","LL","tight","patch","patch9","band")
FIRST=("steady64","steady32","wide64","wide32","stress64","stress32","margin64")
SECOND=("pressure","late","revisit")
SCORES=("log_E","d_E","d_Z","energy_abs","enstrophy_abs","energy_drift_abs","enstrophy_drift_abs","omega1")


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def decimal(x,points=9):
    if x in ("",None):
        return None
    if not np.isfinite(float(x)):
        raise ValueError("non-finite published value")
    return round(float(x),points)


def vector(r,keys):
    return [decimal(r[k]) for k in keys]


def maps(cache):
    manifest=rows(DIR/"maps.csv")
    if manifest!=rows(cache/"maps.csv") or len(manifest)!=80:
        raise ValueError("different display records")
    scores={}
    for i in range(1,5):
        for r in rows(P/f"data/test/case{i}-test.csv"):
            if r["mode"]=="point" and r["model"] in MAPS:
                scores[i,int(r["index"]),r["model"]]=vector(r,("pt_cc","pt_rel","pt_sign_match"))
    if len(scores)!=560:
        raise ValueError("incomplete scores")
    frames=[]
    for t,r in enumerate(manifest):
        c,j=int(r["case"]),int(r["index"])
        if (c-1)*20+j!=t:
            raise ValueError("display order")
        with np.load(cache/f"{c}-{j:02d}.npz",allow_pickle=False) as a:
            if float(a["limit"])!=float(r["abs_p99"]):
                raise ValueError("display scale changed")
            values=[a[key] for key in MAPS]
            if any(v.shape!=(128,128) or v.dtype!=np.int8 for v in values):
                raise ValueError("display shape")
            data=b"".join(v.tobytes() for v in values)
        if hashlib.sha256(data).hexdigest()!=r["display_sha256"]:
            raise ValueError("display checksum")
        payload=base64.b64encode(zlib.compress(data,9)).decode()
        frames.append(dict(n=int(r["grid"]),limit=float(r["abs_p99"]),
                     scores={k:scores[c,j,k] for k in MAPS[1:]},image=payload))
    costs={size:{} for size in (128,512)}
    for r in rows(P/"tables/test/cost.csv"):
        if r["mode"]=="point" and r["model"] in MAPS:
            costs[int(r["n"])][r["model"]]=decimal(r["cpu_ms"])
    for r in rows(P/"tables/test/summary.csv"):
        m=r["model"]
        if r["mode"]!="point" or m not in MAPS or r["case"]!="macro":
            continue
        for i,k in enumerate(("pt_cc","pt_rel","pt_sign_match")):
            if abs(np.mean([f["scores"][m][i] for f in frames])-float(r[k]))>1.e-8:
                raise ArithmeticError((m,k,"inconsistent summaries"))
    return dict(order=MAPS,frames=frames,cost=costs)


def short():
    d=K/"data"
    scores=[r for r in rows(d/"short_summary.csv") if r["steps"]=="190" and
            r["metric"]=="vorticity" and r["h"] in ("1","5")]
    out={}
    for r in rows(d/"short_budget.csv"):
        if r["steps"]!="190":
            continue
        n,m=r["n"],r["model"]
        points={v["h"]:decimal(v["mean"]) for v in scores if v["model"]==m and v["n"]==n}
        out.setdefault(n,{})[m]=dict(first=points["1"],last=points["5"],wall=decimal(r["wall_s"]),
                       device=decimal(r["device_s"]),work=decimal(r["fft_units"]),fail=int(r["failures"]))
    return out


def cohort(key):
    extra=key in SECOND
    directory=S if extra else C
    folder=directory/"results"/key
    seal=json.loads((folder/"complete.json").read_text())
    for f,h in seal["data"].items():
        if digest(folder/f)!=h:
            raise ValueError((key,f,"seal mismatch"))
    raw=json.loads((folder/"run.json").read_text())
    c=raw["config"]["window"] if extra else raw["condition"]
    n=c["n"]
    count=c.get("count",30)
    offset=c.get("first",0)
    plan=raw["config"] if extra else raw
    main=plan["primary"] if extra else ("fast" if c["origin"] else "wave")
    cost={r["tag"]:r for r in rows(folder/"cost.csv")}
    means={r["tag"]:r for r in rows(folder/"means.csv")}
    by={r["tag"]:r for r in plan["jobs"]}
    records=rows(folder/"scores.csv")
    extra_plans=[r for f in sorted(folder.glob("setup-resume*.csv")) for r in rows(f)]
    extra_plans.extend(r for f in sorted(folder.glob("resume-*.csv")) for r in rows(f))
    path=folder/"statistics.npz"
    if digest(path)!=(folder/"statistics.sha256").read_text().split()[0]:
        raise ValueError("damaged spectral reductions")
    meta={}
    shells={}
    values={}
    pairs={}
    with np.load(path,allow_pickle=False) as saved:
        for m in ("public",*cost):
            a=saved[m+"_spectrum"][:,0] if extra else saved[m+"_shells"]
            e=a[:,0,1:n//2+1]
            if len(e)!=count:
                raise ValueError("wrong trajectory count")
            shells[m]=[[float("%.8g"%x) for x in s] if np.isfinite(s).all() else None for s in e]
            if m=="public":
                continue
            vals=sorted([v for v in records if v["tag"]==m],key=lambda r:int(r["trajectory"]))
            if [int(r["trajectory"]) for r in vals]!=list(range(offset,offset+count)):
                raise ValueError("different tracks")
            metrics=np.array([[float(r[k]) if r[k] else np.nan for k in SCORES] for r in vals])
            valid=np.isfinite(metrics[:,0])
            if int(valid.sum())!=int(means[m]["successes"]) or not np.array_equal(valid,np.isfinite(e).all(axis=1)):
                raise ValueError("status mismatch")
            if valid.any():
                np.testing.assert_allclose(metrics[valid].mean(axis=0),vector(means[m],SCORES),
                                            rtol=1.e-7,atol=1.e-8)
            values[m]=metrics
            pay=cost[m]
            meta[m]=dict(wall=float(pay["wall_s"]),device=float(pay["device_s"]),
              work=float(pay["fft_units"]),job=float(pay["job_s"]),k=by[m]["k"],
              restart=sum(float(r["setup_s"]) for r in extra_plans if r["tag"]==m),
              pulse=by[m].get("pulse",0),native=int(pay.get("native",n)),
              model=by[m]["model"],method=by[m].get("family",by[m].get("mode")),
              ok=int(valid.sum()),scale=decimal(means[m]["min_factor"]),
              projects=int(means[m]["projects" if extra else "projections"]),
              scores=vector(means[m],SCORES))
    # Same paired bootstrap as the frozen scoring scripts. Cross-check every
    # archived primary pair and also supply post hoc comparisons for exploration.
    direct={(r["tag"],r["base"]):r for r in rows(folder/"pairs.csv") if r["metric"]=="log_E"}
    for m in cost:
        pairs[m]={}
        for b in cost:
            if m==b:
                continue
            a,y=values[m],values[b]
            joint=np.isfinite(a[:,0])&np.isfinite(y[:,0])
            if not joint.any():
                continue
            u,v=a[joint],y[joint]
            z=paired(u[:,0],v[:,0])
            if (m,b) in direct:
                r=direct[m,b]
                for k in ("gain","low","high","wins","candidate","reference"):
                    if abs(float(r[k])-z[k])>5e-12:
                        raise ArithmeticError((m,b,k))
            pairs[m][b]=dict(n=len(u),low=decimal(z["low"]),high=decimal(z["high"]),
                   wins=int(z["wins"]),a=np.round(u.mean(axis=0),9).tolist(),
                   b=np.round(v.mean(axis=0),9).tolist())
    return dict(n=n,count=count,cells=c["cells"],origin=c["origin"],burn=c["burn"],horizon=c["horizon"],
                main=main,base="ngm6",meta=meta,shells=shells,pairs=pairs,
                path=str(folder.relative_to(BASE)),primary=plan.get("comparators",["ngm6"]))


def build(cache,out,keys):
    data={"long":{k:cohort(k) for k in keys},"short":short(),"atlas":maps(cache)}
    encoded=json.dumps(data,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    template=(DIR/"page.html").read_text()
    for key,file in (("STYLE","theme.css"),("SCRIPT","view.js")):
        template=template.replace("<!--"+key+"-->",(DIR/file).read_text().strip())
    if template.count("<!--DATA-->")!=1:
        raise ValueError("data slot")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(template.replace("<!--DATA-->",encoded))
    print(out,round(out.stat().st_size/2**20,2),"MiB",digest(out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cache",type=Path)
    p.add_argument("--out",type=Path,default=BASE/"evidence.html")
    p.add_argument("--keys",nargs="+",default=list(FIRST)+
                   [k for k in SECOND if (S/"results"/k/"statistics.sha256").is_file()])
    args=p.parse_args()
    build(**vars(args))
