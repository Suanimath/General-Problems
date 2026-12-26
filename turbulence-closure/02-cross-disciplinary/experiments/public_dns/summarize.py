"""Aggregate only completed raw CSV files. No model in this module."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


PRIMARY="band"
FIELDS=("pt_cc","pt_rel","pz_cc","pz_rel","t12_cc","t12_rel",
        "pt_true","pt_mean","pz_true","pz_mean","pt_rms","pt_abs",
        "res_cc","res_rel","pt_sign_match","pt_std","ref_std")
CANDIDATES=("band","patch","patch9","patch10","compact","compact10","tight")
BLOCKS=(4,1,2,5,10)
REPLICATES=50000


def save(out,rows):
    rows=list(rows)
    if not rows:
        raise ValueError(f"no rows in {out}")
    with out.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def col(a,key):
    return np.asarray([float(x[key]) for x in a])


def ratio(x,y):
    if not np.all(np.abs(y)>0):
        raise ArithmeticError("zero frame denominator")
    return x.sum()/y.sum(),np.mean(x/y)


def check_part(rows):
    for k in ("pt_cc","pt_rel","pz_cc","pz_rel","pt_mean","pt_true","pz_mean","pz_true"):
        a=col(rows,k)
        if k=="pt_cc" and rows[0]['model']=="NGM2" and rows[0]["mode"]=="point":
            if not np.isnan(a).all():
                raise ValueError("NGM2 point power correlation is undefined")
        elif not np.isfinite(a).all():
            raise ValueError(("nonfinite",k))
    return rows


def collect(path,split):
    cases=(1,2,3,4) if split=="test" else (1,3)
    ids=list(range(20)) if split=="test" else [0,1,8,20,36,52,68,84]
    groups=defaultdict(list)
    hashes={}
    for case in cases:
        for row in read(path/f"case{case}-{split}.csv"):
            if (int(row["case"]),row["split"])!=(case,split):
                raise ValueError("incorrect split")
            model,mode,idx=row["model"],row["mode"],int(row["index"])
            groups[mode,model,case].append(row)
            hash_id=(case,idx)
            if hashes.setdefault(hash_id,row["raw_sha256"])!=row["raw_sha256"]:
                raise ValueError("inconsistent source")
    data=defaultdict(dict)
    for mode,model,c in groups:
        rows=groups[mode,model,c]
        if [int(r["index"]) for r in rows]!=ids:
            raise ValueError((model,c,"missing or reordered frames"))
        data[mode,model][c]=check_part(rows)
        for key in ("pt_true","pz_true","pt_rms","ref_std"):
            if not np.array_equal(col(rows,key),col(groups[mode,"LL",c],key)):
                raise ValueError("unaligned reference")
    if any(sorted(group)!=list(cases) for group in data.values()):
        raise ValueError("inconsistent case sets")
    return cases,ids,data,hashes


def summary(cases,data):
    records=[]
    for (mode,model),sub in data.items():
        stats=[]
        for case in cases:
            rows=sub[case]
            v={k:col(rows,k).mean() for k in FIELDS}
            for f in ("pt","pz"):
                den=col(rows,f+"_true")
                num=col(rows,f+"_mean")
                v[f+"_ratio"],v[f+"_mean_ratio"]=ratio(num,den)
                v[f+"_bias"]=abs(1-v[f+"_ratio"])
                v[f+"_mae_ratio"]=np.mean(np.abs(1-num/den))
                v[f+"_min_abs_den"]=np.min(np.abs(den))
            stats.append(v)
            records.append(dict(mode=mode,model=model,case=case,frames=len(rows),**v))
        overall={k:np.mean([s[k] for s in stats]) for k in stats[0]}
        for k in ("pt_min_abs_den","pz_min_abs_den"):
            overall[k]=min(s[k] for s in stats)
        records.append(dict(mode=mode,model=model,case="macro",frames=sum(map(len,sub.values())),**overall))
    return records


def align(cases,data,mode,name,key):
    return np.array([col(data[mode,name][c],key) for c in cases])


def comparisons(cases,data):
    for mode,name in data:
        if name not in CANDIDATES:
            continue
        s=align(cases,data,mode,name,"pt_cc")
        e=align(cases,data,mode,name,"pt_rel")
        for mode2,other in data:
            if mode!=mode2 or other==name or (other=="NGM2" and mode=="point"):
                continue
            if name not in ("band","patch") and other not in ("NGM6","LL","band"):
                continue
            b=align(cases,data,mode,other,"pt_cc")
            ref_e=align(cases,data,mode,other,"pt_rel")
            for idx,case in list(enumerate(cases))+[(slice(None),"macro")]:
                dx=s[idx]-b[idx]
                de=ref_e[idx]-e[idx]
                loo=np.delete(s-b,idx,axis=0).mean() if case!="macro" else np.nan
                yield dict(mode=mode,model=name,baseline=other,case=case,
                           delta=dx.mean(),delta_min=dx.min(),delta_max=dx.max(),
                           cc_wins=int(np.sum(dx>0)),ties=int(np.sum(dx==0)),
                           frames=dx.size,rmse_drop=de.mean(),
                           rmse_pct=100*de.mean()/ref_e[idx].mean(),
                           rmse_wins=int(np.sum(de>0)),omit_this_case=loo)



def bootstrap(data):
    """Resample aligned spatial scores in circular time blocks by file."""
    rng=np.random.default_rng(260126)
    cases=(1,2,3,4)
    keys=[]
    dx=[]
    for name in CANDIDATES:
        for other in ("NGM6","LL","ADM19","TV","TV_matched","no_score","no_guard"):
            if name not in ("patch","band") and other not in ("NGM6","LL"):
                continue
            for metric in ("pt_cc","pt_rel"):
                keys.append((name,other,metric))
                d=align(cases,data,"point",name,metric)-align(cases,data,"point",other,metric)
                dx.append(d)
    # Deltas are ALWAYS candidate minus baseline, so a negative RMSE delta helps.
    dx=np.stack(dx,axis=2)
    for size in BLOCKS:
        dist=0.
        for c in range(4):
            lookup=np.mean([np.roll(dx[c],-j,axis=0) for j in range(size)],axis=0)
            starts=rng.integers(0,20,size=(REPLICATES,20//size))
            counts=np.zeros((REPLICATES,20),dtype=float)
            for j in range(starts.shape[1]):
                counts[np.arange(REPLICATES),starts[:,j]]+=1
            local=counts@lookup*(size/20)
            dist=dist+local/4
            if size==4:
                bounds=np.quantile(local,[.025,.975],axis=0)
                for j,(name,other,metric) in enumerate(keys):
                    yield dict(model=name,baseline=other,case=c+1,metric=metric,block=size,
                               delta=dx[c,:,j].mean(),low=bounds[0,j],high=bounds[1,j])
        bounds=np.quantile(dist,[.025,.975],axis=0)
        for j,(name,other,metric) in enumerate(keys):
            yield dict(model=name,baseline=other,case="macro",metric=metric,block=size,
                       delta=dx[:,:,j].mean(),low=bounds[0,j],high=bounds[1,j])


def guards(data):
    for case,rows in data["point",PRIMARY].items():
        n=128 if case<=2 else 512
        e,z,mu,nu=(col(rows,k) for k in ("e","z","mu","nu"))
        yield dict(case=case,frames=len(rows),mu_mean=mu.mean(),mu_min=mu.min(),
                   mu_max=mu.max(),mu_capped=int((mu>=.75).sum()),
                   guard_active=int((nu>0).sum()),nu_min=nu.min(),nu_mean=nu.mean(),
                   nu_max=nu.max(),max_e=e.max(),max_z=z.max(),
                   max_cone=np.max(n*n*e-z),max_curl_error=col(rows,"curl_error").max())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--split",choices=("train","test"),default="test")
    a=p.parse_args()
    cases,ids,data,hashes=collect(a.raw,a.split)
    a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/"summary.csv",summary(cases,data))
    save(a.out/"paired.csv",comparisons(cases,data))
    save(a.out/"guards.csv",guards(data))
    if a.split=="test":
        save(a.out/"intervals.csv",bootstrap(data))
    print("Cases",cases,"frames",len(hashes),"unique",len(set(hashes.values())),
          "model / protocol combinations",len(data))


if __name__=="__main__":
    main()
