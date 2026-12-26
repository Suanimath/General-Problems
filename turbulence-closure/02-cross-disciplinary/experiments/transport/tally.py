"""Predeclared contrasts, paired uncertainty and all-method budget frontiers."""
from argparse import ArgumentParser
from math import ceil,floor
from pathlib import Path
import numpy as np
from contract import HERE,KEYS,participants,save,read,digest
from release import verify
from reader import pack
from assess_sweep import comparisons,summarize,costs,clock_ratio,ranking
from score_extended import outcomes,compare,verify_arrays
from metrics_long import signed_rates
from paired import paired,weights
from blocks import PRIMARY,multiplicities


def interval(x,ok,level,ordered):
    """Track bootstrap or fixed-order moving-block bootstrap when frames may correlate."""
    if not ok.any():
        return None,None
    if ordered:
        draws=multiplicities(len(x),PRIMARY)
        n=draws@ok
        y=(draws@np.where(ok,x,0.))[n>0]/n[n>0]
    else:
        y=weights(int(ok.sum()))@x[ok]
    return tuple(np.quantile(y,[(1.-level)/2.,(1.+level)/2.]))


def risks(c,f,g):
    result=signed_rates(f,g)
    if c.src=="case1":
        lower,upper=interval(g.astype(float)-f,np.ones(c.count,bool),.95,True)
        result.update(failure_low=lower,failure_high=upper)
    return result


def decision(c,m,b,costs,scores,fail):
    """Accuracy is explicitly conditional if there are any failures."""
    f,g=fail[m],fail[b]
    mask=~(f|g)&np.isfinite(scores[m]["log_E"])&np.isfinite(scores[b]["log_E"])
    stats=risks(c,f,g)
    diff=scores[b]["log_E"]-scores[m]["log_E"]
    data=paired(scores[m]["log_E"][mask],scores[b]["log_E"][mask]) if mask.any() else {}
    ordered=c.src=="case1"
    lower,upper=interval(diff,mask,.95,ordered)
    low,high=interval(diff,mask,.975,ordered)
    ok=np.ones(c.count,bool)
    f_lo,f_hi=interval(g.astype(float)-f,ok,.975,ordered)
    ratio={k+"_ratio":costs[m][k]/costs[b][k] for k in
              ("fft_units","wall_s","device_s","full_charge","job_s")}
    within=all(ratio[k+"_ratio"]<=1. for k in ("fft_units","wall_s","device_s"))
    common=bool(mask.any() and low>0.)
    stable=bool(not f.any() and g.any() and stats["exact_two_sided"]<.025)
    mark=bool(c.name=="extended" and b in ("ngm6","jh"))
    return dict(tag=m,base=b,registered=mark,common=int(mask.sum()),all_paired=bool(mask.all()),
            candidate=data.get("candidate"),reference=data.get("reference"),
            reduction_pct=data.get("reduction_pct"),gained=data.get("gain"),
            better=data.get("wins"),worse=data.get("losses"),
            low95=lower,high95=upper,low975=low,high975=high,**stats,
            fewer_low975=f_lo,fewer_high975=f_hi,**ratio,within=within,
            conservative=within and ratio["full_charge_ratio"]<=1.,
            within_with_setup=within and ratio["job_s_ratio"]<=1.,
            meets_joint=mark and within and common and stable)


def affordable(fixed,savings):
    """Positive integer n such that fixed <= n*savings. Blank end means unbounded."""
    if savings>0:
        return max(1,ceil(fixed/savings)),None
    if fixed>savings:
        return None,None
    return 1,floor(fixed/savings) if savings<0 else None


def amortize(c,out,jobs,cfg,resources):
    # Charge the complete three-closure calibration to every selected
    # candidate and zero training time to its comparator (conservative).
    [r]=[v for v in read(HERE/"fit"/"calibration_cost.csv")
                if v["src"]==c.src and int(v["n"])==c.n]
    offline=float(r["total_s"])
    units=float(r["units"])
    rows=[]
    for m in cfg["detail"]:
        j=jobs[m]
        needs=bool(j.main and j.main.method in ("joint","line","flux","positive","ring","jh"))
        numerator=resources[m]
        setup=numerator["setup_s"]
        for b,base in resources.items():
            if m==b:
                continue
            wall=numerator["wall_s"]
            count=numerator["fft_units"]
            fixed=setup+needs*offline
            d=base["wall_s"]-wall
            t=base["fft_units"]-count
            first,stop=affordable(fixed-base["setup_s"],d)
            begin,end=affordable(needs*units,t)
            rows.append(dict(tag=m,base=b,offline_s=needs*offline,solver_s=wall,
               job_s=setup+wall,with_fit_s=fixed+wall,base_job_s=base["job_s"],
               cold_ratio=(fixed+wall)/base["job_s"],
               with_fit_fft=count+needs*units,base_fft=base["fft_units"],
               first_wall=first,last_wall=stop,batches_wall=first if stop is None else None,
               first_fft=begin,last_fft=end,batches_fft=begin if end is None else None))
    save(out/"amortized.csv",rows)


def frontier(c,out,jobs,scores,resources,fail):
    """Nondominated fully surviving deployments, independent of a chosen baseline."""
    values={}
    columns=("wall_s","device_s","fft_units")
    for m in jobs:
        if fail[m].any():
            continue
        err=scores[m]["log_E"]
        if np.isfinite(err).any():
            values[m]=np.array([resources[m][x] for x in columns]+[np.nanmean(err)])
    rows=[]
    for m in jobs:
        a=resources[m]
        q=np.array([a[k] for k in columns])
        eligible=sorted(((x[3],k) for k,x in values.items() if np.all(x[:3]<=q)),
                        key=lambda z:(z[0],*values[z[1]][:3],z[1]))
        better=[b for e,b in eligible if b!=m and (m not in values or
                (e<=values[m][3] and np.any(values[b]<values[m])))]
        rows.append(dict(tag=m,successful=int(c.count-fail[m].sum()),
              scored=int(np.isfinite(scores[m]["log_E"]).sum()),
              log_E=values[m][-1] if m in values else None,
              **{k:a[k] for k in columns},n_available=len(eligible),
              best_within=eligible[0][1] if eligible else None,
              best_error=eligible[0][0] if eligible else None,
              better=" ".join(better),frontier=m in values and not better))
    save(out/"frontier.csv",rows)


def high_tables(c,dst,jobs,cfg,records,resources,times):
    """Same frame IDs and missing-reference logic as the preceding high-Re study."""
    path=dst/"statistics.npz"
    if digest(path)!=(dst/"statistics.sha256").read_text().split()[0]:
        raise ValueError("changed reduced data")
    data={}
    failed={}
    good={}
    with np.load(path,allow_pickle=False) as z:
        available=z["available"]
        if available.dtype!=np.bool_ or available.shape!=(c.count,):
            raise ValueError("missing reference mask")
        for key in ("public",*jobs):
            name="dns" if key=="public" else key
            if name=="dns":
                good[name]=available.copy()
            else:
                failed[name]=np.array([int(v["failed_step"])>0 for v in records[name]])
                good[name]=available&~failed[name]
            sp=z[key+"_spectrum"][:,0]
            st=z[key+"_moments"]
            short=z[key+"_first"]
            verify_arrays(sp,st,short,good[name])
            data.update({name+"_shells":sp,name+"_moments":st,name+"_short":short})
    scores,rows,group,pooled=outcomes(c,data,good,records)
    pairs,sensitivity=[],[]
    if any((good[m]&good[b]).any() for m in cfg["detail"] for b in jobs if b!=m):
        pairs,sensitivity=compare(scores,good,jobs,choices=cfg["detail"])
    survival=[]
    for m,j in jobs.items():
        for b,h in jobs.items():
            if b==m:
                continue
            a=dict(tag=m,base=b,available=int(available.sum()),
                common=int((good[m]&good[b]).sum()),**costs(resources[m],resources[b]),
                **risks(c,failed[m],failed[b]),wall_lo=None,wall_hi=None)
            if m in cfg["detail"]:
                a.update(clock_ratio(j,h,times[m],times[b]))
            survival.append(a)
    for key,res in (("cost",list(resources.values())),("scores",rows),("means",group),
                     ("pooled",pooled),("pairs",pairs),("survival",survival),
                     ("block_pairs",sensitivity)):
        if res:
            save(dst/(key+".csv"),res)
        else:
            (dst/(key+".csv")).write_text("tag,base,cohort,metric,common,gain,block,low,high\n")
    return scores,failed


def compare_kf(dst,c,jobs,cfg,resources,times,scores,fail):
    if any((~(fail[m]|fail[b])).any() for m in jobs for b in jobs if b!=m):
        comparisons(dst,c,jobs,cfg,resources,times,scores,fail)
        return
    # The frozen second-round scorer expects at least one identifiable pair.
    # Keep the full deployment ledger even when all pairwise scores are missing.
    out=[]
    for m,j in jobs.items():
        for b,k in jobs.items():
            if m==b:
                continue
            f,g=fail[m],fail[b]
            r=dict(tag=m,base=b,primary=m==cfg["primary"] and b in cfg["comparators"],
                   common=0,**risks(c,f,g),**costs(resources[m],resources[b]),
                   **ranking(scores[m]["log_E"],scores[b]["log_E"],f,g),
                   wall_lo=None,wall_hi=None)
            if m in cfg["detail"]:
                r.update(clock_ratio(j,k,times[m],times[b]))
            out.append(r)
    save(dst/"survival.csv",out)
    (dst/"pairs.csv").write_text("tag,base,primary,metric,n_pairs,candidate,reference,gain,"
                           "reduction_pct,low,high,wins,ties,losses,minimum,maximum\n")


def main(out,keys,root,cache):
    if bool(root)!=bool(cache):
        raise ValueError("supply both raw and forecast roots")
    for key in keys:
        c=KEYS[key]
        jobs,cfg=participants(c)
        dst=out/key
        header,records,resources,times=verify(dst,c,jobs,cfg)
        if root:
            pack(root,c,dst,cache/key,header,records,times,jobs)
        if c.src=="case1":
            scores,fail=high_tables(c,dst,jobs,cfg,records,resources,times)
        else:
            scores,fail=summarize(c,dst,jobs,records,resources)
            compare_kf(dst,c,jobs,cfg,resources,times,scores,fail)
        rows=[decision(c,cfg["primary"],b,resources,scores,fail) for b in jobs if b!=cfg["primary"]]
        save(dst/"decision.csv",rows)
        amortize(c,dst,jobs,cfg,resources)
        frontier(c,dst,jobs,scores,resources,fail)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--keys",nargs="+",choices=KEYS,default=list(KEYS))
    p.add_argument("--root",type=Path)
    p.add_argument("--cache",type=Path)
    main(**vars(p.parse_args()))
