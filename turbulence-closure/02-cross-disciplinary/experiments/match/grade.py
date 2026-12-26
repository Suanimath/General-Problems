"""Reconstruct archive means, interpolation sensitivity and paired costs."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from rules import H,CASES,array_id,digest,save,OPERATIONS,step_count
from competition_set import required,load_input
from records import locked,health_blocks,require
from cohort import OrderedStream,verified_info,iter_trajectories
from competition import FullGrid,raw_source
from metrics_long import describe,distance,LOSSES
from assess_sweep import observed,recovered,reduce_group,summarize
from paired import paired,trap
from tally import compare_kf,decision,frontier,amortize


def truth(c,work,spool,header):
    full=FullGrid(c.n,c.cells)
    if c.split=="test":
        source,sha=raw_source(work/"kf",c)
        require(sha==header["source"],"test source changed")
        return observed(source,c,full)
    audit=verified_info(work,spool)
    require(audit["npy_sha256"]==header["source"],"unverified reserve member")
    stream=OrderedStream(iter_trajectories(work,spool))
    data,rows=observed(stream,c,full)
    stream.finish(c)
    require([r["sha"] for r in rows]==audit["trajectory_sha256"],"wrong trajectory")
    return data,rows


def first_true(a):
    """1-based observation indices. Zero denotes no exceedance."""
    return np.where(np.any(a,axis=0),1+np.argmax(a,axis=0),0)


def stricter(c,j,records,f):
    output=[]
    for r,when in zip(records,f,strict=True):
        y=dict(r)
        native=int(r["failed_step"])
        y.update(native_step=native,first_over=int(when))
        if when and (not native or j.steps(when)<native):
            y.update(failed_step=j.steps(when),failed_time=when*H)
        output.append(y)
    return output


def reduce_even(c,sp,ok):
    """Only even relative times. No interpolated LI observations."""
    out=np.full(sp.shape[1:],np.nan)
    out[ok]=trap(sp[c.burn+c.burn%2:c.horizon+1:2,ok])
    return out


def pack(c,header,jobs,tracks,clocks,dst,work,spool,inputs,cache):
    w,ids,sha=load_input(inputs if c.split=="train" else work/"kf",c)
    require(header["source"]==sha and ids==header["ids"] and
            array_id(w)==header["input"],"incorrect starts")
    actual,raw=truth(c,work,spool,header)
    save(dst/"reference.csv",raw)
    observed_input=cache/"reference_inputs.npz"
    np.savez_compressed(observed_input,initial=w,first=actual[2],shells=actual[0],moments=actual[1])
    (dst/"reference_inputs.sha256").write_text(digest(observed_input)+"  reference_inputs.npz\n")
    init=describe(w)
    for q,y in zip(init,actual[:2],strict=True):
        require(np.allclose(q,y[0],rtol=1.e-12,atol=1.e-14),"initial summaries do not match")
    pack={}
    for tag in ("public",*jobs):
        ok=np.ones(c.count,bool)
        first=np.zeros(c.count,int)
        if tag=="public":
            spectrum,statistics,one=actual
        else:
            j=jobs[tag]
            a=tracks[tag]
            timing=clocks[tag]
            spectrum,statistics,one=recovered(cache,c,j,a,timing,init)
            masks,delta=health_blocks(c,j,a,timing,cache,w)
            q=statistics[1:,:,:2]/init[1][None,:,:2]
            require(np.array_equal(masks,np.any((q>100.)|(q<=0),axis=-1)),"envelope mismatch")
            first=first_true(masks)
            ok=(first==0)&np.array([not int(r["failed_step"]) for r in a])
            if tag=="li":
                pack["worst_roundoff"]=np.array(delta)
        parts=reduce_group(spectrum,statistics,one,actual[2],ok,c)
        parts.update(even=reduce_even(c,spectrum,ok),first_over=first)
        pack.update({tag+"_"+k:a for k,a in parts.items()})
        print(c.name,tag,int(ok.sum()),flush=True)
    path=dst/"statistics.npz"
    np.savez_compressed(path,**pack)
    (dst/"statistics.sha256").write_text(digest(path)+"  statistics.npz\n")


def second_grid(c,dst,data,fail):
    rows=[]
    pairs=[]
    stats={}
    ok={}
    for name,f in fail.items():
        a=data[name+"_even"]
        active=~f
        require(np.isfinite(a[active]).all() and np.isnan(a[f]).all(),"inconsistent even samples")
        scores=distance(a,data["public_even"],c.n)
        stats[name]=scores
        ok[name]=active
        for i in c.ids():
            rows.append(dict(tag=name,trajectory=i,success=bool(active[i]),
                **{k:scores[i,n] if active[i] else None for n,k in enumerate(LOSSES)}))
    save(dst/"even.csv",rows)
    fields=list(paired([0.],[1.]))
    for left in fail:
        if left=="public":
            continue
        for right in fail:
            if right in ("public",left):
                continue
            live=ok[left]&ok[right]
            for i,key in enumerate(LOSSES):
                d=(paired(stats[left][live,i],stats[right][live,i]) if live.any()
                   else {k:0 if k=="n_pairs" else None for k in fields})
                pairs.append(dict(tag=left,base=right,metric=key,**d))
    save(dst/"even_pairs.csv",pairs)


def adjudicate(c,dst,jobs,cfg,rows,costs,times):
    path=dst/"statistics.npz"
    require(digest(path)==(dst/"statistics.sha256").read_text().split()[0],"corrupt means")
    with np.load(path,allow_pickle=False) as data:
        records={m:stricter(c,j,rows[m],data[m+"_first_over"]) for m,j in jobs.items()}
        save(dst/"effective.csv",[q for v in records.values() for q in v])
        scores,fail=summarize(c,dst,jobs,records,costs)
        compare_kf(dst,c,jobs,cfg,costs,times,scores,fail)
        second_grid(c,dst,data,fail)
    main=cfg["primary"]
    output=[]
    for b in jobs:
        if b==main:
            continue
        r=decision(c,main,b,costs,scores,fail)
        mark=b=="li" and c.bits==32
        r["registered"]=mark
        r.update(under_wall_and_device=max(r["wall_s_ratio"],r["device_s_ratio"])<=1.,
            meets_joint=bool(mark and r["within"] and not r["candidate_failed"] and
             r["base_failed"]>0 and r["exact_two_sided"]<.025 and
             r["common"] and r["low975"]>0.))
        output.append(r)
    save(dst/"decision.csv",output)
    frontier(c,dst,jobs,scores,costs,fail)
    # Charge the complete prior spectral fit to the models that need it.
    # No estimate for the sunk cost of external model pretraining.
    local_cfg=dict(cfg,detail=[m for m in cfg["detail"] if m!="li"])
    amortize(c,dst,jobs,local_cfg,costs)
    print("LI multiply-add count",c.count*step_count(c.horizon)*OPERATIONS,flush=True)


def main(cases,out,work,spool,inputs,cache):
    if any((work,spool,inputs,cache)) and not all((work,spool,inputs,cache)):
        raise ValueError("supply all raw locations or none")
    for key in cases:
        c=CASES[key]
        jobs,cfg=required(c)
        dst=out/key
        h,records,prices,times=locked(c,jobs,cfg,dst)
        if work:
            pack(c,h,jobs,records,times,dst,work,spool,inputs,cache/key)
        adjudicate(c,dst,jobs,cfg,records,prices,times)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--cases",choices=CASES,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    for k in ("work","spool","cache","inputs"):
        p.add_argument("--"+k,type=Path)
    main(**vars(p.parse_args()))
