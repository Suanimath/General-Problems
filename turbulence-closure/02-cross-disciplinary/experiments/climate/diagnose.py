"""After scoring only. Diagnostic error decomposition and shared-clock sensitivity."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from protocol import KEYS,case,schedule,primary
from run_kf import digest,save,read


def terms(x,y):
    """Squared log error, not the mean over trajectory-level RMS errors."""
    if x.shape!=y.shape or x.ndim!=2 or not x.size:
        raise ValueError("invalid track and shell matrices")
    f=x-x.mean(axis=0)
    g=y-y.mean(axis=0)
    a=float(np.mean((x.mean(axis=0)-y.mean(axis=0))**2))
    b=float(np.mean(f*f))
    c=float(np.mean(g*g))
    cov=float(np.mean(f*g))
    d=float(np.mean((x-y)**2))
    if not np.isclose(d,a+b+c-2*cov,rtol=1.e-12,atol=1.e-13):
        raise ArithmeticError("variance identity")
    return dict(log_mse=d,log_bias_sq=a,model_var=b,truth_var=c,cross_cov=cov,
                randomized_log_mse=a+b+c,log_bias=float((x-y).mean()))


def variance(y):
    """Differences across distinct public trajectories are a reference scale only."""
    if len(y)<2:
        return dict(unpaired_ref=None,reference_median=None,unpaired_ref_mse=None)
    i,j=np.triu_indices(len(y),1)
    m=((y[i]-y[j])**2).mean(axis=1)
    return dict(unpaired_ref=float(np.sqrt(m).mean()),reference_median=float(np.median(np.sqrt(m))),
                unpaired_ref_mse=float(m.mean()))


def ranges(n):
    # The forcing shell is 4 in both physical problems.
    return {"all":slice(0,n//2),"low":slice(0,4),"middle":slice(4,n//4),
            "upper":slice(n//4,n//2)}


def profile(a,b,n):
    """Band contributions add on each member before averaging."""
    if a.shape!=b.shape or a.shape[-1]<=n//2:
        raise ValueError("missing resolved shell")
    x,y=(s[:,0,1:n//2+1] for s in (a,b))
    u,v=(np.log(np.maximum(s,1.e-30)) for s in (x,y))
    den=(y*y).sum(axis=1)
    out=[]
    for name,r in ranges(n).items():
        err=(u[:,r]-v[:,r])**2
        dE=(((x[:,r]-y[:,r])**2).sum(axis=1)/den).mean()
        q=terms(u[:,r],v[:,r])
        scale=variance(v[:,r])
        out.append(dict(band=name,lo=r.start+1,hi=r.stop,mean_log_E=np.sqrt(err.mean(axis=1)).mean(),
                    log_contribution=err.sum(axis=1).mean()/(n//2),energy_contribution=dE,
                    **q,**scale))
    for key in ("log_contribution","energy_contribution"):
        if not np.isclose(out[0][key],sum(r[key] for r in out[1:]),rtol=2.e-13,atol=1.e-14):
            raise ArithmeticError("inconsistent partition")
    return out


def blocks(n,width=4,seed=261226,resamples=50000):
    """Circular moving blocks. Members of a time block share GPU load."""
    x=np.random.default_rng(seed).integers(n,size=(resamples,(n+width-1)//width))
    return ((x[:,:,None]+np.arange(width))%n).reshape(resamples,-1)[:,:n]


def diagnostics(out,key):
    c=case(key)
    p=out/key
    if digest(p/"statistics.npz")!=(p/"statistics.sha256").read_text().split()[0]:
        raise ValueError("statistics checksum changed")
    marker=json.loads((p/"complete.json").read_text())
    if any(digest(p/k)!=v for k,v in marker["data"].items()):
        raise ValueError("modified timing or completion data")
    tags=list(schedule(c))
    ok={k:np.array([not int(r["failed_step"]) for r in read(p/"tracks.csv") if r["tag"]==k])
        for k in tags}
    spectra=[]
    with np.load(p/"statistics.npz",allow_pickle=False) as z:
        truth=z["public_shells"]
        for tag in tags:
            s=ok[tag]
            if s.any():
                for rec in profile(z[tag+"_shells"][s],truth[s],c.n):
                    spectra.append(dict(tag=tag,successes=int(s.sum()),**rec))
    save(p/"bands.csv",spectra)
    times=read(p/"times.csv")
    costs={tag:np.array([[float(r[k]) for k in ("wall_s","device_s","fft_units")]
                         for r in times if r["tag"]==tag]) for tag in tags}
    if not all(v.shape==(c.blocks,3) for v in costs.values()):
        raise ArithmeticError("missing time blocks")
    idx=blocks(c.blocks)
    contrast=[]
    for other in tags:
        if other==primary(c):
            continue
        a,b=costs[primary(c)],costs[other]
        vals=dict(tag=primary(c),base=other)
        for i,clock in enumerate(("wall","device")):
            ratio=a[:,i][idx].sum(axis=1)/b[:,i][idx].sum(axis=1)
            q=np.quantile(ratio,[.025,.975])
            vals.update({clock:a[:,i].sum()/b[:,i].sum(),clock+"_lo":q[0],clock+"_hi":q[1]})
        vals["nominal"]=a[:,2].sum()/b[:,2].sum()
        contrast.append(vals)
    save(p/"clock_blocks.csv",contrast)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--keys",nargs="+",choices=KEYS,default=KEYS)
    opt=p.parse_args()
    for k in opt.keys:
        diagnostics(opt.out,k)
