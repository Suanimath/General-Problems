"""CPU postprocessing only. Independent tracks, uniform time sampling."""
import numpy as np
from scipy.fft import irfft2
from scipy.stats import binomtest
from pilot import grid
from metrics import compare
from paired import paired,trap

SCALARS=("energy","enstrophy","palinstrophy","hi_Z","flatness","peak")
LOSSES=("log_E","d_E","d_Z")


def distance(a,b,n):
    """[...,2,nshell]. Omit zero and corner shells from distances only."""
    if a.shape!=b.shape or a.shape[-2]!=2 or a.shape[-1]<=n//2:
        raise ValueError("invalid shell arrays")
    a,b=(w[...,1:n//2+1] for w in (a,b))
    log=np.log(np.maximum(a[...,0,:],1.e-30))-np.log(np.maximum(b[...,0,:],1.e-30))
    err=np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1)
    return np.stack([np.sqrt(np.mean(log*log,axis=-1)),err[...,0],err[...,1]],axis=-1)


def describe(w):
    """One output time. Inputs [member,y,kx], normalized real half-spectrum."""
    m,n,r=w.shape
    if (w.dtype!=np.complex128 or r!=n//2+1 or not np.isfinite(w).all()
            or np.any(w[:,0,0]) or np.any(w[:,n//2]) or np.any(w[:,:,-1])):
        raise ValueError("incorrect observable")
    x,y,q,iq=grid(n)[:4]
    bins=np.rint(np.sqrt(q)).astype(np.int64)
    k=bins.max()+1
    ids=(bins+np.arange(m)[:,None,None]*k).ravel()
    z=np.abs(w)**2
    z[:,:,0]*=.5
    a=np.stack([np.bincount(ids,weights=t.ravel(),minlength=m*k).reshape(m,k)
                for t in (z*iq,z)],axis=1)
    e,v=a.sum(axis=-1).T
    if (v<=0).any():
        raise ValueError("degenerate active member")
    h=a[:,1,n//4+1:].sum(axis=-1)/v
    p=(z*q).sum(axis=(1,2))
    u=irfft2(w,norm="forward",workers=1)
    u*=u
    d=np.stack([e,v,p,h,(u*u).mean(axis=(1,2))/(4*v*v),
                np.sqrt(u.max(axis=(1,2)))],axis=-1)
    return a,d


def reduce_window(w,burn,ok):
    """No imputation. Missing (failed) members are explicitly NaN in archives."""
    frames,count,n,_=w.shape
    nbin=int(np.rint(np.sqrt(2)*n/2))+1
    spec=np.full((count,2,nbin),np.nan)
    stats=np.full((count,3,len(SCALARS)),np.nan)
    history=np.full((frames,len(SCALARS)),np.nan)
    if (frames-1-burn)%2:
        raise ValueError("need an even number of post-burn intervals")
    if not ok.any():
        return spec,stats,history
    records=[]
    spectra=[]
    for t in range(frames):
        a,b=describe(np.ascontiguousarray(w[t,ok]))
        history[t]=b.mean(axis=0)
        if t>=burn:
            records.append(b)
            spectra.append(a)
    mid=(frames-1-burn)//2
    spec[ok]=trap(spectra)
    stats[ok]=np.stack([trap(records),trap(records[:mid+1]),trap(records[mid:])],axis=1)
    return spec,stats,history


def first_step(y,x,ok):
    a=np.full((len(ok),3),np.nan)
    for i in np.flatnonzero(ok):
        stats=compare(y[1,i],x[1,i])
        a[i]=[stats[k] for k in ("vorticity","velocity","cc")]
    return a


def signed_rates(f,g):
    """Exact matched binary diagnostic with discordant pairs; no independence claim."""
    if f.shape!=g.shape or not f.size:
        raise ValueError("incomplete failure status")
    u=int(np.sum(~f & g))
    v=int(np.sum(f & ~g))
    r=paired(f.astype(float),g.astype(float))
    p=binomtest(u,u+v,p=.5,alternative="two-sided").pvalue if u+v else 1.
    return dict(candidate_failed=int(f.sum()),base_failed=int(g.sum()),
                rescued=u,new_failures=v,exact_two_sided=p,
                failure_gain=r["gain"],failure_low=r["low"],failure_high=r["high"])


def errors(spec,ref,stats,truth,n):
    """Separate mean level errors from the drift of the late-minus-early change."""
    a=distance(spec,ref,n)
    out={k:a[...,i] for i,k in enumerate(LOSSES)}
    for j,k in enumerate(SCALARS):
        r=stats[:,0,j]
        t=truth[:,0,j]
        d=stats[:,2,j]-stats[:,1,j]
        ref_d=truth[:,2,j]-truth[:,1,j]
        out.update({k:r,k+"_ref":t,k+"_bias":r/t-1.,k+"_abs":abs(r/t-1.),
                    k+"_drift":(d-ref_d)/t,k+"_drift_abs":abs(d-ref_d)/t})
    return out
