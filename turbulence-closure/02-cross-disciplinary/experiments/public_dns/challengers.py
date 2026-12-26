"""Post hoc comparisons. No R_fine or R_gauss information goes to a model."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from fields import (SIZES,case_samples,ft,inv,grid,resize,velocity_vorticity,
                    reference,geometry,ngm,resolved,cc)
from model import candidate,patch
from assess import raw_digest
from summarize import collect,read,save,col


def symmetric(u,v):
    return np.stack([u*u,u*v,v*v])


def stress(a,n):
    """Return G(a tensor a) - Ga tensor Ga for any pair of velocity spectra."""
    g=grid(n)[-1]
    low=inv(g*resize(a,n))
    u,v=inv(a)
    pred=-symmetric(*low)
    for i,(p,q) in enumerate(((u,u),(u,v),(v,v))):
        pred[i]+=inv(g*resize(ft(p*q),n))
    return pred


def coarse_models(w):
    n=len(w)
    g=grid(n)[-1]
    basic=velocity_vorticity(w)[:2]
    a=stress(resize(basic,3*n//2),n)
    d=stress(resize((1/g-1)*basic,3*n//2),n)
    q=ngm(w,3,return_series=True)
    return {"NGM4":q[1][:3],"NGM6":q[2][:3],"LL":resolved(w)[:3],
            "band":candidate(w)[:3],"patch":patch(w,pad=35/32)[:3],
            "Leonard":a,"NGM4+R_visible":q[1][:3]+d,"NGM6+R_visible":q[2][:3]+d}


def fine_velocity(omega):
    h=len(omega)
    kx,ky,_,iq,*_=grid(h)
    psi=ft(omega)*iq
    u,v=1j*ky*psi,-1j*kx*psi
    u[h//2,:]=0
    v[:,-1]=0
    return np.stack((u,v))


def interpolate(a,m):
    """Canonical trigonometric interpolation, halving both Nyquist axes."""
    n=a.shape[-2]
    if m<=n or m%2 or n%2 or a.shape[-1]!=n//2+1:
        raise ValueError("even target > even input required")
    h=n//2
    b=np.zeros((m,m//2+1),complex)
    b[:h+1,:h+1]=a[:h+1]
    b[-h:,:h+1]=a[-h:]
    b[:,h]*=.5
    b[[h,-h]]*=.5
    return inv(b)


def fine_dealiased(u,w):
    n=len(w)
    m=u.shape[1]*3//2
    g=grid(n)[-1]
    x,y=[interpolate(v,m) for v in u]
    pred=-symmetric(*inv(velocity_vorticity(w)[:2]))
    for i,(p,q) in enumerate(((x,x),(x,y),(y,y))):
        pred[i]+=inv(g*resize(ft(p*q),n))
    return pred


def extra(fine,w):
    n=len(w)
    h=fine.shape[1]
    g_full=np.exp(-grid(n)[4]*grid(h)[2])
    return {"R_fine":stress(fine-resize(velocity_vorticity(w)[:2],h),n),
            "R_gauss":stress((1-g_full)*fine,n)}


def scores(tensors,truth,w):
    s,b=geometry(w)[:2]

    def flux(t):
        return -(t[0]-t[2])*s-t[1]*b

    y=flux(truth)
    y2=np.sum(y*y)
    for name,a in tensors.items():
        x=flux(a)
        yield dict(model=name,access="fine" if ("R_fine" in name or "R_gauss" in name)
                   else "coarse",cc=cc(x,y),cmax=np.sum(x*y)/max(np.sum(x*x),y2),
                   rel=np.sqrt(np.sum((x-y)**2)/y2),avg=x.mean(),ref=y.mean())


def evaluate(folder,raw,dest):
    cases,_,main,hashes=collect(raw,"test")
    dest.mkdir(exist_ok=True,parents=True)
    for case in cases:
        rows=[]
        for j,omega in case_samples(folder,case,"test",range(20)):
            if hashes[case,j]!=raw_digest(omega):
                raise ValueError("file changed")
            w,t=reference(omega,SIZES[case])
            pred=coarse_models(w)
            fine=fine_velocity(omega)
            for tag,d in extra(fine,w).items():
                for name in ("NGM4","NGM6"):
                    pred[name+"+"+tag]=pred[name]+d
            base=dict(case=case,index=j)
            for rec in scores(pred,t[:3],w):
                name=rec["model"]
                if ("point",name) in main:
                    old=main["point",name][case][j]
                    for k in ("cc","rel"):
                        if abs(rec[k]-float(old["pt_"+k]))>=1.e-9:
                            raise ValueError((case,j,name,k,"score changed"))
                rows.append(dict(**base,reference="standard",**rec))
            if j==0:
                exact=fine_dealiased(fine,w)
                # This final row is a comparison between reference definitions.
                for rec in scores({**pred,"FDNS_standard":t[:3]},exact,w):
                    if rec["model"]=="FDNS_standard":
                        rec["access"]="reference"
                    rows.append(dict(**base,reference="padded",**rec))
            if j%5==4:
                print(case,j+1,flush=True)
        save(dest/f"case{case}-challengers.csv",rows)


def summarize(source,output):
    stats=[]
    groups=defaultdict(list)
    for case in SIZES:
        for r in read(source/f"case{case}-challengers.csv"):
            groups[r["reference"],r["case"],r["model"]].append(r)
    for (protocol,case,model),rows in groups.items():
        band=groups[protocol,case,"band"]
        if [int(x["index"]) for x in rows]!=list(range(20 if protocol=="standard" else 1)):
            raise ValueError("incomplete results")
        score=dict(reference=protocol,case=case,model=model,access=rows[0]["access"],
                   frames=len(rows),ratio=col(rows,"avg").sum()/col(rows,"ref").sum())
        for k in ("cc","cmax","rel"):
            x=col(rows,k)
            lead=(col(band,k)-x)*(-1 if k=="rel" else 1)
            if not np.isfinite(lead).all():
                raise ValueError("nonfinite result")
            score.update({k:x.mean(),k+"_band_lead":lead.mean(),k+"_band_wins":int((lead>0).sum())})
        stats.append(score)
    for protocol,model in sorted(set((a["reference"],a["model"]) for a in stats)):
        selected=[a for a in stats if a["model"]==model and a["reference"]==protocol]
        if len(selected)!=4:
            raise ValueError("incomplete cases")
        r=selected[0].copy()
        r["case"]="macro"
        for k in list(r)[4:]:
            r[k]=(sum if k=="frames" or k.endswith("_wins") else np.mean)([a[k] for a in selected])
        stats.append(r)
    save(output,stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("diagnostics",type=Path)
    p.add_argument("summary",type=Path)
    p.add_argument("--dns",type=Path)
    p.add_argument("--raw",type=Path,default=Path("data/test"))
    opt=p.parse_args()
    if opt.dns:
        evaluate(opt.dns,opt.raw,opt.diagnostics)
    summarize(opt.diagnostics,opt.summary)
