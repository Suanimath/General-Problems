"""Use only previously committed training sources for developing the spectral boundary."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv,json
import numpy as np
from line_model import VISCOSITY,geometry,build
from scipy.special import kve

HERE=Path(__file__).resolve().parent
SIZE=(32,64,128)
WIND=("early","late","all")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def save(file,rows):
    with file.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def collect(root,out):
    """Read 9xKxK moments, never initial conditions of any test trajectory."""
    cold={};hot={};info={}
    for src,name,ref in (("kf","edge","edge/development/budget.csv"),
                   ("case1","transport","transport/fit/transfer.csv")):
        rows=read(HERE.parent/ref)
        for n in SIZE:
            key=f"{src}_{n}";K=n//2
            path=root/name/f"rates-{n}.npy"
            info[key]=dict(file=f"{name}/rates-{n}.npy",sha256=digest(path),
                           training=ref,table=digest(HERE.parent/ref))
            raw=np.load(path,allow_pickle=False,mmap_mode="r")
            if raw.shape!=((500 if src=="kf" else 100),9,K,K):
                raise ValueError("wrong archive")
            if src=="kf":
                raw=raw[10:]
            a,b,iq=geometry(K)
            q=a*a+b*b
            x=raw[:,0].copy()
            v=x.sum(axis=(1,2))
            gamma=.95*(x*q).sum(axis=(1,2))/v
            lam=np.sqrt((x*q*q).sum(axis=(1,2)))/(K**6*(1.-.95/np.log(K)))
            jh=x*q*(q-gamma[:,None,None])*lam[:,None,None]
            def halves(u):
                return np.stack([r.mean(axis=0) for r in np.split(u,2)])
            cold[key+"_power"]=halves(x)
            cold[key+"_action"]=halves(raw[:,7].sum(axis=2))
            hot[key+"_missing"]=halves(raw[:,2])
            hot[key+"_jh"]=halves(jh)
            # Reconcile the two sufficient-statistic channels against the archived tables.
            for channel,field in (("power","W"),("action","resolved_Z"),("missing","dZ")):
                data=hot if channel=="missing" else cold
                value=data[key+"_"+channel].mean(axis=0)
                if value.ndim==2:
                    value=value.sum(axis=1)
                old=[r for r in rows if int(r["n"])==n and r["window"]=="all" and
                     int(r["tangent"])==-1]
                expected=np.array([float(r[field]) for r in old])
                if not np.allclose(value[1:],expected,atol=1.e-12,rtol=1.e-11):
                    raise ArithmeticError((key,field,"input drift"))
    np.savez_compressed(out/"visible.npz",**cold)
    np.savez_compressed(out/"target.npz",**hot)
    record={path:digest(out/path) for path in ("visible.npz","target.npz")}
    (out/"manifest.json").write_text(json.dumps(dict(base=info,summary=record),
                                  indent=2,allow_nan=False)+"\n")


def cross(folder):
    """Fit each half, assess the other half. Include full-record substitution."""
    saved=json.loads((folder/"manifest.json").read_text())
    if (any(digest(folder/name)!=h for name,h in saved["summary"].items()) or
        any(digest(HERE.parent/v["training"])!=v["table"] for v in saved["base"].values())):
        raise ValueError("broken training cache")
    with np.load(folder/"visible.npz",allow_pickle=False) as cold:
        with np.load(folder/"target.npz",allow_pickle=False) as hot:
            for src,nu in VISCOSITY.items():
                for n in SIZE:
                    name=f"{src}_{n}_"
                    for index,window in enumerate(WIND):
                        pick=lambda d,i:d[i] if i<2 else d.mean(axis=0)
                        other=1-index if index<2 else 2
                        power=pick(cold[name+"power"],index)
                        transfer=pick(cold[name+"action"],index)
                        fit,d,stats=build(power,transfer,nu)
                        # No DNS right-hand side available to build(). The next line
                        # is only the earlier fine-data regression used for comparison.
                        true=pick(hot[name+"missing"],index).sum(axis=1)
                        d["flux"]=np.maximum(-.05,np.divide(true,power.sum(axis=1),
                                       out=np.zeros_like(true),where=power.sum(axis=1)>0))
                        yield dict(src=src,n=n,trained=window),fit,d,stats,(
                            pick(cold[name+"power"],other),pick(hot[name+"missing"],other),
                            pick(hot[name+"jh"],other))


def compute(folder):
    panels=[];layers=[];losses=[]
    for keys,fit,d,stats,trace in cross(folder):
        s=fit.shells
        y,theta,lo,hi,end=s.exact()
        power,target,jh=trace
        K=s.K
        a,b,iq=geometry(K)
        j=np.arange(1,K)
        h=K-.5
        p=np.sqrt(1.+s.drag/s.D)
        q=np.sqrt(s.c*s.nu/s.D)
        A,ratio=s.continuum(h)
        d["limit"]=np.r_[0.,A*h*fit.weights[1:]*kve(p,h*q)/kve(p,j*q)*np.exp(-q*(h-j))]
        zref=float(target.sum());eref=float((target*iq).sum())
        panels.append(dict(**keys,D=s.D,Dnum=fit.Dnum,Dden=fit.Dden,c=s.c,
            rms_div32=fit.indicator,Y=y,lower=lo,upper=hi,stop=end,
            theta_nondim=theta*K*K,ref_theta=K*K*eref/zref,continuum=A,
            continuum_theta=ratio*K*K,**stats))
        for i in range(K):
            layers.append(dict(**keys,j=i,weight=fit.weights[i],**{k:r[i] for k,r in d.items()}))
        estimates={k:power*r[:,None] for k,r in d.items()}
        estimates["jh"]=jh
        estimates["jh163"]=jh*(2./1.63)**1.5
        for name,y in estimates.items():
            err=y-target
            predz=float(y.sum());prede=float((y*iq).sum())
            def rel(weight):
                return np.linalg.norm((weight*err).sum(axis=1))/np.linalg.norm((weight*target).sum(axis=1))
            losses.append(dict(**keys,method=name,actual_Z=zref,predicted_Z=predz,
                               bias_Z=predz/zref-1.,actual_E=eref,predicted_E=prede,
                               bias_E=prede/eref-1.,Z_shape=rel(1.),E_shape=rel(iq)))
    return {"tail.csv":panels,"profiles.csv":layers,"rates.csv":losses}


def tables(folder):
    for name,rows in compute(folder).items():
        save(folder/name,rows)
    for r in read(folder/"rates.csv"):
        if r["method"]=="paired":
            print(r["src"],r["n"],r["trained"],*[round(float(r[k]),5) for k in
                                               ("bias_Z","bias_E","Z_shape","E_shape")])


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("folder",type=Path)
    a.add_argument("--inputs",type=Path)
    args=a.parse_args()
    if args.inputs:
        args.folder.mkdir(parents=True,exist_ok=True)
        if any(args.folder.iterdir()):
            raise FileExistsError("fresh archive required")
        collect(args.inputs,args.folder)
    tables(args.folder)
