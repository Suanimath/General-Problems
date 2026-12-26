"""Reference tests for every new preset, pressure input, projection and recovery."""
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import numpy as np
from storage import (choose,physical,Smag,Inertia,HERE,ROOT,PARENT,common,read,digest,
                     RUN,FIT,write_j)
from reference_flow import reference
from validate_tail import approved


def targets(jobs):
    return [(k,l,p) for k,j in jobs.items() if isinstance(j.main,(Inertia,Smag))
            for l,p in enumerate((j.early,j.main))]


def restore_probes(factory,jobs,x):
    from campaign import save_state,restore
    from executor import after_recovery
    checked=[]
    for tag in ("radial","merged","radial_quick","jhs22"):
        j=jobs[tag]
        e=factory(j,64,len(x))
        start,info,_=e.block(x,0,6)
        if info[:,5].any() or not (info[:,4]==j.steps(6)).all():
            raise ArithmeticError((tag,"synthetic prefix"))
        with TemporaryDirectory() as d:
            for t in (6,7):
                h=save_state(e.current(t),Path(d),tag,t)
                old,m,_=e.block(None,t,1)
                new=factory(j,64,len(x))
                restore(new.current(t),Path(d),tag,SimpleNamespace(block=1),t,h)
                new.frames=t
                after_recovery(new,t)
                y,v,_=new.block(None,t,1)
                if (not np.array_equal(old,y) or not np.array_equal(m,v)
                    or not np.array_equal(start[-1],y[0]) or np.any(m[:,5]) or
                    not (v[:,4]==j.steps(t+1)).all()):
                    raise ArithmeticError((tag,t,"different state"))
                checked.append(dict(tag=tag,t=t,steps=j.steps(t+1),state=common.array_id(y),
                                    ledger=common.array_id(v)))
                start=old
                new.close()
        e.close()
    return checked


def validate(work,dst):
    approved()
    from variant import New,implementation
    from validate_gpu import four_blocks
    from device_io import device_info
    from direct import fixture
    from development import validation
    from transfer import confirm
    from run_kf import lowpass
    jobs=choose()
    cases=targets(jobs)
    if len(cases)!=36:
        raise ValueError("different number of probes")
    dst.mkdir(exist_ok=True)
    if any(dst.iterdir()):
        raise ValueError("use an empty validation directory")
    dev=work/"kf"/"dev-first"
    confirm(dev)
    synth=fixture(64,432)
    x=np.stack([synth,lowpass(validation(dev,250),64)])
    stress=lowpass(validation(dev,0),64)
    tests=[]
    enforced=[]
    with physical():
        for tag,phase,p in cases:
            batch=np.concatenate([x,stress[None]]) if phase==0 else x
            e=New("kf",64,p,len(batch),spin=True)
            y,m=four_blocks(e,batch)
            other,obs=four_blocks(e,batch)
            e.close()
            if (np.any(m[:,5]) or not np.all(m[:,4]==12) or not np.array_equal(y,other)
               or not np.array_equal(obs,m)):
                raise ArithmeticError(("changed restart",tag,phase))
            for i,v in enumerate(batch):
                result,count=reference("kf",p,v,12)
                ref=result[4::4]
                err=np.linalg.norm(y[:,i]-ref)/np.linalg.norm(ref)
                if (not err<1.e-10 or int(m[i,19])!=count or int(m[i,7])!=count*int(p.guard)):
                    raise ArithmeticError((tag,phase,i,err,count,m[i,[7,19]]))
                tests.append(dict(tag=tag,phase=phase,probe=i,k=p.k,guard=p.guard,requests=count,
                                  input=common.array_id(v),relative=err))
            if phase==1:
                print(tag,len(tests),max(a["relative"] for a in tests),flush=True)
        restart=restore_probes(implementation()[0],jobs,x)
        # Synthetic pressure high enough to activate the actual projection.
        for p in (Smag("jh",80,.145,scheme="wide4"),Inertia("flux",80,.145,scheme="wide4")):
            wave=fixture(64,11)*8
            device=New("kf",64,p,2,spin=True)
            y,m=four_blocks(device,np.stack([synth,wave]))
            device.close()
            ref,count=reference("kf",p,wave,12)
            diff=np.linalg.norm(y[:,1]-ref[4::4])/np.linalg.norm(ref[4::4])
            if not (0<count==m[1,7]==m[1,19] and not m[:,5].any() and diff<1.e-10):
                raise ArithmeticError((p,diff,m[1,7],count))
            enforced.append(dict(method=p.method,projections=count,relative=float(diff)))
    common.save(dst/"checks.csv",tests)
    files=("storage.py","variant.py","reference_flow.py","verify_device.py",
           "SPLIT.md","RADIAL.md","REGISTER.md")
    write_j(dst/"proof.json",dict(parent=digest(PARENT),fit=digest(FIT/"calibration.json"),
            model={k:digest(HERE/k) for k in files},checks=digest(dst/"checks.csv"),
            count=len(tests),hardware=device_info(),restart=restart,stress=enforced))
    print("complete",len(tests),flush=True)


def gate(jobs):
    dst=HERE/"validation"
    proof=json.loads((dst/"proof.json").read_text())
    rows=read(dst/"checks.csv")
    if (proof["checks"]!=digest(dst/"checks.csv") or proof["parent"]!=digest(PARENT)
         or proof["fit"]!=digest(FIT/"calibration.json")
         or any(digest(HERE/k)!=v for k,v in proof["model"].items())
         or len(rows)!=90 or proof["count"]!=len(rows)
         or [(a["tag"],int(a["phase"]),int(a["probe"]),int(a["k"]),a["guard"]) for a in rows]
              !=[(k,l,i,p.k,str(p.guard)) for k,l,p in targets(jobs) for i in range(3-l)]
         or [a["t"] for a in proof["restart"]]!=[6,7]*4
         or [a["method"] for a in proof["stress"]]!=["jh","flux"]
         or any(not (a["projections"]>0 and a["relative"]<1.e-10) for a in proof["stress"])
         or any(not 0<=float(a["relative"])<1.e-10 for a in rows)):
        raise ValueError("invalid feedback verification")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("dst",type=Path)
    a=p.parse_args()
    validate(a.work,a.dst)
