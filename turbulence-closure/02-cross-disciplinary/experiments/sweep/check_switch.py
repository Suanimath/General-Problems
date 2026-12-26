"""GPU verification of switch, restart, status continuity and exact block replay."""
from pathlib import Path
import argparse
import numpy as np
from runner import Plan,handoff,cp
from schedule import Trial,save,lowpass
from reference import predict
from validate import rel
from development import validation
from sweep_dev import confirm


def validate(j,x):
    h=.018
    n=x.shape[-2]
    candidates=Plan(j,n,len(x),interval=h)
    try:
        e,f=candidates.engines
        a,ma,_=candidates.block(x,0,3)
        if np.any(ma[:,5]) or not np.all(ma[:,4]==24):
            raise ArithmeticError("first segment")
        b,mb,s=candidates.block(None,3,3)
        if (not np.array_equal(a[-1],b[0]) or not np.all(mb[:,4]==36) or np.any(mb[:,5])
                or not np.array_equal(ma[:,:2],mb[:,:2]) or np.any(mb[:,7]<ma[:,7])
                or not 0.<s["transfer_s"]<=s["wall_s"] or
                not 0.<=s["transfer_device_s"]<=s["device_s"]):
            raise ArithmeticError("history or time lost at handoff")
        y,o,_=f.run(a[-1],3)
        # A new solve from the same output can introduce a filtering round-trip.
        gap=rel(y,b)
        if gap>1.e-11 or not np.array_equal(ma[:,7]+o[:,7],mb[:,7]):
            raise ArithmeticError((j,"restart",gap))
        worst=None
        if j.family=="sweep":
            worst=0.
            for i,v in enumerate(x):
                _,y,r=predict(v,24,h/8,j.model)
                _,z,s=predict(y[-1],12,h/4,j.model)
                worst=max(worst,rel(y[::8],a[:,i]),rel(z[::4],b[:,i]))
                if (worst>1.e-10 or mb[i,7]!=int((r<1).sum()+(s<1).sum())
                        or abs(mb[i,8]-min(1.,r.min(),s.min()))>1.e-11):
                    raise ArithmeticError((j,"host discrepancy",worst))
        # Synthetic failed first member. Preserve its exact counter, scale and flag.
        with e.stream:
            e.obs[0,4:6]=17.
            e.obs[0,7]=13.
            e.obs[0,8]=.37
            e.w[0]=0.
        handoff(e,f,3)
        for key in ("w","obs","acc","stress"):
            if hasattr(e,key) and not np.array_equal(getattr(e,key).get(),getattr(f,key).get()):
                raise ArithmeticError((j,"state copy",key))
        u,r,_=f.run(None,3)
        if (not np.array_equal(u[:,1],b[:,1]) or not np.array_equal(r[1],mb[1])
                or np.any(u[:,0]) or tuple(r[0,[4,5,7,8]])!=(17.,17.,13.,.37)):
            raise ArithmeticError((j,"failure marker changed",r[0,:10]))
        return dict(tag=j.tag,n=n,independent=worst,round_trip=gap,first_steps=24,
                    total_steps=36,failed_preserved=True,neighbor_exact=True,flags=True)
    finally:
        candidates.close()


def main(root,out):
    confirm(root)
    rows=[]
    for n in (32,64):
        x=np.stack([lowpass(validation(root,t),n) for t in (0,250)])
        for family,models in (("sweep",("fast","line","balance","jh","ngm6")),
                              ("cn",("fast","jh","ngm6","smag")),("guard",("ngm6","jh"))):
            for m in models:
                j=Trial(f"{family}_{m}",m,4,family,pulse=3)
                rows.append(validate(j,x))
                print(rows[-1],flush=True)
                cp.get_default_memory_pool().free_all_blocks()
    save(out,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
