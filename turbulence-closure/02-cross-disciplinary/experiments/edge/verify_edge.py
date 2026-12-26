"""Independent host/device check of both temporal discretizations and JH scaling."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from host import simulate
from schedule import lowpass,save,Trial
from runner import Plan,compile_all,cp
from sweep_dev import confirm,validation
from contour import gain


def compare(x,y):
    return np.linalg.norm(x-y)/max(np.linalg.norm(y),1.e-20)


def models():
    for f in ("cn","sweep"):
        for m in ("fast","line","balance"):
            for atten in ([0.,.4] if m=="balance" else [0.]):
                yield Trial(f"{m}_{f}_{atten}",m,4,f,tail=.8,edge=True,atten=atten)
        for a in (2.,1.63):
            yield Trial(f"jh_{f}_{a}","jh",4,f,jh_gain=gain(a))
    yield Trial("raw","balance",4,edge=True,law="none",atten=.25,protect=False)
    yield Trial("guard","jh",4,"guard",jh_gain=gain(1.63))
    yield Trial("plain","balance",4,"plain",edge=True)


def main(root,out):
    confirm(root)
    compile_all()
    records=[]
    for n in (32,64,128):
        dt=1./(n*2)
        x=np.stack([lowpass(validation(root,t),n) for t in (0,250)])
        for j in models():
            e=Plan(j,n,2,interval=4*dt)
            try:
                rhs=e.engines[0].rhs(x)
                a,v,_=e.block(x,0,2)
                b,_,_=e.block(x,0,1)
                c,o,_=e.block(None,1,1)
                if (not np.array_equal(a[1:],c) or not np.array_equal(a[:2],b)
                        or not np.array_equal(v,o) or np.any(o[:,5])):
                    raise ArithmeticError((n,j,"repeat"))
                for i,k in enumerate((0,250)):
                    t,f,r=simulate(j,x[i],8,dt)
                    g=compare(rhs[i],t)
                    h=compare(a[:,i],f[::4])
                    red=r.min() if j.protect else 1.
                    if (not np.isfinite([g,h]).all() or max(g,h)>2.e-10 or
                          abs(red-o[i,8])>1.e-10 or
                          j.protect and (r<1.).sum()!=o[i,7]):
                        raise ArithmeticError((n,j,k,g,h,red,o[i,:11]))
                    records.append(dict(n=n,t=k,trial=j.tag,step=dt,field=h,rhs=g,
                                      projects=o[i,7],min_factor=red,repeat=True))
            finally:
                e.close()
            cp.get_default_memory_pool().free_all_blocks()
        print("n",n,"verified",len(records),flush=True)
        save(out,records)
    print("worst",max(r["rhs"] for r in records),max(r["field"] for r in records))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    main(**vars(p.parse_args()))
