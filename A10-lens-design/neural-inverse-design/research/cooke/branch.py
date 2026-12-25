"""C02b. Additional real-arithmetic check of the branch chosen by pyoptics."""
from intervals import A,ctx,RealMerit,certify,show
from common import BASE,read,save,Guard
from upstream import make,check,residual,WAVE,lo
import numpy as np
from time import perf_counter

def ray_branch(opt,x):
    s=lo._at_wavelength(opt.system_at(x),WAVE[0])
    p,d=s.rays(lo._fields(s,[1.])[0],np.array([0.]),np.array([-1.]))[:2]
    for i,sf in enumerate(s.surfaces[:3]):
        b=d[0,2]-sf.c*(p@d[0])[0]
        tau=sf.intersect(p,d)
        if i==2: return dict(Bstart=b,selected_step=tau[0])
        Q=p+tau[:,None]*d
        d,_=sf.deflect(Q,d,s.n[i],s.n[i+1])
        p=Q-np.array([0.,0.,sf.thickness])

def witness(opt,raw):
    x=np.array(raw['origin']['x'])
    y=x.copy()
    y[3]+=1.e-6
    calc=RealMerit(True)
    records=[]
    for z in (x,y):
        exact=calc([A(str(v)) for v in z])
        r=residual(opt,z)
        records.append(dict(x=z,external=r@r,exact=show(exact.a,28),partial_c4=show(exact.g[3],15),
                        branch_margin=show(calc.margin,15),min_dz=show(calc.min_gap,15),**ray_branch(opt,z)))
        if z is x: orig=exact
    assert orig.g[3]<0 and exact.a<orig.a and records[0]['external']>records[1]['external']
    return dict(witness=records,unmatched_C02_probe=ray_branch(opt,np.array(raw['probe'])))
def main():
    check()
    ctx.prec=224
    opt=make()
    folder=BASE/'data/C02b'
    guard=Guard(folder)
    records=[]
    for i in range(11):
        path=folder/f'cluster{i:02}.json'
        raw=read(BASE/f'data/C02/cluster{i:02}.json')
        if not path.exists():
            t=perf_counter()
            if i<10:
                p=raw['certificate']
                cert=certify(p['center'],p['radius'],True)
                r=residual(opt,np.array(p['center'],dtype=float))
                d=dict(certificate=cert,external=r@r)
            else:
                d=witness(opt,raw)
            save(path,dict(**d,seconds=perf_counter()-t))
        d=read(path)
        records.append(d)
        if i<10:
            print(i,d['certificate']['branch_margin'],d['certificate']['min_dz'],flush=True)
        else: print(d,flush=True)
        guard.tick(i+1,11,True)
    save(folder/'summary.json',dict(**guard.metadata,n=len(records),verified=sum('certificate' in p for p in records),
                                      seconds=sum(r['seconds'] for r in records)))
if __name__=='__main__': main()
