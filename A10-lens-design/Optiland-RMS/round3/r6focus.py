"""A paired colour-astigmatism continuation on the real six-glass R6 model."""
import argparse
import json
import time
from pathlib import Path
from r6gpu_search import (module,cp,launch,kernel,empty,ident,read,catalog,budget,exported,
                          pulse,down,Batch,check)

def run(a):
    path=Path(a.out)
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    print('Focus',ident(),vars(a),flush=True)
    source='#define R6_METER 1\n'+'\n'.join(Path(x).read_text() for x in
                                           ('r6gpu_rays.cu','r6gpu_opt.cu','r6focus.cu'))
    opt=cp.RawModule(code=source,options=('--std=c++17',),backend='nvrtc')
    audit=module('r6gpu_audit.cu')
    ref=read('models/f4n5.report.json')
    state,sw=exported(ref,audit)
    n=a.pairs*2
    q=2*a.keep
    g,pick,near,cat=catalog(opt)
    z=empty(n,64)
    seed=empty(2,64)
    for dst,offset in ((seed,0),(z,a.offset)):
        launch(opt,'seed',len(dst),(state,g,pick,near,len(dst),offset,a.seed,dst,sw,a.amp))
    launch(opt,'pair_mode',a.pairs,(z,a.pairs,a.redistribute))
    data=dict(device=ident(),settings=vars(a),catalog=cat,archived=ref['score'],
              official=False,initial=down(z),stages=[])
    coarse=Batch(opt,sw,n,(4,8,16),1.e3,3.e-6)
    W,_,_,_=coarse.evaluate(seed[:1],True)
    basis,diag=empty(5,6*coarse.N),empty(5,8)
    kernel(opt,'reference_mode',5,(W,coarse.p,coarse.N,basis,diag))
    pulse()
    data.update(focal_shifts=down(diag),reference_budget=budget(opt))
    print('Reference F,d,C and AF-AC in um',data['focal_shifts'][-1],flush=True)
    def save():
        data['wall_including_guard_s']=time.monotonic()-start
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,allow_nan=False)+'\n')
        tmp.replace(path)
    for scale in (a.scale,a.middle,1.):
        def bias(T,M):
            b,r,_=M.shape
            kernel(opt,'bias_mode',b*r*5,(T,M,basis,r,coarse.N,scale))
        coarse.penalize_mode=bias
        history,score=coarse.optimize(z,a.steps,a.trials,1.35)
        coarse.penalize_mode=None
        _,_,_,true_score=coarse.evaluate(z)
        top,stats=coarse.shortlist(z,true_score,a.keep)
        data['stages'].append(dict(scale=scale,budget=budget(opt),stats=stats,
           merit=down(score),real_proxy=down(true_score),final=down(z),history=down(history)))
        print('restored',scale,stats,flush=True)
        save()
    fine=Batch(opt,sw,q,(7,14,48),1.e5,3.e-7)
    history,v=fine.optimize(top,a.polish,a.trials,.65)
    finals,stats=fine.shortlist(top,v,a.keep)
    full=Batch(opt,sw,q,(12,24,128),1.e6,2.e-7)
    phys,values=full.physical(finals)
    data.update(fine=dict(stats=stats,score=down(v),history=down(history),final=down(finals),
                          budget=budget(opt)),physical=down(phys),proxy=down(values),audits=[])
    save()
    for j,f in enumerate(phys):
        launch(audit,'setup',1,(f,f,0.,sw,f,1),1)
        rows=[]
        for grid in ((16,64,0.,256,.999999,15),(32,128,.351,1440,1.,15)):
            result=check(audit,f,sw,ref['score'],*grid)
            print('independent',j,result['rings'],result['score'],result['cuda_checks_passed'],flush=True)
            rows.append(result)
        data['audits'].append(rows)
        save()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',type=int,default=16)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--seed',type=int,default=72493)
    p.add_argument('--amp',type=float,default=.11)
    p.add_argument('--scale',type=float,default=4.)
    p.add_argument('--middle',type=float,default=1.8)
    p.add_argument('--redistribute',type=int,choices=[0,1],default=0)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--trials',type=int,default=3)
    p.add_argument('--polish',type=int,default=36)
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--out',required=True)
    run(p.parse_args())
