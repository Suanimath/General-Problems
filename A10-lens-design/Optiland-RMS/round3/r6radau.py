"""Re-open the same physical material proposals with the same ray quota.
A Gauss-Radau ring reuses clearance rays. All arithmetic and decisions CUDA.
"""
import argparse,time
from pathlib import Path
import r6lag as L
from r6gpu import upload
from r6gpu_search import Batch,empty,down,kernel,launch,check,read,budget,exported,module
from o6host import cp,pulse,ident
FLAGS=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')
def main(a):
    t0=time.monotonic()
    if Path(a.out).exists():raise FileExistsError(a.out)
    src=read(a.source)
    if src['source']!='models/f4n5.report.json':raise ValueError('anchor')
    doc=dict(device=ident(),params=vars(a),arms=[],official=False,
             error_fields='traced feasible bias rms_error max_error'.split(),
             moment_fields='sum min_noncentral radial_error angular_error'.split())
    print('R6 same-budget pupil experiment',doc,flush=True)
    origin=upload(src['initial'])[a.arm::2].copy()
    b=len(origin)
    narm=2*b
    rmod=cp.RawModule(code=Path('r6radau.cu').read_text(),options=FLAGS)
    code='#define R6_METER 1\n'+'\n'.join(Path(f).read_text() for f in
                                    ('r6gpu_rays.cu','r6gpu_opt.cu','r6lag.cu'))
    mod=cp.RawModule(code=code,backend='nvrtc',options=FLAGS)
    audit=module('r6gpu_audit.cu')
    ref=read(src['source'])
    original,stop=exported(ref,audit)
    validation=Batch(mod,stop,b,(7,14,48),1.e4,2.e-6)
    base=origin.copy()
    kernel(rmod,'pair6',b,(b,2,origin,base),threads=64)
    _,_,_,target=validation.evaluate(base)
    doc['shared']=dict(budget=budget(mod),proxy=down(target))
    allz=[];ally=[]
    for arm,grid in enumerate(((3,6,16),tuple(a.rule))):
        nr,na,rim=grid
        batch=Batch(mod,stop,b,grid,1.e3,3.e-6)
        if batch.N!=36:raise ValueError('Choose an equal 36-point quota')
        if arm:launch(rmod,'rings6',batch.N,(nr,na,rim,batch.p))
        diag=empty(4)
        fail=cp.zeros(1,cp.int32)
        kernel(rmod,'rule6',1,(batch.p,batch.N,2*nr if arm else 2*nr-1,2*min(na,rim)-1,diag,fail),threads=1)
        pulse()
        print('moment verification',grid,down(diag),flush=True)
        if fail.get().item():raise RuntimeError('Invalid pupil moments')
        z=origin.copy()
        kernel(rmod,'pair6',b,(b,arm,origin,z),threads=64)
        _,_,_,val=batch.evaluate(z)
        initial=empty(5);final=empty(5)
        kernel(rmod,'error6',1,(val,target,cp.int32(b),initial),threads=1)
        print('equal-start errors',down(initial),flush=True)
        history,y=batch.optimize(z,a.steps,3,1.5)
        _,_,_,score=validation.evaluate(z)
        kernel(rmod,'error6',1,(y,score,cp.int32(b),final),threads=1)
        pulse()
        allz.append(z);ally.append(score)
        print('transport errors',down(final),flush=True)
        doc['arms'].append(dict(grid=grid,moments=down(diag),initial=down(initial),endpoint=down(final),
                        budget=budget(mod),states=down(z),coarse_proxy=down(y),validation_proxy=down(score)))
        L.save(a.out,doc)
    states=empty(narm,64);tests=empty(narm,4)
    kernel(rmod,'merge6',b,(*allz,*ally,states,tests),threads=64)
    joint=Batch(mod,stop,narm,(3,6,16),1.e3,3.e-6)
    keep,stats=joint.shortlist(states,tests,a.keep)
    doc['selection']=stats
    print('selected',stats,flush=True)
    fine=Batch(mod,stop,len(keep),(7,14,48),2.e5,5.e-7)
    _,val=fine.optimize(keep,a.polish,3,.52)
    final,stats=fine.shortlist(keep,val,a.audit)
    doc['fine']=dict(states=down(keep),stats=stats,score=down(val),budget=budget(mod))
    print('polish',stats,flush=True)
    L.save(a.out,doc)
    physical=Batch(mod,stop,len(final),(12,24,128),1.e6,2.e-7)
    lens,val=physical.physical(final)
    doc.update(geometry=down(lens),chosen=down(final),values=down(val),audit=[])
    for j,f in enumerate(lens):
        launch(audit,'setup',1,(f,f,0.,stop,f,1),1)
        res=[]
        for gr in ((16,64,0.,256,.999999,15),(32,128,.351,1440,1.,15)):
            checkrow=check(audit,f,stop,ref['score'],*gr)
            print('GPU',j,gr[0],checkrow['score'],checkrow['cuda_checks_passed'],flush=True)
            res.append(checkrow)
        doc['audit'].append(res)
    doc.update(wall_seconds=time.monotonic()-t0)
    L.save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/r6mix1.json')
    p.add_argument('--arm',type=int,choices=(0,1),default=1)
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--polish',type=int,default=40)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--audit',type=int,default=2)
    p.add_argument('--rule',type=int,nargs=3,default=[4,5,14])
    p.add_argument('--out',required=True)
    main(p.parse_args())
