"""Twin first-order blocks sharing one Petzval budget. GPUQ, all numerics on device."""
import argparse,time
from pathlib import Path
import r6lag as L
from r6gpu import upload
from r6gpu_search import Batch,catalog,empty,down,kernel,launch,check,read,budget,exported,module
from o6host import cp,pulse,ident
FLAGS=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')

def modules():
    code='#define R6_METER 1\n'+'\n'.join(Path(f).read_text() for f in
                                    ('r6gpu_rays.cu','r6gpu_opt.cu','r6lag.cu'))
    mod=cp.RawModule(code=code,backend='nvrtc',options=FLAGS)
    opt=Path('r6gpu_opt.cu').read_text()
    extra=opt[opt.index('struct Mat{'):opt.index('D bool redistribute(')]
    text='\n'.join((Path('../../o6height.cuh').read_text(),Path('r6radau.cu').read_text(),
                 '#define D __device__ __forceinline__',extra,'#undef D',Path('r6height.cu').read_text()))
    return mod,cp.RawModule(code=text,options=FLAGS),module('r6gpu_audit.cu')

def radau(mod,aux,stop,b,weight=1.e3):
    batch=Batch(mod,stop,b,(4,5,14),weight,3.e-6)
    launch(aux,'rings6',batch.N,(4,5,14,batch.p))
    return batch

def plan(a,doc,s,stop,mod,aux):
    g,pick,near,cat=catalog(mod)
    ref=empty(1,64)
    launch(mod,'seed',1,(s,g,pick,near,1,0,a.seed,ref,stop,0.))
    if a.pool:
        data=read(a.pool)
        if data['source']!=doc['source']:raise ValueError('anchor')
        z=upload(data['initial'])[a.arm::2].copy()
        if len(z)<a.pairs:raise ValueError('insufficient seeds')
        base=z[:a.pairs]
    else:
        z=empty(2*a.pairs,64)
        launch(mod,'seed',len(z),(s,g,pick,near,len(z),a.offset,a.seed,z,stop,0.))
        base=z[::2].copy()
    # Seed material proposals are frozen for both arms.
    count=8*a.pairs*a.tries
    pool=empty(count,64);val=empty(count,4)
    counter=cp.zeros((2,10),cp.uint64)
    launch(aux,'prop6',a.pairs*a.tries,(ref,base,a.pairs,a.tries,a.seed,a.width,a.scale,pool,counter))
    pulse(force=True)
    print('Petzval chart',down(counter),flush=True)
    b=radau(mod,aux,stop,96,a.weight)
    for k in range(0,count,96):
        val[k:k+96]=b.evaluate(pool[k:k+96])[3]
    selected=empty(2*a.pairs,64);stats=empty(2*a.pairs,10)
    kernel(aux,'choose6',len(selected),(base,pool,val,a.tries,a.distance,selected,stats,counter),threads=1)
    pulse(force=True)
    doc.update(catalog=cat,reference=down(ref),base=down(base),initial=down(selected),
        screen=dict(calls=budget(mod),counters=down(counter),summary=down(stats),
            counters_desc='tries charts feasible_exchange interval_used nonzero_exchange roots verified capped traced picked'.split(),
            summary_desc='traced distant index loss max_step max_abcd max_petzval delta move from_chart'.split()))
    print('screen',doc['screen']['counters'],flush=True)
    return selected

def finish(a,t,doc,mod,aux,audit,z,ref,stop):
    rough=radau(mod,aux,stop,len(z))
    _,v=rough.optimize(z,a.steps,3,1.5)
    ever=Batch(mod,stop,len(z),(7,14,48),1.e4,2.e-6)
    _,_,_,test=ever.evaluate(z)
    top,stats=rough.shortlist(z,test,a.keep)
    doc['coarse']=dict(scores=down(v),validation=down(test),states=down(z),stats=stats,calls=budget(mod))
    print('coarse',stats,flush=True)
    L.save(a.out,doc)
    fine=Batch(mod,stop,len(top),(7,14,48),2.e5,5.e-7)
    _,val=fine.optimize(top,a.polish,3,.52)
    final,stats=fine.shortlist(top,val,a.audit)
    doc['fine']=dict(states=down(top),stats=stats,score=down(val),budget=budget(mod))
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
    doc.update(wall_seconds=time.monotonic()-t,conversion_budget=budget(mod))
    L.save(a.out,doc)

def main(a):
    t=time.monotonic()
    if Path(a.out).exists():raise FileExistsError(a.out)
    doc=dict(device=ident(),params=vars(a),official=False,
             arms=['separate Petzval', 'combined Petzval'],source='models/f4n5.report.json')
    print('Petzval transfer',doc,flush=True)
    mod,aux,audit=modules()
    ref=read(doc['source'])
    original,stop=exported(ref,audit)
    if stop!=5:raise ValueError('aperture')
    z=plan(a,doc,original,stop,mod,aux)
    L.save(a.out,doc)
    if not a.scan:finish(a,t,doc,mod,aux,audit,z,ref,stop)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',type=int,default=16)
    p.add_argument('--tries',type=int,default=36)
    p.add_argument('--seed',type=int,default=6143)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--width',type=float,default=.0015)
    p.add_argument('--scale',type=float,default=.55)
    p.add_argument('--distance',type=float,default=.04)
    p.add_argument('--weight',type=float,default=1.e1)
    p.add_argument('--pool')
    p.add_argument('--arm',type=int,default=1)
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--polish',type=int,default=40)
    p.add_argument('--keep',type=int,default=4)
    p.add_argument('--audit',type=int,default=2)
    p.add_argument('--scan',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not 0<a.audit<=a.keep<=a.pairs:raise ValueError('counts')
    main(a)
