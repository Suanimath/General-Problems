"""Rotational ray jets at all physical stops. CUDA only, via gpuq.
Use scheduled workers from the design directory. No CPU merit fallback.
"""
from pathlib import Path
from functools import lru_cache
import argparse,json
from d6gpu import cp,pulse,launch,run,host,alloc,ints,transfer,ident
import d6gpu as d
import d6move
import d6gpu_atlas as atlas
from d6split import Split,section,EXTRA_FLAGS

@lru_cache(None)
def jet(order):
    a=d.cuda_source()
    header=a[:a.index('__device__ int trace(')]
    suffix=section(a,'    if(!(bb>1.e-16))return -5;','constexpr int NZ=')
    base=section(a,'constexpr int NZ=','__device__ __forceinline__ bool solve(')
    evaluate=section(a,'// One bundle per thread.','// r^T r,')
    evaluate=evaluate.replace('got=trace(','got=jetTrace(')
    jets=Path('d6jet.cuh').read_text()
    front=Path('d6jet.cu').read_text()
    if order==5:
        jets=jets.split('__device__ __noinline__ int jetTrace(')[0]
        jets+='\n'+Path('../o6jet5.cuh').read_text()+'\n'+Path('d6jet5.cuh').read_text()
        front=front.replace('54','108').replace('nullptr,3,','nullptr,6,')
    src='\n'.join([header,jets,suffix,base,evaluate,front])
    return cp.RawModule(code=src,options=EXTRA_FLAGS)
class Switch:
    approximate=False
    order=3
    @staticmethod
    def get_function(key):
        if key.startswith(('j6','j5')) or key=='eval4' and Switch.approximate:
            return jet(Switch.order).get_function(key)
        if key in ('initmove6','bundles6','audit6'):
            return d6move.module().get_function(key)
        return Split.get_function(key)
def approx(v):
    d.kernel.cache_clear()
    Switch.approximate=v
    d.quadrature=(lambda n,m:cp.zeros((6 if Switch.order==5 else 3,3))) if v else true_rule
true_rule=d.quadrature

def start(charts,X,G):
    n=len(X);m=n*len(charts)
    Z=cp.empty((m,9));U=cp.empty((m,6));S=alloc(m)
    run('initmove6',m,64,n,ints(charts),len(charts),X,G,m,Z,S,U)
    pulse()
    return Z,U,S
def pool(params,labels,cat):
    seeds=[];indices=[]
    for key in params:
        v=d.read('runs/'+key+'.json')
        if v['catalog_names']!=labels:raise ValueError('catalogue order changed')
        seeds.extend(v['seed_states']);indices.extend(v['index'])
    idx=ints(indices)
    return transfer(seeds),cat[idx].reshape((-1,6)),idx
def optimize_batch(L,X,G,S,steps,order,duel):
    stats=[]
    for arm in (0,1):
        # Keep the exact same number of candidates and nonlinear steps.
        # Record real bundles separately from the cubic-surrogate calls.
        def block(y):
            return y.reshape((8,L,*y.shape[1:]))[arm::2].copy().reshape((4*L,*y.shape[1:]))
        x=block(X);g=block(G);s=block(S)
        Switch.order=3 if not arm and duel else order
        approx(bool(arm) or duel)
        if not Switch.approximate:launch('reset6',(1,),64,L)
        t0=atlas.CLOCK()
        A,val,status=d.optimize(x,g,s,*steps,reps=9)
        rec=dict(method=({3:'cubic',5:'fifth'}[Switch.order] if Switch.approximate else 'rays'),
                 good=host(cp.sum(status.reshape((4,L))>0,axis=1)),
                 accepts=host(cp.sum(A[:,28].reshape((4,L)),axis=1)),
                 eval_per_seed=host(A[0,30]),start=t0,wall=atlas.CLOCK())
        if not Switch.approximate:
            meter=alloc((8,5));launch('read6',(1,),64,meter)
            rec['actual_work']=host(meter[:4])
        stats.append(rec)
        X.reshape((8,L,9))[arm::2]=x.reshape((4,L,9))
        pulse(force=True)
    approx(False)
    return stats
def main(a):
    if not a.name.startswith('d6gpu_') or '/' in a.name:raise ValueError('tag')
    target=Path('runs')/(a.name+'.json')
    if target.exists() or target.with_suffix('.partial').exists():raise FileExistsError(target)
    partial=target.with_suffix('.partial')
    d.module=Switch
    Switch.order=a.order
    if a.duel and a.order!=5:raise ValueError('Duel requires fifth order')
    names,cat,ban,x,g,ab,S,physical,ref=d.inputs()
    print('begin',a,ident(),flush=True)
    doc=dict(device=ident(),params=vars(a),start=atlas.CLOCK(),official=False,
             anchors=d.ANCHORS,groups='four stops; paired bootstrap methods, then same real-ray schedule',
             settings=EXTRA_FLAGS,control=d.archive_replay(g,S,ref),stages=[])
    z,u,slot=start(d6move.CHARTS,x,g)
    err=cp.zeros((len(z),15 if a.order==5 else 12));fail=cp.zeros(1,cp.int32)
    run('j5control' if a.order==5 else 'j6control',len(z),32,len(z),z,u,slot,err,fail)
    pulse(force=True)
    doc.update(check='max image errors at scale 1, 1/2, 1/4, 1/8, 1/16 then velocity, Gram identity, mean'+
                 ('; common cubic image and slope, cubic error at scale 1' if a.order==5 else ''),
               diagnostics=host(err),maxima=host(cp.max(err,axis=0)),failed=fail.item())
    print('checks',doc['failed'],doc['maxima'],flush=True)
    def save():partial.write_text(json.dumps(doc,allow_nan=False)+'\n')
    save()
    if fail.item():raise ValueError('jet calibration')
    if a.calibrate:partial.replace(target);return
    seeds,gs,idx=pool(a.pool,names,cat)
    n=len(seeds)
    Z,G,Q=start(a.charts,seeds,gs)
    m=len(Z)
    r=cp.empty(m);data=cp.zeros((m,5));stats=cp.zeros((4,4),cp.int32)
    run('j6rate',m,64,m,Z,G,Q,a.price,r,data,stats,n)
    pulse()
    L=a.pairs
    X=cp.empty((8*L,9));U=cp.empty((8*L,6));I=alloc((8*L,2));sl=alloc(8*L)
    info=cp.empty((4*L,7))
    run('j6pick',4*L,64,L,n,a.salt,r,data,Z,G,idx,Q,X,U,I,sl,info,fail)
    pulse()
    doc.update(count=n,rated=host(stats),screened=atlas.CLOCK(),
       rate_columns='traceable estimated_feasible proxy_below_.00430 both',missing=fail.item())
    print('screen',n,doc['rated'],doc['missing'],flush=True)
    save()
    if fail.item():raise ValueError('strata')
    doc.update(pick=host(info),seed_states=host(X),index=host(I),slots=host(sl),catalog_names=names)
    first=(3,4,a.warm,1.,.023)
    doc.update(warm=optimize_batch(L,X,U,sl,first,a.order,a.duel),primer=first)
    save()
    print('warm',doc['warm'],flush=True)
    for p in [(3,4,a.steps,1.,.023),(5,6,a.fine,7.,.009),(7,9,a.final,75.,.003)]:
        t=atlas.CLOCK()
        launch('reset6',(1,),64,L)
        A,val,status=d.optimize(X,U,sl,*p,reps=9)
        z1,g1,who,slots,state,rec=atlas.finish(L,X,U,I,sl,A,val,status)
        rec.update(start=t,end=atlas.CLOCK(),conf=p)
        doc['stages'].append(rec)
        print('after',p,[x['best_screen_feasible_or_sentinel'] for x in rec['stats']],flush=True)
        save()
    doc['final']=d.replay(names,z1,g1,who,slots,state,(doc,g,ref))
    doc.update(end=atlas.CLOCK())
    save();partial.replace(target)
    print('wrote',target,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--charts',nargs=4,type=int,choices=d6move.CHARTS,default=[10,0,1,3])
    p.add_argument('--pool',nargs='+',default=['d6gpu_secant1','d6gpu_conj1','d6gpu_simp1','d6gpu_simp3'])
    p.add_argument('--warm',type=int,default=24)
    p.add_argument('--steps',type=int,default=18)
    p.add_argument('--fine',type=int,default=28)
    p.add_argument('--final',type=int,default=25)
    p.add_argument('--salt',type=int,default=521)
    p.add_argument('--pairs',type=int,default=24)
    p.add_argument('--price',type=float,default=.8)
    p.add_argument('--calibrate',action='store_true')
    p.add_argument('--order',choices=[3,5],type=int,default=3)
    p.add_argument('--duel',action='store_true')
    main(p.parse_args())
