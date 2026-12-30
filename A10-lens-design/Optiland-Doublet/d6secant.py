"""Finite-difference transport over an atlas of d-index pairs. Search and
all ranking, geometry, verification arithmetic and counters run on CUDA.
"""
from d6split import Split,background,EXTRA_FLAGS
from d6gpu_atlas import PLAN,finish,CLOCK,METERS
import d6gpu as d
from d6gpu import cp,run,launch,pulse,host,alloc,ident
from pathlib import Path
from functools import lru_cache
import argparse,json,faulthandler
@lru_cache(None)
def lib():
    u=Path('d6gpu_atlas.cu').read_text()
    u=u[:u.index('extern "C" __global__ void atlas_build')]
    txt='\n'.join((background(),u,Path('../o6disp.cuh').read_text(),Path('d6secant.cu').read_text()))
    txt=txt.replace('__device__ inline bool fixed6','__device__ __noinline__ bool fixed6')
    return cp.RawModule(code=txt,backend='nvrtc',options=EXTRA_FLAGS)
class SEngine:
    @staticmethod
    def get_function(key):
        if key.startswith('sg'):return lib().get_function(key)
        return Split.get_function(key)
def main(a):
    faulthandler.enable()
    if not a.name.startswith('d6gpu') or '/' in a.name:raise ValueError('name')
    path=Path('runs')/(a.name+'.json')
    if path.exists():raise FileExistsError(path)
    d.module=SEngine
    names,cat,block,X,base,ids,S,state,ref=d.inputs()
    doc=dict(start=CLOCK(),settings=vars(a),device=ident(),anchors=d.ANCHORS,official=False,
       control=d.archive_replay(base,S,ref),stages=[],groups='anchor, finite chord vs local tangent, raw shape vs transported',
       features='constant, u1, u2, F/d 1,2, C/d 1,2 with u=delta_nd/(nd-1)',
       columns='cell anchor_loss predicted_free gap_correction predicted_shape motion nominal_rms2 corrected_rms2 nominal_penalty corrected_penalty probes pivot',
       counts='pairs, shared_chart, chord_rankable, tangent_rankable',
       sampling='nearest d-index grid by component, same strata in four arms, both original pairs excluded')
    print('secant atlas',vars(a),doc['device'],flush=True)
    fp=path.with_suffix('.partial')
    def save():fp.write_text(json.dumps(doc,allow_nan=False)+'\n')
    n=len(cat);L=a.pairs;K=a.grid;H=(2*K+1)**2;m=2*H
    ok=alloc(n);cnt=cp.zeros(1,cp.int32)
    run('unique6',n,128,cat,n,block,ok,cnt)
    Z=cp.empty((m,9));G=cp.empty((m,6));V=alloc(m)
    run('sgGrid',m,64,K,H,X,base,Z,G,V)
    pulse()
    print('virtual shifts ready',flush=True)
    if a.bend:
        Y=Z.copy();meter=alloc((8,5))
        launch('reset6',(1,),64,H)
        _,_,short=d.optimize(Z,G,V,4,6,a.bend,3.,.016)
        count=cp.zeros(1,cp.int32)
        launch('read6',(1,),64,meter)
        run('sgReset',m,64,m,Y,Z,short,count)
        pulse()
        doc.update(preparation=[dict(zip(METERS,row)) for row in host(meter[:2])],reset_cells=host(count))
        print('reverted cells',doc['reset_cells'],flush=True)
    rows=cp.empty((m,108,2,28));nr=alloc((m,108));err=cp.zeros((m,108));bad=cp.zeros(m,cp.int32)
    gram=cp.zeros((m,2,14,14));models=cp.zeros((m,2,109))
    for off in range(0,m,24):
        u=min(24,m-off)
        run('sgFields',u*108,64,u,Z[off:],G[off:],rows[off:],bad[off:],nr[off:],err[off:])
        pulse()
    print('columns complete',flush=True)
    launch('sgGram',(m,2),224,m,rows,bad,gram)
    run('sgInverse',2*m,64,m,bad,gram,a.ridge,models)
    pulse(force=True)
    print('inverses complete',flush=True)
    if not cp.all(cp.isfinite(gram)).item():raise RuntimeError('gram')
    doc.update(unique=host(cnt),cells=host(Z),virtual_glass=host(G),trace_errors=host(bad),
            calibrations=host(cp.max(err,axis=1)),matrix_cost=host(cp.sum(nr)),cell_end=CLOCK(),
            chart_loss=host(gram[:,:,0,0]))
    print('charts',host(cp.sum(bad==0)),doc['matrix_cost'],host(cp.max(err)),flush=True)
    save()
    del rows
    where=alloc((4,n))
    run('sgMap',4*n,128,n,K,base,cat,where)
    T=cp.empty((8*L,9));U=cp.empty((8*L,6));I=alloc((8*L,2));slots=alloc(8*L)
    diag=cp.empty((4*L,12));ledger=cp.zeros((2,4),cp.int32);bad2=cp.zeros(1,cp.int32)
    cost=cp.empty((2,n*n))
    for b in range(2):
        for off in range(0,n*n,65536):
            step=min(n*n-off,65536)
            run('sgScan',step,128,n,K,b,off,step,cat,ok,where,base,Z,G,models,a.price,cost,ledger[b])
            pulse()
        launch('sgPick',(L,2),128,n,K,b,L,a.seed,cat,where,Z,G,models,a.price,a.step,cost,T,U,I,slots,diag,bad2)
        pulse(force=True)
        print('counts',b,host(ledger[b]),host(bad2),flush=True)
        if bad2.item():raise RuntimeError('no valid candidate or model inconsistency')
    del cost
    doc.update(catalog_names=names,seed_states=host(T),index=host(I),slots=host(slots),predictions=host(diag),
               screen=host(ledger),screen_end=CLOCK())
    save()
    if not a.scan:
        for stage in PLAN:
            start=CLOCK();launch('reset6',(1,),64,L)
            A,val,status=d.optimize(T,U,slots,*stage)
            z,selected,idx,slot,out,log=finish(L,T,U,I,slots,A,val,status)
            log.update(start=start,end=CLOCK(),conf=stage)
            doc['stages'].append(log)
            print('after',stage,[s['best_screen_feasible_or_sentinel'] for s in log['stats']],flush=True)
            save()
        doc['endpoints']=dict(z=host(T),cost=host(val),status=host(status),state=host(A))
        doc['final']=d.replay(names,z,selected,idx,slot,out,(doc,base,ref))
    doc.update(end=CLOCK());d.save(a.name,doc);fp.unlink()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--grid',type=int,default=5)
    p.add_argument('--bend',type=int,default=24)
    p.add_argument('--ridge',type=float,default=2.e-6)
    p.add_argument('--price',type=float,default=.001)
    p.add_argument('--step',type=float,default=2.5)
    p.add_argument('--seed',type=int,default=24717)
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not (1<=a.grid<=8 and 8<=a.pairs<=160 and 0<=a.bend<=100 and a.ridge>0):raise ValueError(a)
    main(a)
