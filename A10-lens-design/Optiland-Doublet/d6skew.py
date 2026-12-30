"""Invert one exact skew ray and d-line power at once. Use saved virtual
geometries only as charts. All optical decision logic runs on CUDA.
"""
from pathlib import Path
import argparse,faulthandler,json
from functools import lru_cache
from d6split import background,section,EXTRA_FLAGS
from d6secant import SEngine
import d6gpu as d
from d6gpu import cp,alloc,transfer,ident,run,launch,pulse,host
from d6gpu_atlas import CLOCK,PLAN,finish
FIELDS='proposed base_rays base_pass polynomial_roots forward_roots multiple_real_roots last_surface_checks skew_pretraced skew_rays skew_pass'.split()

@lru_cache(None)
def lib():
    a=Path('d6gpu_atlas.cu').read_text()
    f=Path('d6sign.cu').read_text()
    src='\n'.join((background(),a[:a.index('extern "C" __global__ void atlas_build')],
        f[:f.index('struct PolyAx6')],section(f,'FDEV double screen6sg','__device__ double hseq6'),
        Path('../o6disp.cuh').read_text(),Path('../o6skew.cuh').read_text(),Path('d6skew.cu').read_text()))
    return cp.RawModule(code=src.replace('__device__ inline bool fixed6','__device__ __noinline__ bool fixed6'),options=EXTRA_FLAGS)

class Engine:
    @staticmethod
    def get_function(key):
        if key.startswith('ds'):return lib().get_function(key)
        return SEngine.get_function(key)

def pool(a,doc,cat,block,base):
    source=d.read(a.cells)
    K=source['settings']['grid']
    Z=transfer(source['cells']);G=transfer(source['virtual_glass'])
    m=len(Z);n=len(cat);L=a.size
    if m!=2*(2*K+1)**2 or len(G)!=m:raise ValueError('cells')
    ok=alloc(n);cnt=cp.zeros(1,cp.int32)
    run('unique6',n,128,cat,n,block,ok,cnt)
    rows=cp.empty((m,108,2,28));nr=alloc((m,108));err=cp.zeros((m,108));bad=cp.zeros(m,cp.int32)
    gram=cp.zeros((m,2,14,14));models=cp.zeros((m,2,109))
    for off in range(0,m,24):
        u=min(24,m-off)
        run('sgFields',u*108,64,u,Z[off:],G[off:],rows[off:],bad[off:],nr[off:],err[off:])
        pulse()
    launch('sgGram',(m,2),224,m,rows,bad,gram)
    run('sgInverse',2*m,64,m,bad,gram,a.ridge,models)
    pulse(force=True)
    if not cp.all(cp.isfinite(gram)).item():raise RuntimeError('gram')
    doc.update(unique=host(cnt),chart_errors=host(bad),chart_rays=host(cp.sum(nr)),chart_done=CLOCK())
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
        launch('sgPick',(L,2),128,n,K,b,L,a.seed,cat,where,Z,G,models,a.price,a.limit,cost,T,U,I,slots,diag,bad2)
        pulse(force=True)
        if bad2.item():raise RuntimeError('catalogue')
    doc.update(preselected=host(ledger),pre_rays=host(cp.sum(diag[:,10])),pool_done=CLOCK())
    return T,U,I
def main(a):
    faulthandler.enable()
    if not a.name.startswith('d6gpu') or '/' in a.name:raise ValueError('name')
    path=Path('runs')/(a.name+'.json')
    if path.exists():raise FileExistsError(path)
    d.module=Engine
    names,cat,block,X,base,ids,S,state,ref=d.inputs()
    doc=dict(start=CLOCK(),settings=vars(a),device=ident(),official=False,
             anchors=d.ANCHORS,control=d.archive_replay(base,S,ref),stages=[],
             calibration='ref direction cosine, ideal direction cosine, x=0 crossing BFD, y there, t error, angular momentum error, raw roots, forward roots, evaluations, t_ref',
             grouping='Apex/BPH5, finite chord/local tangent ranking, control/skew restoration',
             probes='control, skew, defocus0, defocus1, t0, t1, skew_bfd, skew_y, abs_q_residual, abs_L_residual, nroots, ray ID')
    print('skew',vars(a),doc['device'],flush=True)
    target=cp.zeros((24,10));bad=cp.zeros(1,cp.int32)
    launch('dsRef',(1,),32,X,base,target,bad)
    pulse(force=True)
    doc.update(anchors_calibration=host(target),calibration_failures=host(bad))
    print('skew calibration',host(bad),host(cp.max(target[:,4:6],axis=0)),flush=True)
    fp=path.with_suffix('.partial')
    def save():fp.write_text(json.dumps(doc,allow_nan=False)+'\n')
    save()
    if bad.item():raise ArithmeticError('skew inversion')
    N=a.size;L=a.pairs
    Z,G,I=pool(a,doc,cat,block,base)
    vals=cp.zeros((4*N,12));meter=cp.zeros((4,len(FIELDS)),cp.int32)
    for off in range(0,4*N,1024):
        n=min(1024,4*N-off)
        run('dsTrial',n,64,N,off,n,a.mode,target,Z,G,vals,meter)
        pulse()
    doc.update(counts=[dict(zip(FIELDS,j)) for j in host(meter)],screen_done=CLOCK())
    print('skew census',host(meter),flush=True)
    save()
    T=cp.empty((8*L,9));U=cp.empty((8*L,6));idx=alloc((8*L,2));sl=alloc(8*L);r=alloc(8*L)
    launch('dsSelect',(L,8),128,N,L,a.salt,Z,G,I,vals,T,U,idx,sl,r,bad)
    pulse(force=True)
    if bad.item():raise ValueError(('insufficient paired positions',host(bad)))
    doc.update(catalog_names=names,index=host(idx),seed_states=host(T),samples=host(r),diagnostics=host(vals[r]),
               max_invariants=host(cp.max(vals[:,8:10],axis=0)),ready=CLOCK())
    save()
    del Z,G,I,vals
    if not a.scan:
        for stage in PLAN:
            start=CLOCK()
            launch('reset6',(1,),64,L)
            A,val,status=d.optimize(T,U,sl,*stage)
            z,gs,which,slot,out,log=finish(L,T,U,idx,sl,A,val,status)
            log.update(start=start,end=CLOCK(),conf=stage)
            doc['stages'].append(log)
            print('after',stage,[s['best_screen_feasible_or_sentinel'] for s in log['stats']],flush=True)
            save()
        doc['endpoints']=dict(z=host(T),cost=host(val),status=host(status),state=host(A))
        doc['final']=d.replay(names,z,gs,which,slot,out,(doc,base,ref))
    doc.update(end=CLOCK());d.save(a.name,doc);fp.unlink()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--cells',default='runs/d6gpu_secant1.json')
    p.add_argument('--pairs',type=int,default=48)
    p.add_argument('--size',type=int,default=8192)
    p.add_argument('--mode',type=int,choices=[0,1],default=0)
    p.add_argument('--seed',type=int,default=3129)
    p.add_argument('--salt',type=int,default=52039)
    p.add_argument('--price',type=float,default=.001)
    p.add_argument('--ridge',type=float,default=2.e-6)
    p.add_argument('--limit',type=float,default=2.5)
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not (8<=a.pairs<=128 and a.pairs<=a.size<=32768):raise ValueError('quota')
    main(a)
