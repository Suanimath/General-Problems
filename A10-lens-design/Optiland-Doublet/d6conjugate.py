"""Common sagittal crossing of two finite-aperture rays in an air-spaced
doublet. GPU geometry, ray tracing, root search, selection and optimization.
"""
import argparse,faulthandler,json
from functools import lru_cache
from pathlib import Path
import d6skew as s
from d6skew import d,cp,launch,run,pulse,alloc,host,ident,background,section,EXTRA_FLAGS,PLAN,finish,CLOCK
FIELDS='attempted orig_rays orig_pass two_ray_replay conditional_evaluations brackets roots multiple_success image_rays conditional_pass'.split()
@lru_cache(None)
def mod():
    a=Path('d6gpu_atlas.cu').read_text()
    f=Path('d6sign.cu').read_text()
    src='\n'.join((background(),a[:a.index('extern "C" __global__ void atlas_build')],
        f[:f.index('struct PolyAx6')],section(f,'FDEV double screen6sg','__device__ double hseq6'),
        Path('../o6disp.cuh').read_text(),Path('d6conjugate.cu').read_text()))
    return cp.RawModule(code=src.replace('__device__ inline bool fixed6','__device__ __noinline__ bool fixed6'),options=EXTRA_FLAGS)
class Engine:
    @staticmethod
    def get_function(key):
        if key.startswith('dj'):return mod().get_function(key)
        return s.SEngine.get_function(key)
def main(a):
    faulthandler.enable()
    if not a.name.startswith('d6gpu') or '/' in a.name:raise ValueError('name')
    path=Path('runs')/(a.name+'.json')
    fp=path.with_suffix('.partial')
    if path.exists() or fp.exists():raise FileExistsError(path)
    d.module=Engine
    names,cat,block,X,base,ids,S,state,ref=d.inputs()
    doc=dict(start=CLOCK(),settings=vars(a),device=ident(),official=False,anchors=d.ANCHORS,stages=[],
             control=d.archive_replay(base,S,ref),grouping='Apex/BPH5, chord/tangent, common candidate pool control/conjugacy',
             calibration='dU dQ thickness b1-b2 y1-y2 angular_error c3 recovery_t_error dU_error dQ_error t_for_equal_U',
             probes='control test defocus0 defocus1 curv0 curv1 t0 t1 dUres dQres t1 dB dY angular_momentum_error sampling_mode roots')
    def save():fp.write_text(json.dumps(doc,allow_nan=False)+'\n')
    print('conjugacy',vars(a),doc['device'],flush=True)
    target=cp.zeros((24,11));bad=cp.zeros(1,cp.int32)
    launch('djControl',(1,),32,X,base,target,bad)
    pulse(force=True)
    doc.update(calibration_failures=host(bad),replay=host(target),calibration_errors=host(cp.max(target[:,7:10],axis=0)))
    print('condition replay',doc['calibration_failures'],doc['calibration_errors'],flush=True)
    save()
    if bad.item():raise ValueError('calibration')
    N=a.size;L=a.pairs
    Z,G,I=s.pool(a,doc,cat,block,base)
    v=cp.zeros((4*N,16));stat=cp.zeros((4,10),cp.int32)
    for off in range(0,4*N,256):
        m=min(4*N-off,256)
        run('djTry',m,64,N,off,m,a.mode,a.fraction,a.span,target,Z,G,v,stat)
        pulse()
    doc.update(counts=[dict(zip(FIELDS,j)) for j in host(stat)],screen_done=CLOCK(),
           extremes=host(cp.max(cp.abs(v[:,8:14]),axis=0)))
    save()
    print('roots',host(stat),doc['extremes'],flush=True)
    if a.scan:
        doc['end']=CLOCK();d.save(a.name,doc);fp.unlink();return
    T=cp.empty((8*L,9));U=cp.empty((8*L,6));idx=alloc((8*L,2));sl=alloc(8*L);r=alloc(8*L)
    launch('djChoose',(L,8),128,N,L,a.salt,Z,G,I,v,T,U,idx,sl,r,bad)
    pulse(force=True)
    if bad.item():raise ValueError(('insufficient paired positions',host(bad)))
    doc.update(catalog_names=names,index=host(idx),seed_states=host(T),samples=host(r),diagnostics=host(v[r]),ready=CLOCK())
    save()
    del Z,G,I,v
    for stage in PLAN:
        start=CLOCK()
        launch('reset6',(1,),64,L)
        A,val,status=d.optimize(T,U,sl,*stage)
        z,gs,which,slot,out,log=finish(L,T,U,idx,sl,A,val,status)
        log.update(start=start,end=CLOCK(),conf=stage)
        doc['stages'].append(log)
        print('after',stage,[q['best_screen_feasible_or_sentinel'] for q in log['stats']],flush=True)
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
    p.add_argument('--fraction',type=float,default=0.)
    p.add_argument('--span',type=float,default=.048)
    p.add_argument('--seed',type=int,default=3129)
    p.add_argument('--salt',type=int,default=52039)
    p.add_argument('--price',type=float,default=.001)
    p.add_argument('--ridge',type=float,default=2.e-6)
    p.add_argument('--limit',type=float,default=2.5)
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not(8<=a.pairs<=128 and a.pairs<=a.size<=32768):raise ValueError('quota')
    main(a)

