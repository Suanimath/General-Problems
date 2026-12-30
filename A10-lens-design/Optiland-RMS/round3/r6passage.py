"""Finite skew-ray matching through E4-E5. GPUQ CUDA only."""
import argparse
from pathlib import Path
from o6host import cp,pulse
from r6gpu_search import Batch,empty,kernel,down
import r6lag as L
import r6relay as R

def plan(opt,base,g,use,a):
    wedge=Path('r6wedge.cu').read_text().split('// Shift the entire')[0]
    code='\n'.join([wedge.replace('KERNEL void','extern "C" __global__ void'),
            '#undef D', Path('../../o6disp.cuh').read_text(),Path('../../o6transfer.cuh').read_text(),
            '#define D __device__ __forceinline__',
            Path('r6passage.cu').read_text()])
    mod=R.get(code)
    org=Batch(opt,5,1,(12,24,128),1.e6,2.e-7)
    s,val=org.physical(base)
    q=empty(5,24);launch=empty(24,4);bad=cp.zeros(1,cp.int32)
    cache=empty(24,6);diag=cp.zeros((12,8))
    kernel(mod,'rfStart',1,(s,q,launch,bad),threads=32)
    kernel(mod,'rpCache',1,(s,launch,cache,bad),threads=32)
    kernel(mod,'rpTest',1,(s,launch,cache,diag,bad),threads=32)
    n=len(g);lst=cp.empty(n,cp.int32);num=cp.zeros(1,cp.int32)
    kernel(mod,'rwBook',1,(base,g,use,n,4,*a.nd,lst,num),threads=32)
    pulse()
    count=num.item()
    doc=dict(calibration=down(diag),invalid=bad.item(),reference=down(s),ref_value=down(val),
             E5=down(lst[:count]),counts='pairs start segment_steps brackets roots pilot_rays acceptable pair_success',
             arms='matched material pairs and pilot refocus for both; preserve powers vs matched finite skew difference',
             calibration_columns='h q cr_err conservation dt dh dq root_mask',
             columns='E4 E5 chart branch c8 c9 t8 h_error q_error conservation M shift penalty power_err cost base_cost base_M base_shift base_penalty base_power_err')
    print('replay',count,doc['invalid'],doc['calibration'],flush=True)
    if bad.item() or not 0<count<240:
        L.save(a.out,dict(params=vars(a),variation=doc));raise ValueError('invalid chart')
    m=n*count*12
    costs=empty(m);rows=empty(m,14);meter=cp.zeros((12,8),cp.uint64)
    for off in range(0,m,a.batch):
        size=min(a.batch,m-off)
        kernel(mod,'rpPool',(size+63)//64,(s,g,use,n,lst,count,launch,cache,diag,a.span,a.price,a.factor,off,size,costs,rows,meter),threads=64)
        pulse()
    pick=cp.empty(a.top,cp.int32);found=cp.zeros(1,cp.int32)
    kernel(mod,'rpTop',1,(costs,n,count,a.top,a.diverse,pick,found),threads=256)
    pulse()
    k=found.item()
    doc.update(meters=down(meter),found=k)
    print('matches',doc['meters'],k,flush=True)
    if k<a.keep:
        L.save(a.out,dict(params=vars(a),variation=doc));raise ValueError('underfull')
    z=empty(2*k,64);info=empty(k,20)
    kernel(mod,'rpEmit',(k+63)//64,(s,base,g,launch,costs,rows,pick,k,a.price,z,info),threads=64)
    pulse()
    doc.update(rows=down(info))
    print('best probe',doc['rows'][0],flush=True)
    return z,doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--nd',nargs=2,type=float,default=[1.93,3.])
    p.add_argument('--span',type=float,default=.046)
    p.add_argument('--price',type=float,default=35.)
    p.add_argument('--factor',type=float,default=1.)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--top',type=int,default=28)
    p.add_argument('--diverse',type=int,default=12)
    p.add_argument('--keep',type=int,default=6)
    p.add_argument('--steps',type=int,default=38)
    p.add_argument('--polish',type=int,default=58)
    p.add_argument('--rule',type=int,nargs=3,default=[5,5,9])
    p.add_argument('--dry',action='store_true')
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    a.radau=True
    L.run(a,plan,('power substitution + refocus','finite skew + refocus'))
