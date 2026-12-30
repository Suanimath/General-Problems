"""Pairwise d-focal replacement through a lens suffix. GPUQ FP64 only."""
import argparse
from pathlib import Path
import r6lag as L
from o6host import cp,pulse
from r6gpu_search import Batch,empty,kernel,down
def get(extra=''):
    here=Path('../../Optiland-Doublet')
    # The post distance is a virtual conjugate for internal blocks and either
    # sign is valid. Check real gaps, mechanical thickness and bfl separately.
    rows=(here/'d6rows.cu').read_text().split('// Coefficients fit')[0]
    h=(here/'d6focal.cu').read_text().split('    __device__ static unsigned hash')[0]
    assert '&&geo[7]>0.' in h
    h=h.replace('&&geo[7]>0.','').replace('>=2.','>=.94')+'\n};\n'
    audit=Path('r6gpu_audit.cu').read_text().split('extern "C" __global__ void raycheck')[0]
    code='\n'.join(('''#define DHD __device__ __noinline__
#define FREF 49.50000002
#define FOCAL_XL (-10.)
#define FOCAL_XH 10.
#define FOCAL_TL .018
#define FOCAL_TH 1.65''',rows,h,audit,Path('r6relay.cu').read_text(),extra))
    return cp.RawModule(code=code,backend='nvrtc',options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
def method(opt,base,g,use,a):
    mod=get()
    org=Batch(opt,5,1,(12,24,128),1.e6,2.e-7)
    f,val=org.physical(base)
    q=empty(5,24);launch=empty(24,4);bad=cp.zeros(1,cp.int32)
    kernel(mod,'rfStart',1,(f,q,launch,bad),threads=32)
    rep=empty(5,8)
    kernel(mod,'rfCal',1,(f,q,rep,bad),threads=32)
    pulse()
    doc=dict(frames=down(q),calibration=down(rep),n_invalid=down(bad),
      calibration_fields='virtual offset geometry row power_and_focus chromatic x_fixed t_fixed',
      groups=[],reference=down(f),base_score=down(val),
      columns='first second root_and_family rank_cost probe_um2 common_refocus_mm mechanical row_error d_error FC_error v post',
      counts='ordered_pairs eligible_roots geometry recovered probe_rays probe_ok distinct_pairs',
      probe='0 and 14 deg; 24 pilot rays launched with original incidence; re-aimed in both arms for refinement',
      arms='preserve d line powers and reduced thickness vs constrained focal block with common refocus')
    print('calibration',doc['calibration'],'bad',doc['n_invalid'],flush=True)
    if bad.item():raise RuntimeError('invalid focus chart')
    n=len(g);bins=8192
    cost=empty(n*n);root=cp.empty(n*n,cp.int32)
    winners=empty(bins);pos=cp.empty(bins,cp.int32)
    z=[]
    for slot in a.slot:
        k=slot-1
        counts=cp.zeros(7,cp.uint64)
        for off in range(0,n*n,128*a.blocks):
            kernel(mod,'rfScan',min(a.blocks,(n*n-off+127)//128),
                    (f,g,use,n,k,q,launch,a.mask,a.changes,a.seed,*a.gap,a.scale,a.price,cost,root,counts,off))
            pulse()
        kernel(mod,'rfCoarse',bins//4,(cost,n*n,bins,winners,pos))
        cap=a.top+a.skip
        top=cp.empty(cap,cp.int32);num=cp.zeros(1,cp.int32)
        kernel(mod,'rfRank',1,(winners,pos,bins,cap,top,num),threads=256)
        pulse()
        size=num.item()
        row=dict(slot=slot,counts=down(counts),at_most=cap,found=size)
        doc['groups'].append(row)
        print('screen',row,flush=True)
        if size<=a.skip:continue
        b=size-a.skip
        lens=empty(2*b,64);info=empty(b,12)
        kernel(mod,'rfEmit',(b+63)//64,(f,base,g,n,k,q,launch,root,top,b,a.seed,*a.gap,a.scale,cost,lens,info,a.skip),threads=64)
        pulse()
        if not cp.all(cp.isfinite(lens)).item():raise ValueError('invalid packed geometry')
        z.append(lens)
        row.update(chosen=down(info))
        print('selected',slot,row['chosen'][0],flush=True)
    if not z:
        L.save(a.out,dict(params=vars(a),variation=doc))
        raise ValueError('no candidates')
    return cp.concatenate(z,axis=0),doc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--slot',type=int,choices=range(1,6),nargs='+',default=[5,4,3,2,1])
    p.add_argument('--gap',type=float,nargs=2,default=[1.,1.])
    p.add_argument('--mask',type=int,default=7)
    p.add_argument('--scale',type=float,default=0.)
    p.add_argument('--changes',type=int,choices=(1,2),default=1)
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--price',type=float,default=20.)
    p.add_argument('--blocks',type=int,default=768)
    p.add_argument('--top',type=int,default=10)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--steps',type=int,default=34)
    p.add_argument('--polish',type=int,default=60)
    p.add_argument('--rule',type=int,nargs=3,default=[5,5,9])
    p.add_argument('--out',required=True)
    p.add_argument('--dry',action='store_true')
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(0<a.gap[0]<=a.gap[1] and 0<a.mask<=15 and a.skip>=0 and a.top>=a.keep>0):raise ValueError('input')
    a.radau=True
    L.run(a,method,('same d surface powers','focal row replacement'))

