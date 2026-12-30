"""Screen one common pool and compare with a suffix-corrected relay.
Only CUDA evaluates optical quantities or selects rows.
"""
import argparse
from pathlib import Path
import r6relay as relay
import r6lag as L
from o6host import cp,pulse
from r6gpu_search import Batch,empty,kernel,down

def method(opt,base,g,use,a):
    src=Path('r6canon.cu').read_text()
    trial=Path('r6shear.cu').read_text()
    if a.soft:
        trial=Path('r6slide.cuh').read_text()+'\n'+trial
        trial=trial.replace('bool corrected=v.correct(changed,code/2,q,steps,pivot,updates);',
            f'RSSlide slide;slide.init(original.geo);bool corrected=slide.improve(changed,s,q,steps,{a.soft!r},pivot,updates);')
        trial=trial.replace('cd<2.e-7&&col<2.e-7','cd<2.e-7&&col<.06')
        assert 'slide.improve' in trial
    mod=relay.get('\n'.join((src[src.index('__device__ __noinline__ bool rpAim'):src.index('extern "C" __global__ void rpCheck')],
                  Path('../../o6focus.cuh').read_text(),trial)))
    org=Batch(opt,5,1,(12,24,128),1.e6,2.e-7)
    f,val=org.physical(base)
    q=empty(5,24);launch=empty(24,4);bad=cp.zeros(1,cp.int32)
    kernel(mod,'rfStart',1,(f,q,launch,bad),threads=32)
    rep=empty(5,5)
    kernel(mod,'rsCheck',1,(f,q,rep,bad),threads=32)
    pulse()
    doc=dict(frames=down(q),calibration=down(rep),n_invalid=down(bad),
        calibration_fields='F_shear C_shear direct_recovery perturbed_recovery final_ABC',
        groups=[],reference=down(f),base_score=down(val),
        columns='spot_um2 refocus_mm high14_um2 split14_um2 AF_minus_AC_um distortion shape FC_before FC_after d_error rank updates pivot family_root glass1 glass2',
        counts='ordered_pairs eligible_roots geometry recovered probe_rays probe_ok distinct_pairs',
        rescreen_counts='pool accepted_updates corrected_rows reference_physical_rows corrected_physical_rows finite_d finite_FC probe_rays subtraces',
        arms='two separate ranks from one oversampled physical pair pool, each ranking using new aim')
    print('calibration',doc['calibration'],'bad',doc['n_invalid'],flush=True)
    if bad.item():raise RuntimeError('failed coupled reconstruction')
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
        top=cp.empty(a.pool,cp.int32);num=cp.zeros(1,cp.int32)
        kernel(mod,'rfRank',1,(winners,pos,bins,a.pool,top,num),threads=256)
        pulse()
        b=num.item()
        row=dict(slot=slot,counts=down(counts),pool=b)
        doc['groups'].append(row)
        if not b:continue
        lenses=empty(2,b,64);info=empty(2,b,16);rank=empty(2,b);ctr=cp.zeros(9,cp.uint64)
        kernel(mod,'rsRecover',(b+63)//64,(f,base,g,n,k,q,root,top,b,a.seed,*a.gap,a.scale,
                a.price,a.suffix,rank,lenses,info,ctr),threads=64)
        ids=cp.empty((a.top,2),cp.int32)
        kernel(mod,'rsOrder',1,(rank,b,a.top,ids,num),threads=256)
        pulse()
        size=num.item()
        row.update(rescreen=down(ctr),paired=size)
        print('rescreen',row,flush=True)
        if size==0:continue
        sel=empty(2*size,64);data=empty(2*size,16)
        kernel(mod,'rsSelect',2*size,(lenses,info,ids,b,sel,data),threads=64)
        pulse()
        if not cp.all(cp.isfinite(sel)).item():raise ValueError('invalid')
        z.append(sel)
        row.update(chosen=down(data))
        print('paired',slot,row['chosen'][:2],flush=True)
    if not z:
        L.save(a.out,dict(params=vars(a),variation=doc))
        raise ValueError('empty')
    u=cp.concatenate(z,axis=0)
    if len(u)<2*a.keep and not a.dry:
        L.save(a.out,dict(params=vars(a),variation=doc,initial=down(u)))
        raise ValueError('insufficient')
    return u,doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--slot',type=int,choices=range(1,6),nargs='+',default=[5,4,3,2,1])
    p.add_argument('--gap',type=float,nargs=2,default=[1.,1.])
    p.add_argument('--mask',type=int,default=15)
    p.add_argument('--scale',type=float,default=0.)
    p.add_argument('--changes',type=int,choices=(1,2),default=2)
    p.add_argument('--seed',type=int,default=103)
    p.add_argument('--price',type=float,default=24.)
    p.add_argument('--blocks',type=int,default=768)
    p.add_argument('--pool',type=int,default=640)
    p.add_argument('--suffix',type=int,choices=range(1,17),default=4)
    p.add_argument('--soft',type=float,default=0.)
    p.add_argument('--top',type=int,default=12)
    p.add_argument('--keep',type=int,default=6)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--polish',type=int,default=66)
    p.add_argument('--rule',type=int,nargs=3,default=[5,5,9])
    p.add_argument('--out',required=True)
    p.add_argument('--dry',action='store_true')
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(0<a.gap[0]<=a.gap[1] and 0<a.mask<=15 and a.pool>=a.top>=a.keep>0):raise ValueError('input')
    a.radau=True
    L.run(a,method,('common propagation','regularized chromatic propagation' if a.soft else 'corrected spectral propagation'))
