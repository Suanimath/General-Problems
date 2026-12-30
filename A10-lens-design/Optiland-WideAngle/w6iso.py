"""Cemented-pair conjugates with matched pupil, track and d matrix."""
from pathlib import Path
import argparse,time
from w6pupil import SETS,STATS,book,FLAGS,NV
from w6negative import unsigned
from w6opt import Solver
from w6gpu import cp,getstate,save,ident,pulse,get
from w6height import run_opt
NAMES='image_cost rim_cost rms_mm cap edge distortion min_T R34 stop_to_R34 rim_metric vertical_width magnification x y shared matrix_error petz_change entrance_shift'.split()
VARIANTS=dict(SETS,clear={3:'MISC:Rubin-clear'},green={3:'MISC:Rubin-green'},
              bronze={3:'MISC:Rubin-bronze'},hg={3:'CDGM:H-K90GTI'})
def kernels():
    h=Path('w6height.cuh').read_text()
    before=h[:h.index('HDEV bool height_base')]
    retain=h[h.index('KERNEL void retainH'):].replace('if(k==1&&i%2==prev%2)w+=1.e2;','')
    wp=Path('w6pupil.cuh').read_text().split('HDEV int pupilSolve')[0]
    code='\n'.join((Path('w6ray.cuh').read_text(),Path('../o6height.cuh').read_text(),before,wp,
                    Path('w6iso.cuh').read_text(),retain))
    mod=cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
    def K(name,num,th,*args):
        mod.get_function(name)((num,),(th,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    return K
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    src=getstate(a.source)
    if (not src['glass'] or None in src['glass'] or src.get('material_relaxation') or src.get('air34')):
        raise ValueError('expected an eight-glass anchor with cemented E3-4')
    t0=time.monotonic()
    data=dict(device=ident(),params=vars(a),columns=NAMES,official=False,scan=[],
              arms=['finite','boundary'],runs=[])
    engine=Solver(guide=True,adapt=unsigned)
    if a.resume:
        data['scan']=getstate(a.resume)['scan']
        run_opt(engine,a,data,t0)
        return
    K=kernels()
    original,_=engine.init([src])
    names,cat=book()
    N=a.samples+1
    bank=cp.empty((2*N,NV))
    rows=cp.empty((2*N,len(NAMES)))
    print('iso',data,flush=True)
    for group in a.groups:
        target=original.copy()
        lens=list(src['glass'])
        for key in group.split('+'):
            for j,label in VARIANTS[key].items():
                lens[j]=label
                target[0,37+3*j:40+3*j]=cat[names.index(label),:3]
                target[0,61+3*j:64+3*j]=cat[names.index(label),3:]
        if lens[2]==lens[3]:raise ValueError('same material')
        counts=cp.zeros(len(STATS),cp.int32)
        recovery=cp.full(1,1.e50)
        for off in range(0,N,1024):
            K('wiExplore',(min(1024,N-off)+63)//64,64,original,target,N,off,cp.uint32(a.seed),
                 int(a.drift),a.reward,counts,rows,bank,recovery)
            pulse()
        if not (recovery[0]<1.e-8).item():raise RuntimeError(('identity',get(recovery)))
        ix=cp.empty(2*a.keep,cp.int32)
        diag=cp.zeros((2*a.keep,len(NAMES)))
        seeds=cp.zeros((2*a.keep,NV))
        K('retainH',2,128,2*N,a.keep,rows,bank,ix,diag,seeds)
        pulse()
        item=dict(family=group,glass=lens,selection=ix.get().tolist(),checks=diag.get().tolist(),
          seeds=seeds.get().tolist(),counts=dict(zip(STATS,counts.get().tolist())),identity=get(recovery))
        data['scan'].append(item)
        print('iso',group,item['counts'],item['selection'],item['checks'][0][2:5],flush=True)
        data['wall_s']=time.monotonic()-t0
        save(a.out,data)
    del rows,bank
    if not a.scan:run_opt(engine,a,data,t0)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',default=['src','ir','clear','green','bronze','ir+k1','ir+ft','ir+bb'])
    p.add_argument('--samples',type=int,default=8192)
    p.add_argument('--seed',type=int,default=6007)
    p.add_argument('--reward',type=float,default=.00018)
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--drift',action='store_true')
    p.add_argument('--guide',type=int,choices=[0,1,2],default=2)
    p.add_argument('--steps',type=int,default=14)
    p.add_argument('--polish',type=int,default=32)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--out',required=True)
    p.add_argument('--resume')
    p.add_argument('--first-only',action='store_true')
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not 1<=a.keep<=16 or not 1<=a.samples<=131072:raise ValueError('quota')
    main(a)
