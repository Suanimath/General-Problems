"""Canonical pupil magnification and shear. All optical work via CUDA."""
import argparse,time
from pathlib import Path
from w6gpu import cp,FLAGS,get,getstate,save,pulse,ident,NV
from w6path import PathEngine
from w6search import book
from w6height import run_opt
STATS='entered valid_transform roots both matched clear_curvature crude_shape rays aiming_passes traced retained'.split()
NAMES='rms_rank rim_rank rms_mm cap edge distortion min_T R34 stop_over_R34 rim_metric meridional_span magnification shear P_delta curvature_joint matrix_error stop_radius entrance_shift'.split()
SETS={
   'src':{},'zf':{4:'SCHOTT:N-SF66'},'k1':{4:'SUMITA:K-PSFn1'},'k2':{4:'SUMITA:K-PSFn2'},
   's3':{3:'OHARA:S-NSL3'},'s2':{3:'OHARA:S-NSL2'},'ft':{5:'HOYA:FCD515'},
   'gr':{4:'MISC:Rubin-grey'},'ir':{3:'MISC:Rubin-lowiron'},'g6':{5:'MISC:Rubin-grey'},
   'bb':{5:'SUMITA:K-GFK70'},'fb':{1:'OHARA:BAH28'},'fl':{1:'OHARA:LAM58'}
}
BANDS=((1.,1.),(.974,.998),(1.002,1.026),(.912,.974),(1.026,1.088),(.75,.912),(1.088,1.28))
def build():
    h=Path('w6height.cuh').read_text()
    part=h[h.index('KERNEL void retainH'):].replace('if(k==1&&i%2==prev%2)w+=1.e2;','')
    code='\n'.join([Path('w6ray.cuh').read_text(),Path('../o6height.cuh').read_text(),
        h[:h.index('HDEV bool height_base')],Path('w6pupil.cuh').read_text(),part])
    return cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    data=dict(device=ident(),params=dict(vars(a)),columns=NAMES,arms=['finite','boundary'],official=False,scan=[],runs=[])
    print('W6 pupil',data,flush=True)
    mod=build()
    def K(name,num,th,*args):
        mod.get_function(name)((num,),(th,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    engine=PathEngine()
    src=getstate(a.source)
    if not src.get('glass') or None in src['glass'] or src.get('material_relaxation'):raise ValueError('real source')
    initial,_=engine.init([src])
    names,cat=book()
    N=a.samples+1
    bank=cp.empty((2*N,NV))
    rows=cp.empty((2*N,len(NAMES)))
    for scheme in a.glass:
        lens=list(src['glass'])
        target=initial.copy()
        for k,gl in SETS[scheme].items():
            lens[k]=gl
            target[0,37+3*k:40+3*k]=cat[names.index(gl),:3]
            target[0,61+3*k:64+3*k]=cat[names.index(gl),3:]
        for band in a.band:
            for petz in a.petz:
                name=scheme+str(band)+('fpe'[petz])
                stats=cp.zeros(len(STATS),cp.int32)
                cal=cp.full(1,1.e66)
                for off in range(0,N,1024):
                    K('pupilScan',(min(1024,N-off)+63)//64,64,initial,target,N,off,cp.uint32(a.seed),
                      *BANDS[band],petz,int(a.wide),a.reward,stats,rows,bank,cal)
                    pulse()
                if not cp.all(cal<2.e-7).item():raise RuntimeError(('failed pupil identity',get(cal)))
                ix=cp.empty(2*a.keep,cp.int32)
                diag=cp.zeros((2*a.keep,len(NAMES)))
                seeds=cp.zeros((2*a.keep,NV))
                K('retainH',2,128,2*N,a.keep,rows,bank,ix,diag,seeds)
                pulse(force=True)
                row=dict(family=name,glass=lens,selection=ix.get().tolist(),checks=diag.get().tolist(),seeds=seeds.get().tolist(),
                   counts=dict(zip(STATS,stats.get().tolist())),magnification=BANDS[band],recovery=get(cal))
                print('pupil',name,row['counts'],row['selection'],row['checks'][0],flush=True)
                data['scan'].append(row)
                data['wall_s']=time.monotonic()-start
                save(a.out,data)
    if not a.scan:
        a.groups=[x['family'] for x in data['scan']]
        run_opt(engine,a,data,start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--glass',nargs='+',choices=SETS,default=['src'])
    p.add_argument('--band',nargs='+',type=int,choices=range(len(BANDS)),default=[0,1,2,3,4])
    p.add_argument('--petz',nargs='+',type=int,choices=(0,1,2),default=[0,1,2])
    p.add_argument('--wide',action='store_true')
    p.add_argument('--samples',type=int,default=8192)
    p.add_argument('--seed',type=int,default=61038)
    p.add_argument('--reward',type=float,default=.00012)
    p.add_argument('--keep',type=int,default=1)
    p.add_argument('--guide',type=int,choices=(0,1,2),default=2)
    p.add_argument('--steps',type=int,default=18)
    p.add_argument('--polish',type=int,default=31)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--first-only',action='store_true')
    p.add_argument('--out',required=True)
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not (1<=a.keep<=16 and 1<=a.samples<=98304):raise ValueError(a)
    main(a)

