"""Recover physical E4 to E6 via the prescribed center element path curvature."""
import argparse,time
from pathlib import Path
from w6pupil import SETS as TINT_SETS,STATS,PathEngine,book,FLAGS,NV
from w6gpu import cp,getstate,save,ident,pulse,get
BANDS=((1.453,1.472),(.85,1.35),(.26,.85),(1.35,1.84),(-.24,.26),(1.84,2.5))
G='MISC:Rubin-grey'
K='SUMITA:K-GFK68'
P='SUMITA:K-PFK90'
Z='CDGM:H-ZLAF69'
B='SCHOTT:SF66'
SETS=dict(TINT_SETS,gg={4:G,6:Z},gy={4:G,6:Z,7:B},gc={3:P,4:G,6:Z},gq={3:P,4:G,6:Z,7:B},
          ge={1:K,3:P,4:G,6:Z},gm={1:K,3:P,4:G,6:Z,7:B},gx={3:P,4:G,5:B,6:Z},
          gu={3:P,4:G,5:B,6:Z,7:B},gp={4:G,5:B},gl={4:G,6:B},go={4:G,6:B,7:B},
          gk={4:G,6:'SUMITA:K-PSFn1'},gw={4:G,6:Z,7:'SUMITA:K-PSFn1'})
NAMES='image_cost rim_cost rms_mm cap edge distortion min_T R34 stop_to_R34 rim_metric vertical_width H5 gap45 gap56 petz_change recovery color_mm momentum'.split()
def module():
    h=Path('w6height.cuh').read_text()
    before=h[:h.index('HDEV bool height_base')]
    retain=h[h.index('KERNEL void retainH'):].replace('if(k==1&&i%2==prev%2)w+=1.e2;','')
    wp=Path('w6pupil.cuh').read_text().split('HDEV int pupilSolve')[0]
    sg=Path('../Optiland-Doublet/d6sign.cu').read_text()
    roots='#define FDEV __device__ __noinline__\n'+sg[sg.index('FDEV double evalsg'):sg.index('struct PolyAx6')]
    code='\n'.join((Path('w6ray.cuh').read_text(),Path('../o6height.cuh').read_text(),before,wp,
                    roots,Path('w6bilateral.cuh').read_text(),Path('w6iris.cuh').read_text(),retain))
    return cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    src=getstate(a.source)
    if (any(src['glass'][j]!='MISC:Rubin-grey' for j in (0,2)) or None in src['glass'] or
        src.get('material_relaxation') or src.get('air34')):raise ValueError('requires physical E1 and E3 = grey')
    start=time.monotonic()
    data=dict(device=ident(),params=vars(a),columns=NAMES,official=False,scan=[],
        models=['local lengths','wide lengths'],
        recovery='max_error H5 Petzval roots',arms=['finite','boundary and color'])
    mod=module()
    def K(name,num,th,*args):
        mod.get_function(name)((num,),(th,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    engine=PathEngine()
    original,_=engine.init([src])
    names,cat=book()
    N=a.samples+1
    bank=cp.empty((4*N,NV))
    rows=cp.empty((4*N,len(NAMES)))
    for scheme in a.glass:
        lens=list(src['glass'])
        target=original.copy()
        for j,key in SETS[scheme].items():
            lens[j]=key
            target[0,37+3*j:40+3*j]=cat[names.index(key),:3]
            target[0,61+3*j:64+3*j]=cat[names.index(key),3:]
        for band in a.band:
            for mode in a.mode:
                group=scheme+str(band)+'lw'[mode]
                stats=cp.zeros(len(STATS),cp.int32);check=cp.full(4,1.e66)
                for off in range(0,N,2048):
                    K('irisScan',(min(2048,N-off)+63)//64,64,original,target,N,off,cp.uint32(a.seed),
                      *BANDS[band],mode,int(a.wide),a.reward,stats,rows,bank,check)
                    pulse()
                if not (check[0]<1.e-7).item():raise RuntimeError(('iris identity',get(check)))
                ix=cp.empty(2*a.keep,cp.int32);diag=cp.zeros((2*a.keep,len(NAMES)));seeds=cp.zeros((2*a.keep,NV))
                K('retainH',2,128,4*N,a.keep,rows,bank,ix,diag,seeds)
                pulse()
                row=dict(family=group,glass=lens,selection=ix.get().tolist(),checks=diag.get().tolist(),seeds=seeds.get().tolist(),
                     counts=dict(zip(STATS,stats.get().tolist())),H5_goal=BANDS[band],mode=mode,recovery=get(check))
                print('iris',group,row['counts']['retained'],row['selection'],row['checks'][0],flush=True)
                data['scan'].append(row);data['wall']=time.monotonic()-start
                save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--glass',nargs='+',choices=SETS,default=['src'])
    p.add_argument('--band',nargs='+',type=int,choices=range(len(BANDS)),default=[0,1,2,3])
    p.add_argument('--mode',nargs='+',type=int,choices=range(2),default=[0,1])
    p.add_argument('--wide',action='store_true')
    p.add_argument('--samples',type=int,default=8192)
    p.add_argument('--seed',type=int,default=4391)
    p.add_argument('--reward',type=float,default=.00018)
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not (1<=a.keep<=16 and 1<=a.samples<=49152):raise ValueError('quota')
    main(a)

