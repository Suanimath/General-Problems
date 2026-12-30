"""Optically resect E4--E5 at the aperture using F, d and C. GPUQ only.
The reference image can be continuous. The generated starts always use
eight whole catalogue records for both n and bulk attenuation.
"""
from w6bicolor import STATS,NAMES
import argparse,time
from pathlib import Path
from w6gpu import cp,FLAGS,getstate,save,ident,pulse,get,NV,read
from w6search import book
from w6path import PathEngine
FIELDS=NAMES.copy()
FIELDS[11:14]=['stop_curvature','air_slope','E4_thickness']
DW={'kw':{},'ft':{5:'HOYA:FCD515'},'k1':{4:'SUMITA:K-PSFn1'},
   'k2':{4:'SUMITA:K-PSFn2'},'s2':{3:'OHARA:S-NSL2'},'s3':{3:'OHARA:S-NSL3'},
   'im':{3:'MISC:Vogt-5ppm'},'gr':{3:'CDGM:H-K90GTI'},
   'ns':{3:'OHARA:NSL7'},'n6':{4:'SCHOTT:N-SF66'},
   'sf':{3:'SCHOTT:SF6G05'}}
def module():
    h=Path('w6height.cuh').read_text()
    before=h[:h.index('HDEV bool height_base')]
    retain=h[h.index('KERNEL void retainH'):].replace('if(k==1&&i%2==prev%2)w+=1.e2;','')
    wp=Path('w6pupil.cuh').read_text().split('HDEV int pupilSolve')[0]
    j=Path('w6iris.cuh').read_text()
    source='\n'.join((Path('w6ray.cuh').read_text(),Path('../o6height.cuh').read_text(),before,wp,
        j[j.index('DEV double irisP'):j.index('DEV bool irisOuter')],Path('../o6quarter.cuh').read_text(),
        Path('../o6fifth.cuh').read_text(),Path('w6crown.cuh').read_text(),retain))
    return cp.RawModule(code=source,options=FLAGS+('--Ofast-compile=mid',))
def source_glass(label):
    if label in DW:
        ids=list(getstate('KWp3')['glass'])
        for j,k in DW[label].items():ids[j]=k
    elif label[0]=='b' and len(label)==5:
        ids=read('runs/w6race'+label[1:3]+'.json')['results'][int(label[3])]['rows'][int(label[4])]['glass']
    elif label.endswith('.json'):ids=getstate(label)['glass']
    else:raise ValueError(label)
    if ids[2]==ids[3] or any(ids[j]!='MISC:Rubin-grey' for j in [0,2,7]) or None in ids:raise ValueError(ids)
    return ids
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    tick=time.monotonic()
    doc=dict(params=vars(a),device=ident(),columns=FIELDS,official=False,scan=[],
       anchor_check='identity interpolation roots boxes truncated target_axial target_field',
       selection='one lowest combined cost root per geometric sample, two orders retained. k solves stop curvature, t E4 thickness')
    mod=module()
    def K(name,num,th,*args):
        mod.get_function(name)((num,),(th,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    engine=PathEngine()
    ref=getstate(a.source);L,_=engine.init([ref])
    names,cat=book()
    N=a.samples+1
    bank=cp.empty((N,NV));rows=cp.empty((N,len(FIELDS)))
    for name in a.groups:
        ids=source_glass(name);target=L.copy()
        for j,key in enumerate(ids):
            target[0,37+3*j:40+3*j]=cat[names.index(key),:3]
            target[0,61+3*j:64+3*j]=cat[names.index(key),3:]
        for s,u in enumerate(a.rates):
            for mode in a.sections:
                key=name+str(s)+'kt'[mode]
                stats=cp.zeros(len(STATS),cp.int32);check=cp.full(7,1.e66)
                for off in range(0,N,768):
                    K('capDraw',(min(768,N-off)+31)//32,32,L,target,N,off,cp.uint32(a.seed),mode,u,a.span,a.reward,
                         stats,rows,bank,check)
                    pulse()
                if not ((check[0]<1.e-7)&(check[1]<5.e-10)).item():raise RuntimeError(('identity',mode,get(check)))
                ix=cp.empty(2*a.keep,cp.int32);diag=cp.zeros((2*a.keep,len(FIELDS)));seeds=cp.zeros((2*a.keep,NV))
                K('retainH',2,128,N,a.keep,rows,bank,ix,diag,seeds)
                pulse()
                row=dict(family=key,glass=ids,selection=ix.get().tolist(),checks=diag.get().tolist(),seeds=seeds.get().tolist(),
                         counts=dict(zip(STATS,stats.get().tolist())),target=u,recovery=get(check))
                print('crown',key,row['counts'],row['selection'],row['checks'][0],row['recovery'],flush=True)
                doc['scan'].append(row)
                doc['wall_s']=time.monotonic()-tick
                save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',default=['kw','ft','k1','s2','gr'])
    p.add_argument('--sections',nargs='+',type=int,choices=[0,1],default=[0,1])
    p.add_argument('--rates',type=float,nargs='+',default=[1.])
    p.add_argument('--span',type=float,default=1.)
    p.add_argument('--samples',type=int,default=4096)
    p.add_argument('--seed',type=int,default=1283)
    p.add_argument('--reward',type=float,default=.00016)
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not (1<=a.keep<=16 and 1<=a.samples<=98304):raise ValueError('quota')
    main(a)
