"""Restore the d-line first column and both F-C ray heights using E7/E8.
All interpolation, search, physical ranking and checks run on the GPU.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,FLAGS,getstate,save,ident,pulse,get,NV
from w6search import book
from w6path import PathEngine
STATS='length_ok domain boxes truncated roots multiple matched curvature rays aim traced retained_roots patch_failure'.split()
NAMES='image_cost rim_cost rms_mm cap edge distortion min_T R34 stop_over_R34 rim_metric width u v E7thick dP identity interpolation root'.split()
EXTRA={'n':{},'b':{6:'OHARA:L-BBH2'},'z':{6:'CDGM:H-ZLAF69'},'s':{6:'SCHOTT:SF66'},
       'k':{6:'SUMITA:K-PSFn1'},'f':{6:'HOYA:FCD515'},'t':{6:'OHARA:FTL8'},
       'p':{6:'SUMITA:K-GFK68'},'r':{7:'SCHOTT:SF66'},
       'v':{6:'SUMITA:K-GFK68',7:'SCHOTT:SF66'},'h':{6:'CDGM:H-ZLAF69',7:'SCHOTT:SF66'}}
def module():
    h=Path('w6height.cuh').read_text()
    before=h[:h.index('HDEV bool height_base')]
    retain=h[h.index('KERNEL void retainH'):].replace('if(k==1&&i%2==prev%2)w+=1.e2;','')
    wp=Path('w6pupil.cuh').read_text().split('HDEV int pupilSolve')[0]
    j=Path('w6iris.cuh').read_text()
    source='\n'.join((Path('w6ray.cuh').read_text(),Path('../o6height.cuh').read_text(),before,wp,
        j[j.index('DEV double irisP'):j.index('DEV bool irisOuter')],Path('w6bicolor.cuh').read_text(),retain))
    return cp.RawModule(code=source,options=FLAGS+('--Ofast-compile=mid',))
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    tick=time.monotonic()
    doc=dict(params=vars(a),device=ident(),columns=NAMES,official=False,scan=[],
       anchor_check='identity interpolation roots boxes truncated target_axial target_field',
       selection='up to one root retained per geometric sample, ranked by image plus edge first; then two selections')
    mod=module()
    def K(name,num,th,*args):
        mod.get_function(name)((num,),(th,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    engine=PathEngine()
    ref=getstate(a.source);L,_=engine.init([ref])
    names,cat=book()
    marks=getstate(a.pool)
    if marks['params']['source']!=a.source:raise ValueError('different references')
    byid={k['family']:k for k in marks['scan']}
    N=a.samples+1
    bank=cp.empty((N,NV));rows=cp.empty((N,len(NAMES)))
    for name in a.groups:
        if name=='ref':
            start=L;glass=list(ref['glass'])
        else:
            line=byid[name]
            if line['selection'][a.index]<0:raise ValueError(name)
            start=cp.asarray([line['seeds'][a.index]],cp.float64)
            glass=line['glass']
        for scheme in a.variants:
            target=start.copy();ids=list(glass)
            for j,key in EXTRA[scheme].items():
                ids[j]=key
                target[0,37+3*j:40+3*j]=cat[names.index(key),:3]
                target[0,61+3*j:64+3*j]=cat[names.index(key),3:]
            for s,u in enumerate(a.rates):
                key=name+scheme+str(s)
                stats=cp.zeros(len(STATS),cp.int32);check=cp.full(7,1.e66)
                for off in range(0,N,768):
                    K('bcDraw',(min(768,N-off)+31)//32,32,L,start,target,N,off,cp.uint32(a.seed),u,a.span,a.reward,
                         stats,rows,bank,check)
                    pulse()
                if not ((check[0]<1.e-7)&(check[1]<5.e-10)).item():raise RuntimeError(('identity',get(check)))
                ix=cp.empty(2*a.keep,cp.int32);diag=cp.zeros((2*a.keep,len(NAMES)));seeds=cp.zeros((2*a.keep,NV))
                K('retainH',2,128,N,a.keep,rows,bank,ix,diag,seeds)
                pulse()
                row=dict(family=key,glass=ids,selection=ix.get().tolist(),checks=diag.get().tolist(),seeds=seeds.get().tolist(),
                         counts=dict(zip(STATS,stats.get().tolist())),target=u,recovery=get(check))
                print('restore',key,row['counts'],row['selection'],row['checks'][0],flush=True)
                doc['scan'].append(row)
                doc['wall_s']=time.monotonic()-tick
                save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--pool',default='runs/w6iris1.json')
    p.add_argument('--groups',nargs='+',default=['ref','gp2w'])
    p.add_argument('--variants',nargs='+',choices=EXTRA,default=['n'])
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--rates',type=float,nargs='+',default=[1.])
    p.add_argument('--span',type=float,default=1.)
    p.add_argument('--samples',type=int,default=3072)
    p.add_argument('--seed',type=int,default=47251)
    p.add_argument('--reward',type=float,default=.00016)
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not (1<=a.keep<=16 and 1<=a.samples<=98304):raise ValueError('quota')
    main(a)
