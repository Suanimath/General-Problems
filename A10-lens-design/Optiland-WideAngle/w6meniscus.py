"""Physical glass E2, matched meniscus at E2/3, high thickness branches.
Enumerate a shared table of meniscus geometries over the entire material list.
"""
from pathlib import Path
import time,argparse
from w6gpu import cp,FLAGS,get,getstate,save,pulse,NV,ident
from w6path import PathEngine
from w6search import book

STATS='samples exact_roots roots both transfer curvature thickness rays aiming_passes traceable retained'.split()
NAMES='finite rim rms_mm cap edge distortion min_bulk rim_vs_center_dlogI r34 r1 r2 glass t2 g23 petzval_error transfer_error c4 c3'.split()
def build():
    h=Path('w6height.cuh').read_text()
    g=Path('w6glass.cuh').read_text()
    t=Path('w6front.cuh').read_text()
    keep=h[h.index('KERNEL void retainH'):]
    keep=keep.replace('if(k==1&&i%2==prev%2)w+=1.e2;','')
    keep=keep.replace('if(k>1&&rec[11]==summary[prev*WHD+11]&&rec[12]==summary[prev*WHD+12])w+=1.e1;',
                      'if(rec[11]==summary[prev*WHD+11])w=1.e35;')
    code='\n'.join((Path('w6ray.cuh').read_text(),Path('../o6height.cuh').read_text(),
        g[g.index('struct Glass {'):g.index('DEV int slot(')],g[g.index('KERNEL void usable'):g.index('DEV void offset(')],
        h[:h.index('HDEV bool height_base')],keep,t[t.index('HDEV bool probeF'):t.index('KERNEL void frontF')],
        Path('w6meniscus.cuh').read_text()))
    return cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    mod=build()
    def K(label,grid,block,*args):
        mod.get_function(label)(grid,(block,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    src=getstate(a.source)
    if not src.get('glass') or None in src['glass'] or src.get('material_relaxation'):raise ValueError('physical source')
    s,_=PathEngine().init([src])
    names,cat=book()
    n=len(names)
    N=n*a.samples+1
    mask=cp.empty(n,cp.int32)
    K('usable',((n+127)//128,),128,cat,n,mask,int(a.extended))
    data=dict(device=ident(),params=vars(a),official=False,columns=NAMES,arms=['finite','rim'],
              samples_per_material=a.samples,unique=get(mask.astype(cp.float64).sum().reshape(1)),scan=[],groups=[],runs=[])
    print('front meniscus',data,flush=True)
    raw=cp.empty((2*N,len(NAMES)));bank=cp.empty((2*N,NV));mat=cp.empty(2*N,cp.int32)
    for shape in a.shapes:
        for gap in a.gaps:
            for style in a.style:
                label=('free' if style else 'pet')+str(shape)+str(gap)
                test=cp.full(1,1.e60)
                stat=cp.zeros(len(STATS),cp.int32)
                for off in range(0,N,512):
                    K('menScan',((min(N-off,512)+63)//64,),64,s,cat,mask,n,N,off,style,gap,shape,
                       cp.uint32(a.seed),stat,raw,bank,test,mat)
                    pulse()
                if not cp.all(test<1.e-8).item():raise RuntimeError(('transfer',label,get(test)))
                chosen=cp.empty(2*a.keep,cp.int32);diag=cp.zeros((2*a.keep,len(NAMES)));out=cp.zeros((2*a.keep,NV))
                K('retainH',(2,),128,2*N,a.keep,raw,bank,chosen,diag,out)
                ix=cp.where(chosen>=0,mat[cp.maximum(0,chosen)],-1)
                pulse(force=True)
                ids=ix.get().tolist()
                choice=chosen.get().tolist()
                d=diag.get().tolist();u=out.get().tolist()
                rec=dict(group=label,counts=dict(zip(STATS,stat.get().tolist())),recovery=get(test),indices=ids,selection=choice)
                data['groups'].append(rec)
                lines=[]
                for j,k in enumerate(ids):
                    if k<0:continue
                    glass=list(src['glass']);glass[1]=names[k]
                    arm=j%2
                    key=label+('a' if not arm else 'b')+str(j//2)
                    valid=[-1,-1];valid[arm]=choice[j]
                    data['scan'].append(dict(family=key,glass=glass,counts=rec['counts'],selection=valid,
                                             checks=[d[j],d[j]],seeds=[u[j],u[j]]))
                    lines.append((key,names[k],d[j][2],d[j][12]))
                print('meniscus',label,stat.get().tolist(),lines[:3],flush=True)
                data['wall_s']=time.monotonic()-t
                save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--samples',type=int,default=32)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--shapes',type=int,nargs='+',choices=range(4),default=[0,1])
    p.add_argument('--gaps',type=int,nargs='+',choices=range(3),default=[0,1,2])
    p.add_argument('--style',type=int,nargs='+',choices=range(2),default=[0,1])
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--seed',type=int,default=5531)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not (1<=a.samples<=144 and 1<=a.keep<=16):raise ValueError(a)
    main(a)
