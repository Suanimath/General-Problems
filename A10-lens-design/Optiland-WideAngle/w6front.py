"""Inverse front relay at given E3 bending. GPU-only generation and two matched rankers."""
import time,argparse
from pathlib import Path
from w6gpu import FLAGS,cp,get,ident,pulse,save,getstate,NV
from w6path import PathEngine
from w6search import book
STATS='samples real_roots roots both transfer curvature thickness rays aiming_passes traceable retained'.split()
NAMES='finite rim rms_mm cap edge distortion min_bulk rim_vs_center_dlogI r34 r1 r2 c4 c3 root petzval_error transfer_error roots sample'.split()
CASES={'src':None,'b':'OHARA:BAH28','k':'SUMITA:K-GFK68','l':'OHARA:LAM58',
       't':'OHARA:S-TIM27','s':'SCHOTT:SF66','p':'SUMITA:K-PG395','f':'OHARA:FTL8',
       'z':'CDGM:H-ZLAF69','g':'MISC:Rubin-grey'}
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    src=getstate(a.source)
    s,_=PathEngine().init([src])
    names,cat=book()
    h=Path('w6height.cuh').read_text()
    code='\n'.join((Path('w6ray.cuh').read_text(),Path('../o6height.cuh').read_text(),
                    h[:h.index('HDEV bool height_base')],h[h.index('KERNEL void retainH'):],
                    Path('w6front.cuh').read_text()))
    mod=cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
    def K(label,grid,block,*args):
        mod.get_function(label)(grid,(block,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    data=dict(device=ident(),params=vars(a),official=False,columns=NAMES,arms=['finite','rim'],scan=[],runs=[])
    print('Front relay',data,flush=True)
    raw=cp.empty((2*a.samples,len(NAMES)))
    bank=cp.empty((2*a.samples,NV))
    ks=['src']+[k for k in a.groups if k!='src']
    target=cp.repeat(s,len(ks),axis=0)
    glasses=[CASES[k] or src['glass'][1] for k in ks]
    ix=cp.asarray([names.index(x) for x in glasses],cp.int32)
    target[:,40:43]=cat[ix,:3];target[:,64:67]=cat[ix,3:]
    for i,key in enumerate(ks):
        g=list(src['glass']);g[1]=glasses[i]
        for b in a.bands:
            cc=cp.zeros(len(STATS),cp.int32);test=cp.empty(1)
            for j in range(0,a.samples,512):
                K('frontF',((min(a.samples-j,512)+63)//64,),64,s,target[i],a.samples,j,b,cp.uint32(a.seed),
                  cc,raw,bank,test)
                pulse()
            if i==0 and cp.any(test>1.e-9).item():raise ValueError(('inversion',get(test)))
            chosen=cp.empty(2*a.keep,cp.int32)
            diag=cp.zeros((2*a.keep,len(NAMES)));out=cp.zeros((2*a.keep,NV))
            K('retainH',(2,),128,2*a.samples,a.keep,raw,bank,chosen,diag,out)
            pulse()
            row=dict(family=key+str(b),glass=g,counts=dict(zip(STATS,cc.get().tolist())),
                     selection=chosen.get().tolist(),checks=diag.get().tolist(),seeds=out.get().tolist())
            if not i:row.update(recovery=get(test))
            print('scan',row['family'],cc.get().tolist(),row['selection'],diag[:,2].get().tolist(),flush=True)
            data['scan'].append(row)
            data['wall_s']=time.monotonic()-start
            save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',choices=list(CASES),default=list(CASES))
    p.add_argument('--bands',type=int,nargs='+',choices=range(5),default=[0,1,2,3,4])
    p.add_argument('--samples',type=int,default=4096)
    p.add_argument('--keep',type=int,default=1)
    p.add_argument('--seed',type=int,default=132)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not (1<=a.keep<=16):raise ValueError()
    main(a)
