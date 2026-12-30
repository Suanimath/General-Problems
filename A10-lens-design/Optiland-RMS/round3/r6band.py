"""Neighboring R6 slots with full prefix and suffix and real F-C transfer."""
from pathlib import Path
import argparse
import r6relay as relay
import r6lag as L
from o6host import cp,pulse
from r6gpu_search import Batch,empty,kernel,down
def method(opt,base,g,use,a):
    src=Path('r6canon.cu').read_text()
    order=Path('r6shear.cu').read_text()
    code=[src[src.index('__device__ __noinline__ bool rpAim'):src.index('extern "C" __global__ void rpCheck')],
       Path('../../o6cross.cuh').read_text().split('// Pair table')[0],Path('../../o6quarter.cuh').read_text(),
       Path('../../o6band.cuh').read_text(),Path('r6band.cu').read_text(),order[order.index('extern "C" __global__ void rsOrder'):]]
    mod=relay.get('\n'.join(code))
    org=Batch(opt,5,1,(12,24,128),1.e6,2.e-7)
    f,val=org.physical(base)
    q=empty(5,24);launch=empty(24,4);bad=cp.zeros(1,cp.int32)
    kernel(mod,'rfStart',1,(f,q,launch,bad),threads=32)
    pulse()
    if bad.item():raise RuntimeError('invalid initial aim')
    doc=dict(frames=down(q),groups=[],reference=down(f),base_score=down(val),
       columns='spot_um2 refocus_mm high14_um2 split14_um2 AF_minus_AC_um distortion shape color d_error height slope boxes nroots index glass1 glass2',
       counts='trials boxes truncated roots multiple bad_patch basic_replay chromatic_replay basic_trace chromatic_trace attempted_rays propagations both',
       control='same d heights at front-lens exit and same air slope as original',
       calibration='recovery polynomial roots boxes truncated height slope')
    n=len(g);w=a.width;N=1+a.rounds*w*w
    rank=empty(2,N);states=empty(2,N,64);rep=empty(2,N,16);z=[]
    for slot in a.pairs:
        k=slot-1
        its=cp.full((2,w),-1,cp.int32)
        kernel(mod,'rbSet',2,(base,g,use,n,k,w,its),shared=8*n)
        if cp.any(its<0).item() or cp.any(its[:,0]!=base[0,42+k:44+k]).item():raise RuntimeError(('id',down(its)))
        cnt=cp.zeros(13,cp.int32);cal=cp.full(7,1.e60)
        for off in range(0,N,1024):
            kernel(mod,'rbDraw',(min(1024,N-off)+31)//32,
                  (f,base,q,g,its,w,k,off,N,a.changes,a.seed,a.spread,a.region,a.penalty,cnt,rank,states,rep,cal),threads=32)
            pulse()
        print('recover',slot,down(cal),down(cnt),flush=True)
        row=dict(slot=slot,ids=down(its),counts=down(cnt),calibration=down(cal))
        doc['groups'].append(row)
        if not ((cal[0]<2.e-7)&(cal[1]<1.e-8)).item():raise RuntimeError(('reference',slot,down(cal)))
        I=cp.empty((a.top,2),cp.int32);t=cp.zeros(1,cp.int32)
        kernel(mod,'rsOrder',1,(rank,N,a.top,I,t),threads=256)
        pulse()
        b=t.item();row['paired']=b
        if not b:continue
        X=empty(2*b,64);info=empty(2*b,16)
        kernel(mod,'rsSelect',2*b,(states,rep,I,N,X,info),threads=64)
        pulse()
        if not cp.all(cp.isfinite(X)).item():raise RuntimeError('nonfinite')
        z.append(X)
        row.update(chosen=down(info),index=down(I[:b]))
        print('paired',slot,b,row['chosen'][:2],flush=True)
    if not z or (sum(len(c) for c in z)<2*a.keep and not a.dry):
        L.save(a.out,dict(params=vars(a),variation=doc))
        raise ValueError('insufficient candidates')
    return cp.concatenate(z,axis=0),doc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pairs',type=int,nargs='+',choices=range(1,6),default=[1,2,3,4,5])
    p.add_argument('--width',type=int,default=40)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--changes',type=int,default=2,choices=[1,2])
    p.add_argument('--seed',type=int,default=9793)
    p.add_argument('--region',type=float,default=1.)
    p.add_argument('--spread',type=float,default=1.)
    p.add_argument('--penalty',type=float,default=120.)
    p.add_argument('--top',type=int,default=10)
    p.add_argument('--keep',type=int,default=6)
    p.add_argument('--steps',type=int,default=39)
    p.add_argument('--polish',type=int,default=67)
    p.add_argument('--rule',type=int,nargs=3,default=[5,5,9])
    p.add_argument('--out',required=True)
    p.add_argument('--dry',action='store_true')
    a=p.parse_args();a.radau=True
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not (1<=a.rounds and 2<=a.width and a.width*a.width*a.rounds<=85000 and a.region>.01):raise ValueError('quota')
    L.run(a,method,('nominal height and air slope','restored change of F-C transfer'))
