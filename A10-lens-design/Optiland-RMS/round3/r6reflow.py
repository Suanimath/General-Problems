"""Remove a pair, rebuild as a singlet and split the adjacent element.
The same algebra in o6reflow.cuh applies to all air-separated triples.
"""
import argparse
from pathlib import Path
import r6lag as L
import r6relay as R
from r6gpu_search import Batch,empty,down,kernel
from o6host import cp,pulse
def plan(opt,base,g,use,a):
    mod=R.get('\n'.join(('#undef D',Path('../../o6disp.cuh').read_text(),
          Path('../../o6reflow.cuh').read_text(),'#define D __device__ __forceinline__',
          Path('r6reflow.cu').read_text())))
    org=Batch(opt,5,1,(12,24,128),1.e6,2.e-7)
    s,val=org.physical(base)
    q=empty(5,24);rays=empty(24,4);fail=cp.zeros(1,cp.int32)
    ids=cp.empty(len(g),cp.int32);num=cp.zeros(1,cp.int32)
    kernel(mod,'flIndex',1,(len(g),use,ids,num),threads=32)
    kernel(mod,'rfStart',1,(s,q,rays,fail),threads=32)
    rep=cp.zeros((4,8))
    kernel(mod,'flValidate',1,(s,base,rays,rep,fail),threads=32)
    pulse()
    n=num.item()
    doc=dict(reference=down(s),replay=down(rep),invalid=fail.item(),active_spectra=n,
             check='reversal petzval pilot shift penalty pilot_diff refocus_diff rays',
             fields='sampler branch internal_power rank M_um2 penalty refocus d_error length_error petzval_error F_error C_error x y extension g1 g2 g3',
             stats='proposals merged roots finite matched pilot_success stored trial_rays',
             orders=['E12/E3','E32/E1','E45/E6','E65/E4'],
             groups=[],arms=['free interior power','compensated Petzval'])
    print('check',doc['invalid'],doc['replay'],flush=True)
    if fail.item():raise ValueError('calibration')
    N=a.size
    data=empty(2,N,18);cost=empty(2,N)
    bins=4096
    prices=empty(bins);pos=cp.empty(bins,cp.int32)
    out=[]
    for group in a.charts:
        meters=cp.zeros((2,8),cp.uint64)
        fixed=(s,base,g,ids,n,group,a.seed,a.stretch)
        for off in range(0,N,a.batch):
            k=min(N-off,a.batch)
            mod.get_function('flScan')(((k+63)//64,2),(64,),(*fixed,a.price,N,off,k,rays,cost,data,meters))
            pulse()
        stats=down(meters)
        print('scan',group,stats,flush=True)
        rec=dict(chart=group,counts=stats,selected=[])
        doc['groups'].append(rec)
        both=[];lengths=[]
        for m in range(2):
            ix=cp.empty(a.top,cp.int32);cnt=cp.zeros(1,cp.int32)
            kernel(mod,'rfCoarse',bins//4,(cost[m],N,bins,prices,pos))
            kernel(mod,'rfRank',1,(prices,pos,bins,a.top,ix,cnt),threads=256)
            pulse()
            lengths.append(cnt.item());both.append(ix)
        rec['found']=lengths
        count=min(lengths)
        if count<1:continue
        modes=[]
        for m in range(2):
            z=empty(count,64);row=empty(count,18)
            kernel(mod,'flBuild',1,(*fixed,N,both[m],count,data,m,z,row,fail),threads=128)
            pulse()
            if fail.item() or not cp.all(cp.isfinite(z)).item():raise ValueError('replay')
            rec['selected'].append(down(row))
            print('best',group,m,rec['selected'][-1][0],flush=True)
            modes.append(z)
        out.append(cp.stack(modes,axis=1).reshape((2*count,64)))
    if not out:
        L.save(a.out,dict(params=vars(a),variation=doc));raise RuntimeError('no roots')
    x=cp.concatenate(out,axis=0)
    if len(x)<2*a.keep:
        L.save(a.out,dict(params=vars(a),variation=doc));raise RuntimeError('too few')
    return x,doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--charts',nargs='+',type=int,choices=range(4),default=[0,1,2,3])
    p.add_argument('--seed',type=int,default=1741)
    p.add_argument('--size',type=int,default=131072)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--stretch',type=float,default=1.)
    p.add_argument('--price',type=float,default=1000.)
    p.add_argument('--top',type=int,default=8)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--steps',type=int,default=58)
    p.add_argument('--polish',type=int,default=70)
    p.add_argument('--rule',nargs=3,type=int,default=[5,5,9])
    p.add_argument('--dry',action='store_true')
    a=p.parse_args()
    if a.top>128:raise ValueError('top')
    if Path(a.out).exists():raise FileExistsError(a.out)
    a.radau=True
    L.run(a,plan,('free split','curvature constrained split'))
