"""Two-sided triplet remapping, same-budget ranking. CUDA FP64."""
from pathlib import Path
import argparse
from o6host import cp,pulse
import r6lag as L
from r6gpu_search import empty,kernel,down,Batch,read
def get():
    audit=Path('r6gpu_audit.cu').read_text().split('extern "C" __global__ void raycheck')[0]
    core=Path('r6relay.cu').read_text()
    code='\n'.join(('#define FREF 49.50000002',audit,core[:core.index('// q k:')],
          core[core.index('D double sqRF'):core.index('struct FR {')],
          core[core.index('D double negative'):core.index('__device__ __noinline__ double probeRF')],
          core[core.index('__device__ unsigned rfMix'):core.index('D bool sameRF')],
          core[core.index('D void rfMin'):core.index('extern "C" __global__ void rfEmit')],
          Path('r6canon.cu').read_text()))
    return cp.RawModule(code=code,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true','--Ofast-compile=mid'))
def method(opt,base,g,use,a):
    mod=get()
    batch=Batch(opt,5,1,(12,24,128),1.e6,2.e-7)
    f,val=batch.physical(base)
    diag=empty(42);bad=cp.zeros(1,cp.int32)
    kernel(mod,'rpCheck',1,(f,diag,bad),threads=64)
    pulse()
    print('triplet recovery',down(diag),down(bad),flush=True)
    if bad.item():raise ValueError('triplet reference')
    doc=dict(reference=down(f),values=down(val),calibration=down(diag),groups=[],
         fields='mean_um2 shift_mm high14_um2 split14_um2 AF_minus_AC_um dist14 magnification shear entrance petz_change gap error sample root',
         counts='both_has_solutions root_pairs transfer mechanical traced rays subtraces positions')
    z=base.copy()
    if a.glass:
        earlier=read(a.glass)
        names=earlier['catalog']['order']
        cat=read('glass.json')
        cat.update(read('runs/q4_catalog.json')['new'])
        if names!=list(cat):raise ValueError('catalog order')
        change=cp.asarray(earlier['chosen'][a.row],cp.float64)
        z[0,24:48]=change[24:48]
        if not cp.allclose(g[z[0,42:48].astype(cp.int32)].ravel(),z[0,24:42],rtol=0.,atol=1.e-14).item():
            raise ValueError('not a physical lens')
    bins=4096;n=a.samples
    cost=empty(2,n)
    code=cp.empty((2,n),cp.int32)
    best=[]
    for band in a.band:
        cnt=cp.zeros(8,cp.uint64)
        for off in range(0,n,a.blocks*64):
            kernel(mod,'rpScan',min(a.blocks,(n-off+63)//64),(f,z,band,a.seed,a.vary,a.relax,n,off,cost,code,cnt),threads=64)
            pulse()
        row=dict(band=band,counts=down(cnt));doc['groups'].append(row)
        print('triplets',row,flush=True)
        Q=a.top+a.skip
        top=cp.empty((2,Q),cp.int32);total=cp.zeros(2,cp.int32)
        for arm in range(2):
            vals=empty(bins);ix=cp.empty(bins,cp.int32)
            kernel(mod,'rfCoarse',bins//4,(cost[arm],n,bins,vals,ix))
            kernel(mod,'rfRank',1,(vals,ix,bins,Q,top[arm],total[arm:]),threads=256)
        pulse()
        # GPU generates the common count. Host allocates its output buffers.
        if cp.any(total!=total[0]).item():raise ValueError('ranker support')
        size=total[0].item()
        if size<=a.skip:continue
        rows=size-a.skip
        lenses=empty(2*rows,64);info=empty(2*rows,14)
        for arm in range(2):
            kernel(mod,'rpPack',(rows+31)//32,(f,z,band,a.seed,a.vary,a.relax,arm,rows,
              top[arm,a.skip:],code[arm],lenses,info,bad),threads=32)
        pulse()
        if bad.item() or not cp.all(cp.isfinite(lenses)).item():raise RuntimeError('replay')
        best.append(lenses)
        row.update(chosen=down(info))
        print('picked',band,row['chosen'][:2],flush=True)
    if not best:
        L.save(a.out,dict(params=vars(a),variation=doc))
        raise ValueError('no seeds')
    out=cp.concatenate(best,axis=0)
    if len(out)<2*a.keep and not a.dry:
        L.save(a.out,dict(params=vars(a),variation=doc,initial=down(out)))
        raise ValueError('not enough seeds')
    return out,doc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--samples',type=int,default=16384)
    p.add_argument('--blocks',type=int,default=48)
    p.add_argument('--band',type=int,nargs='+',choices=range(6),default=[0,1,2,3,4,5])
    p.add_argument('--seed',type=int,default=53213)
    p.add_argument('--vary',type=int,choices=(0,1),default=1)
    p.add_argument('--relax',type=int,choices=(0,1),default=0)
    p.add_argument('--glass')
    p.add_argument('--row',type=int,default=0)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--top',type=int,default=8)
    p.add_argument('--keep',type=int,default=4)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--steps',type=int,default=44)
    p.add_argument('--polish',type=int,default=67)
    p.add_argument('--rule',nargs=3,type=int,default=[5,5,9])
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.keep<=a.top and 0<a.blocks and a.skip>=0 and a.samples>=32):raise ValueError()
    a.radau=True
    L.run(a,method,('ordinary finite spots','emphasize 14 degree astigmatism'))

