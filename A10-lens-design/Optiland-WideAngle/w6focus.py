"""Focal-row chart and chromatic suffix compensation for the wide-angle lens.
Numerical operations, including screening, sorting and spot checks, are in CUDA.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,FLAGS,get,getstate,save,pulse,ident,NV
from w6path import PathEngine
from w6search import book
from w6height import run_opt
def build():
    rd=Path('../Optiland-Doublet')
    rows=(rd/'d6rows.cu').read_text().split('// Coefficients fit')[0]
    roots=(rd/'d6focal.cu').read_text().split('    __device__ static unsigned hash')[0]
    assert '&&geo[7]>0.' in roots
    roots=roots.replace('&&geo[7]>0.','').replace('>=2.','>=1.15')+'\n};\n'
    h=Path('w6height.cuh').read_text()
    c=Path('w6ray.cuh').read_text()
    line='if(h)h[p]=x*x+y*y;'
    assert c.count(line)==1
    c=c.replace(line,line+'''
      if(p==7){hit={x,y,I,J,z,-.5*atten};minstep=walk;return walk>=0.;}
    ''')
    g=Path('w6glass.cuh').read_text()
    red=Path('../Optiland-RMS/round3/r6relay.cu').read_text()
    chunk=red[red.index('D void rfMin'):red.index('extern "C" __global__ void rfEmit')]
    chunk=chunk.replace('D void rfMin','DEV void rfMin').replace('I m','int m').replace('I bins','int bins').replace('I quota','int quota')
    code='\n'.join(('''#define DHD __device__ __noinline__
#define FOCAL_XL (-6.5)
#define FOCAL_XH 6.5
#define FOCAL_TL .04
#define FOCAL_TH 1.1''',rows,roots,Path('../o6focus.cuh').read_text(),
        c,Path('../o6height.cuh').read_text(),h[:h.index('HDEV bool height_base')],
        h[h.index('HDEV bool finiteH'):h.index('DEV double dmap')],
        g[g.index('struct Glass {'):g.index('DEV int slot(')],
        g[g.index('KERNEL void usable'):g.index('DEV void offset(')],chunk,Path('w6focus.cuh').read_text()))
    return cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    begin=time.monotonic()
    data=dict(params=dict(vars(a)),device=ident(),official=False,columns='first second branch cost rms_mm cap edge distortion low_bulk ttl petz row d_error FC_error terminal_correction pivot steps id',
        calibration='recovery residual recovered_residual V offset shear_F shear_C normalized_sensor_A',
        counts='pairs roots admitted ; per arm Newton_steps recovered probe_rays complete retained pairs',
        arms=['d-conjugate','corrected suffix'],scan=[],groups=[],runs=[])
    print('W6 focal',data,flush=True)
    mod=build()
    def K(fn,grid,block,*args):
        mod.get_function(fn)((grid,),(block,),tuple(cp.int32(x) if type(x)==int else x for x in args))
    src=getstate(a.source)
    if not src.get('glass') or None in src['glass'] or src.get('material_relaxation'):raise ValueError('physical source')
    eng=PathEngine()
    initial,_=eng.init([src]);names,cat=book();n=len(cat)
    ref=cp.zeros(1024);bad=cp.zeros(1,cp.int32)
    details=cp.empty(12);ok=cp.empty(n,cp.int32)
    K('usable',(n+127)//128,128,cat,n,ok,int(a.extended))
    K('prepareH',1,64,initial,ref,bad,details)
    ctx=cp.empty(256);cal=cp.empty((3,8))
    K('wfPrepare',1,32,initial,ref,ctx,cal,bad)
    pulse(force=True)
    data.update(reference=get(details),checks=cal.get().tolist(),unique=get(ok.astype(cp.float64).sum().reshape(1)))
    print('WF recovery',data['checks'],bad.get().tolist(),flush=True)
    if bad.item():raise ValueError('failed reference')
    cost=cp.empty((2,n*n));codes=cp.empty((2,n*n),cp.int32)
    bins=8192
    for slot in a.slot:
        k=slot-1
        counts=cp.zeros(15,cp.uint64)
        first=names.index(a.force[0]) if a.force[0]!='-' else -1
        second=names.index(a.force[1]) if a.force[1]!='-' else -1
        if a.force[1]=='-' and slot==7 and not a.unfix:second=names.index(src['glass'][7])
        for off in range(0,n*n,a.blocks*64):
            K('wfScan',min(a.blocks,(n*n-off+63)//64),64,initial,ref,ctx,cat,ok,n,k,a.mask,a.nodes,a.gap,
              a.changes,first,second,off,cost,codes,counts)
            pulse()
        row=dict(slot=slot,counts=counts.get().tolist(),force=[first,second])
        data['groups'].append(row)
        print('WF census',row,flush=True)
        for arm in range(2):
            winners=cp.empty(bins);pos=cp.empty(bins,cp.int32)
            top=cp.empty(a.top+a.skip,cp.int32);tot=cp.zeros(1,cp.int32)
            K('rfCoarse',bins//4,128,cost[arm],n*n,bins,winners,pos)
            K('rfRank',1,256,winners,pos,bins,a.top+a.skip,top,tot)
            pulse()
            stop=tot.item()
            if stop<=a.skip:continue
            num=stop-a.skip
            out=cp.empty((num,NV));diag=cp.zeros((num,18))
            K('wfReplay',(num+31)//32,32,initial,ref,ctx,cat,n,k,arm,a.nodes,a.gap,cost[arm],codes[arm],top[a.skip:],num,out,diag,bad)
            pulse()
            if bad.item():raise ValueError('screen replay')
            # Convert GPU row IDs to the original names only.
            chosen=diag[:,0:2].astype(cp.int32).get().tolist()
            ids=top[a.skip:stop].get().tolist()
            checks=diag.get().tolist();seeds=out.get().tolist()
            for m,(x,y) in enumerate(chosen):
                label='E'+str(slot)+('a' if arm==0 else 'b')+str(m+a.skip)
                gl=list(src['glass']);gl[k]=names[x];gl[k+1]=names[y]
                selected=[-1,-1];selected[arm]=ids[m]
                record=dict(family=label,glass=gl,selection=selected,counts=row['counts'],checks=[checks[m],checks[m]],seeds=[seeds[m],seeds[m]])
                data['scan'].append(record)
                if not m:print('WF top',label,gl[k:k+2],checks[m],flush=True)
        data['wall_s']=time.monotonic()-begin
        save(a.out,data)
    if a.scan or not data['scan']:return
    a.groups=[r['family'] for r in data['scan']]
    a.first_only=False
    run_opt(eng,a,data,begin)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--out',required=True)
    p.add_argument('--slot',nargs='+',type=int,choices=(5,6,7),default=[7,6,5])
    p.add_argument('--force',nargs=2,default=['-','-'])
    p.add_argument('--changes',type=int,choices=(1,2),default=1)
    p.add_argument('--mask',type=int,default=7)
    p.add_argument('--gap',type=float,default=1.)
    p.add_argument('--nodes',type=int,default=2)
    p.add_argument('--blocks',type=int,default=256)
    p.add_argument('--top',type=int,default=4)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--unfix',action='store_true')
    p.add_argument('--extended',action='store_true')
    p.add_argument('--scan',action='store_true')
    p.add_argument('--guide',type=int,choices=(0,1,2),default=2)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--polish',type=int,default=30)
    p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    if not (1<=a.mask<=15 and a.gap>0 and 1<=a.nodes<=12 and 0<a.top<=128 and 0<=a.skip<=512):raise ValueError(a)
    main(a)

