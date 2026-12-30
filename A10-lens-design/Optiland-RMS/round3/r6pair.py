"""A parent triplet and exact two-glass children on a physical or a virtual reference.
Host performs input/output and schedules fixed kernel calls only.
"""
import time,argparse
from pathlib import Path
import r6cone as C
import r6lag as L
from r6gpu import read,check,module,launch
from r6free import gram,response
from r6arc import finish
from r6tri import trilist
from r6gpu_search import Batch,kernel,empty,down,budget
from o6host import cp,pulse

def method(opt,base,g,use,a):
    extra='\n'.join(Path(f).read_text() for f in ('r6tri.cu','../../o6tri.cuh','r6arc.cu','r6six.cu','r6pair.cu'))
    extra=extra.replace('r>near*near','(near<0.||r>near*near)')
    mod=C.build(False,True,'hard',extra)
    if a.node:
        old=read(a.start)
        v=cp.asarray([old['variation']['virtual'][a.node-1]['states'][a.tangent]],cp.float64)
    else:v=base.copy()
    v[:,42:48]=base[:,42:48] # placeholders for the inactive group only
    doc=dict(groups=[],stages=[],proposals=[],reference='f4n5',virtual=bool(a.node),
            profile_fields='scaled_pivot solve_error symmetry original profiled',
            joint_fields='full_Q contraction_error changed_bitset changed_count',
            path='alternating direct and chord continuation to the same real destinations')
    fine=Batch(opt,5,1,(16,32,128),1.e6,4.e-7)
    f,val=fine.physical(v)
    audit=module('r6gpu_audit.cu')
    ref=read('models/f4n5.report.json')
    launch(audit,'setup',1,(f,f,0.,5,f,1),1)
    doc['reference_trace']=check(audit,f,5,ref['score'],32,128,.351,1440,1.,15)
    print('reference is virtual',bool(a.node),doc['reference_trace'],flush=True)
    Q,S,A,d,mask=response(mod,v,g,cp.zeros((1,6),cp.int32),a,gram(opt,mod,v,fine.p),0)
    if d[0,0].item() or val[0,3].item():raise RuntimeError('invalid reference')
    doc.update(refstate=down(v),raw=down(val),root=down(d),active=down(mask),metric=down(Q))
    first=tuple(int(k)-1 for k in a.first)
    hidden=tuple(k for k in range(6) if k not in first)
    pin=a.fix-1
    hidden=tuple(k for k in hidden if k!=pin)
    if len(hidden)!=2:raise ValueError('fixed slot overlaps first group')
    slots=cp.asarray(hidden,cp.int32)
    count=len(a.cost)*a.parents
    n=len(g)
    if count>n:raise ValueError('too many parents')
    pinQ=empty(1,19,19)
    kernel(mod,'pcPin',1,(Q,v,base,cp.int32(pin),pinQ))
    parents=cp.empty((count,6),cp.int32)
    for i,cost in enumerate(a.cost):
        P=empty(1,19,19);diag=cp.zeros(5)
        kernel(mod,'pcProfile',1,(pinQ,slots,cost,P,diag),threads=1)
        if diag[0].item()<=0. or diag[1].item()>1.e-6:raise ValueError(('profile check',down(diag)))
        tab,row=trilist(mod,v,g,use,P,first,a)
        parents[i*a.parents:(i+1)*a.parents]=tab[a.skip:a.skip+a.parents]
        print('profile',cost,down(diag),row['ids'][0],flush=True)
        row.update(check=down(diag),weight=cost)
        doc['proposals'].append(row)
    bias=empty(count,7)
    stats=cp.zeros(3,cp.int32)
    kernel(mod,'pcBase',count,(Q,slots,g,v,base,parents,cp.int32(a.required),bias,stats),threads=32)
    E=empty(3,n,n)
    mod.get_function('pcEdge')(((n*n+127)//128,3),(128,),(Q,slots,g,v,base,cp.int32(n),use,cp.int32(a.force),cp.int32(count),bias,E,stats))
    pulse()
    if cp.any(stats<=0).item():raise RuntimeError(('no children or parents',down(stats)))
    width=a.width
    cap=(count+15)//16*16
    rows=empty(cap*n,2)
    for i in range(0,cap,a.slice):
        mod.get_function('triMin')(((n+15)//16,(min(cap-i,a.slice)+15)//16),(256,),(E,cp.int32(n),cp.int32(i),rows))
        pulse()
    def reduce(m):
        while len(m)>width:
            b=(len(m)+511)//512
            t=empty(b*width,2)
            kernel(mod,'triMerge',b,(m,cp.int32(len(m)),cp.int32(width),t),threads=256)
            m=t;pulse()
        return m
    top=reduce(rows[:count*n])
    cand=empty(n*width,2)
    mod.get_function('triFull')(((n+127)//128,width),(128,),(top,E,cp.int32(n),cand))
    best=reduce(cand)
    full=cp.empty((width,6),cp.int32);values=empty(width,3);orig=cp.empty(width,cp.int32)
    kernel(mod,'pcIds',width,(best,slots,parents,cp.int32(n),full,values,orig),threads=32)
    report=empty(width,4)
    kernel(mod,'ssVerify',(width+127)//128,(Q,v,g,full,base,values,width,report))
    if not cp.all(cp.isfinite(report)).item() or cp.any(report[:,1]>5.e-11).item():raise ValueError('conditioned cost')
    dest=cp.empty((a.accept,6),cp.int32);idx=cp.empty(a.accept,cp.int32)
    allow=cp.zeros(2,cp.int32)
    kernel(mod,'arcAppend',1,(full,g,base,width,0,a.changes,a.accept,0,1,dest,idx,allow),threads=1)
    pulse()
    if allow[1].item()!=a.accept:raise ValueError(('not enough unique endpoints',down(allow)))
    doc.update(parents=down(parents),surviving=down(stats),children=down(full),conditional_parent=down(orig),
               joint_checks=down(report),chosen_ranks=down(idx),chosen_counts=down(allow),endpoints=down(dest),before_real=budget(opt))
    print('cross',doc['surviving'],doc['chosen_counts'],doc['joint_checks'][0],doc['endpoints'][:4],flush=True)
    z=cp.repeat(base,2*a.accept,axis=0);z[1::2]=v
    return finish(opt,mod,z,dest,g,use,base,doc,a)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',default='runs/r6arc02.json')
    p.add_argument('--node',type=int,default=3)
    p.add_argument('--first',default='134')
    p.add_argument('--cost',type=float,nargs='+',default=[.00012,.003,.05,1.2])
    p.add_argument('--parents',type=int,default=128)
    p.add_argument('--required',type=int,default=2)
    p.add_argument('--tangent',type=int,choices=[0,1],default=1)
    p.add_argument('--width',type=int,default=192)
    p.add_argument('--accept',type=int,default=28)
    p.add_argument('--changes',type=int,default=3)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--minrad',type=float,default=-1.)
    p.add_argument('--maxrad',type=float,default=12.)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--slice',type=int,default=16)
    p.add_argument('--stages',type=int,default=5)
    p.add_argument('--corrections',type=int,default=4)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--steps',type=int,default=26)
    p.add_argument('--polish',type=int,default=38)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--radau',action='store_true')
    p.add_argument('--rule',type=int,nargs=3,default=(5,5,9))
    p.add_argument('--out',required=True)
    p.add_argument("--fix",type=int,choices=range(1,7),default=6)
    p.add_argument("--force",type=int,choices=(0,1),default=0)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.skip+a.parents<=a.width<=256 and a.accept<=a.width and a.skip>=0 and a.slice%16==0 and a.slice>0
      and 1<=a.stages<=32 and len(set(a.first))==3 and len(a.first)==3 and set(a.first)<=set('123456')):raise ValueError()
    L.run(a,method,('direct from physical f4n5','via real-ray reoptimized virtual chord'))

