"""Two nested exact three-glass tables on a physical or a virtual reference.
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
    extra='\n'.join(Path(f).read_text() for f in ('r6tri.cu','../../o6tri.cuh','r6arc.cu','r6six.cu'))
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
    slots=cp.asarray(hidden,cp.int32)
    whole=len(a.cost)*a.parents
    N=whole*a.accept
    dest=cp.empty((N,6),cp.int32)
    idx=cp.empty(N,cp.int32)
    origin=cp.empty((whole,6),cp.int32)
    pidx=cp.empty(whole,cp.int32)
    for i,cost in enumerate(a.cost):
        P=empty(1,19,19);diag=cp.zeros(5)
        kernel(mod,'ssProfile',1,(Q,slots,cost,P,diag),threads=1)
        if diag[0].item()<=0. or diag[1].item()>1.e-6:raise ValueError(('profile check',down(diag)))
        print('profile',cost,down(diag),flush=True)
        tab,row=trilist(mod,v,g,use,P,first,a)
        stat=cp.zeros(2,cp.int32)
        kernel(mod,'arcAppend',1,(tab,g,base,a.width,a.skip,a.required,a.parents,i*a.parents,1,origin,pidx,stat),threads=1)
        if stat[1].item()!=a.parents:raise ValueError(('no parents',down(stat)))
        row.update(check=down(diag),weight=cost,obtained=down(stat))
        doc['proposals'].append(row)
    doc.update(parents=down(origin),parent_indices=down(pidx))
    for i in range(whole):
        t0=time.monotonic()
        current=v.copy()
        out=empty(1,19,19)
        dd=empty(1)
        kernel(mod,'arcFixed',1,(Q,v,g,base,slots,origin[i],cp.int32(1),current,out,dd))
        w,row=trilist(mod,current,g,use,out,hidden,a)
        temp=cp.asarray(row['values'],cp.float64)
        report=empty(a.width,4)
        kernel(mod,'ssVerify',(a.width+127)//128,(Q,v,g,w,base,temp,a.width,report))
        if cp.any(report[:,1]>5.e-11).item():raise ValueError('forced condition error')
        allow=cp.zeros(2,cp.int32)
        kernel(mod,'arcAppend',1,(w,g,base,a.width,0,a.changes,a.accept,i*a.accept,1,dest,idx,allow),threads=1)
        if allow[1].item()!=a.accept:raise ValueError(('partial group',down(allow),down(w[:4])))
        row.update(parent=i,offset=i*a.accept,clamped_score=down(dd),nstrict=down(allow),wall_s=time.monotonic()-t0,
                   full_check=down(report))
        doc['groups'].append(row)
        print('real table',i,down(report[0]),row['ids'][0],row['nstrict'],flush=True)
    z=cp.repeat(base,2*N,axis=0);z[1::2]=v
    doc.update(chosen_ranks=down(idx),endpoints=down(dest),before_real=budget(opt))
    return finish(opt,mod,z,dest,g,use,base,doc,a)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',default='runs/r6arc02.json')
    p.add_argument('--node',type=int,default=3)
    p.add_argument('--first',default='134')
    p.add_argument('--cost',type=float,nargs='+',default=[0.,.00012,.003])
    p.add_argument('--parents',type=int,default=6)
    p.add_argument('--required',type=int,default=2)
    p.add_argument('--tangent',type=int,choices=[0,1],default=1)
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--accept',type=int,default=3)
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
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.skip+a.parents<=a.width<=256 and a.accept<=a.width and a.skip>=0 and a.slice%16==0 and a.slice>0
      and 1<=a.stages<=32 and len(set(a.first))==3 and len(a.first)==3 and set(a.first)<=set('123456')):raise ValueError()
    L.run(a,method,('direct from physical f4n5','via real-ray reoptimized virtual chord'))

