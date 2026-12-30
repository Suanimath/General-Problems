"""Condition a real three-glass search on reoptimized points on a virtual chord.
All arithmetic, transport, screening, selection and tracing on CUDA.
"""
from pathlib import Path
from itertools import combinations
import argparse,time
import r6cone as C
import r6lag as L
from r6free import gram,response
from r6tri import trilist
from r6gpu_search import Batch,kernel,empty,down,budget
from o6host import cp,pulse

def method(opt,base,g,use,a):
    extra='\n'.join(Path(f).read_text() for f in ('r6tri.cu','../../o6tri.cuh','r6arc.cu'))
    mod=C.build(False,True,'hard',extra)
    doc=dict(virtual=[],groups=[],stages=[],
          reference='f4n5',fields='failed normalized_stationarity equality_error score min_slack min_mu max_complementarity active_count',
          quality='penalized, unregularized mean square um^2, min slack, tracing failure',
          fine_grid=[16,32,128],real='all candidate endpoints must be legal catalogue spectra')
    target=cp.asarray([a.goal],cp.int32)
    # Two variants of the tangent model on the common virtual path. These
    # remain diagnostics and never enter the real arm score table.
    ref=Batch(opt,5,2,(7,14,48),2.e5,5.e-7)
    fine=Batch(opt,5,2,(16,32,128),2.e5,5.e-7)
    v=cp.repeat(base,2,axis=0)
    doc['base']=down(fine.evaluate(v)[3])
    print('baseline',doc['base'][0],flush=True)
    order=[tuple(int(i)-1 for i in x) for x in a.which]
    if any(x not in list(combinations(range(6),3)) for x in order):raise ValueError('order must be ascending')
    N=len(a.nodes)*len(order)*len(a.clamp)*a.accept
    dest=cp.empty((N,6),cp.int32)
    idx=cp.empty(N,cp.int32)
    z=cp.repeat(base,2*N,axis=0)
    offset=0
    for i in range(1,max(a.nodes)+1):
        left=a.parts-i+1
        Q,S,A,diag,sig=response(mod,v,g,target,a,gram(opt,mod,v,ref.p),-left)
        trace=empty(2,4)
        kernel(mod,'rtMove',2,(v,g,target,S,Q,left,a.scale,trace))
        _,q=ref.optimize(v,a.anchorsteps,3,.75)
        f=fine.evaluate(v)[3]
        Q,S,A,d,mask=response(mod,v,g,target,a,gram(opt,mod,v,ref.p),0)
        doc['virtual'].append(dict(at=i,base_predict=down(trace),pred_check=down(diag),states=down(v),
           approx=down(q),quality=down(f),diag=down(d),active=down(mask)))
        print('virtual',i,down(f),down(d[:,0]),flush=True)
        if i not in a.nodes:continue
        u=a.tangent
        if d[u,0].item() or f[u,3].item():raise RuntimeError('invalid intermediate')
        for clamp in a.clamp:
            for opened in order:
                t0=time.monotonic()
                current=v[u:u+1].copy()
                fix=cp.asarray(opened,cp.int32)
                out=empty(1,19,19)
                dd=empty(1)
                kernel(mod,'arcFixed',1,(Q[u],v[u],g,base,fix,target,cp.int32(clamp),current,out,dd))
                w,row=trilist(mod,current,g,use,out,opened,a)
                allow=cp.zeros(2,cp.int32)
                kernel(mod,'arcAppend',1,(w,g,base,a.width,a.skip,a.changes,a.accept,offset,
                  int(not a.repeat),dest,idx,allow),threads=1)
                if allow[1].item()!=a.accept:raise ValueError(('partial group',down(allow),down(w[:4])))
                z[2*offset+1:2*(offset+a.accept):2]=current
                row.update(at=i,clamp=clamp,offset=offset,clamped_score=down(dd),nstrict=down(allow),wall_s=time.monotonic()-t0)
                doc['groups'].append(row)
                print('opened',i,clamp,opened,row['values'][0],row['ids'][0],row['nstrict'],flush=True)
                offset+=a.accept
    if N!=offset:raise RuntimeError('wrong group size')
    doc.update(chosen_ranks=down(idx),endpoints=down(dest),before_real=budget(opt))
    return finish(opt,mod,z,dest,g,use,base,doc,a)

def finish(opt,mod,z,dest,g,use,base,doc,a):
    b=len(z)
    batch=Batch(opt,5,b,(4,8,20),2.e4,6.e-7)
    rep=empty(b,4)
    # Even and odd get the same original target, full sweep counts and
    # QPs at zero mandatory step (free all contact sets in correctors).
    for left in range(a.stages,0,-1):
        Q,S,A,diag,sig=response(mod,z,g,dest,a,gram(opt,mod,z,batch.p),0)
        kernel(mod,'rtMove',b,(z,g,dest,S,Q,left,a.scale,rep))
        _,quality=batch.optimize(z,a.corrections,3,.85)
        pulse()
        doc['stages'].append(dict(remaining=left,diagnostics=down(diag),model=down(rep),active=down(sig),quality=down(quality)))
        print('corrected',left,down(quality[:2]),flush=True)
    check=empty(b,3)
    kernel(mod,'cnreal',b,(z,g,use,len(g),base,check),threads=1)
    if cp.any(check[:,0]!=0.).item() or cp.any(check[:,1]<1.).item():raise RuntimeError('unchanged or noncatalogue')
    doc.update(final_material_check=down(check),trace_budget=budget(opt))
    return z,doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--goal',nargs=6,type=int,default=[1047,59,1539,1177,393,30])
    p.add_argument('--which',nargs='+',default=['134'])
    p.add_argument('--nodes',nargs='+',type=int,default=[1,2,3])
    p.add_argument('--clamp',nargs='+',type=int,choices=[0,1],default=[0])
    p.add_argument('--parts',type=int,default=7)
    p.add_argument('--anchorsteps',type=int,default=12)
    p.add_argument('--tangent',type=int,choices=[0,1],default=1)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--accept',type=int,default=10)
    p.add_argument('--changes',type=int,default=2)
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--minrad',type=float,default=.00001)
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
    if not(1<=a.skip+a.accept<=a.width<=256 and a.skip>=0 and a.slice%16==0 and a.slice>0
           and 1<=a.stages<=32 and 1<=min(a.nodes)<=max(a.nodes)<a.parts and len(a.nodes)==len(set(a.nodes))):raise ValueError()
    L.run(a,method,('direct from physical f4n5','via real-ray reoptimized virtual chord'))

