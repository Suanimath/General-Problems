"""Conditional active-set switch versus current-geometry switch in real glass locking.
All optical, discrete and linear algebra decisions stay on CUDA.
"""
from pathlib import Path
import argparse
import r6cone as C
import r6lag as L
from o6host import cp,pulse
from r6gpu_search import Batch,kernel,empty,down,budget
CS,RC,RK=19,42,63

def gram(opt,mod,z,p):
    b=len(z);n=len(p)*30
    W,A,bad=L.batch42(opt,z,p)
    U=empty(b,RC,RC)
    mod.get_function('cgram')((RC*RC,b),(128,),(W,n,U))
    return W,A,bad,U,n

def response(mod,z,g,plan,a,items,left):
    W,A,bad,U,n=items;b=len(z)
    S=empty(b,RK,CS);V=empty(b,CS,n);Q=empty(b,CS,CS)
    sig=cp.empty((b,42),cp.int32);diag=empty(b,8)
    kernel(mod,'cfree',b,(U,A,a.ridge,bad,S,diag,z,g,plan,left,sig))
    mod.get_function('cproj')(((n+127)//128,CS,b),(128,),(W,S,n,V))
    mod.get_function('cmetric')((CS*CS,b),(128,),(V,S,n,a.ridge,a.price,Q))
    pulse()
    return Q,S,A,diag,sig

def method(opt,anchor,g,use,a):
    mod=C.build(False,True,a.order)
    if a.at>=0:anchor,initial=C.archive(opt,mod,a.at)
    else:initial=None
    n=len(g);b=12*a.width
    batch=Batch(opt,5,b,(4,8,20),2.e4,6.e-7)
    ref=Batch(opt,5,1,(7,14,48),2.e4,6.e-7)
    held=cp.full((b,6),-1,dtype=cp.int32)
    plan=cp.full((b,2),-1,dtype=cp.int32)
    Q,S,A,diag,sig=response(mod,anchor,g,plan,a,gram(opt,mod,anchor,ref.p),0)
    nom=cp.empty((a.width,6),cp.int32)
    v=empty(a.width,6)
    kernel(mod,'cnominate',6,(Q,anchor,g,use,n,a.width,a.skip,a.trust,nom,v),shared=n*8)
    pulse(force=True)
    print('root',down(diag),down(sig),down(nom),flush=True)
    if cp.any(nom<0).item() or diag[0,0].item(): raise RuntimeError('empty region or anchor LCP failed')
    doc=dict(archive=initial,root=down(diag),contacts=down(sig),first=down(nom),cost=down(v),
             fields='failed normalized_stationarity equality_error score min_slack min_mu max_complementarity active_count',
             signature='40 active bits, active count, pivots at reference or nominal replacement',
             prefix_fields='fixed_pred joint_pred min_slack min_mu_or_zero norm fraction lens target',
             correction_fields='penalized mean_square_um min_slack failed',stages=[])
    z=cp.broadcast_to(anchor,(b,64)).copy()
    cost=empty(b,6)
    ids=cp.empty((b,6*a.sweeps),cp.int32);w=empty(b,6*a.sweeps)
    report=cp.zeros((b,12),cp.float64)
    for epoch in range(6):
        for j in range(a.stages):
            items=gram(opt,mod,z,batch.p)
            if j==0:
                Q,S,A,diag,sig=response(mod,z,g,plan,a,items,0)
                kernel(mod,'npick',b,(z,g,use,n,nom,Q,epoch,held,plan,cost))
                if cp.any(plan<0).item():raise ValueError('No available position or material')
            left=a.stages-j
            Q,S,A,diag,sig=response(mod,z,g,plan,a,items,left)
            kernel(mod,'nmove',b,(z,g,use,n,held,plan,Q,S,A,left,a.sweeps,a.radius,a.scale,report,ids,w))
            pulse()
            row=dict(depth=epoch,remaining=left,diagnostics=down(diag),held=down(held),
                     predicted=down(report[:,:8]),plan=down(plan),active=down(sig))
            if j==0:row.update(conditional_cost=down(cost))
            del items
            _,quality=batch.optimize(z,a.corrections,3,.85)
            row.update(quality=down(quality),after=down(z))
            doc['stages'].append(row)
        print('depth',epoch,'pair 1',down(plan[:2]),down(diag[:2]),down(quality[:2]),flush=True)
    check=empty(b,3)
    kernel(mod,'cnreal',b,(z,g,use,n,anchor,check),threads=1)
    if cp.any(check[:,0]!=0.).item():raise ValueError('noncatalogue')
    doc['final_material_check']=down(check)
    doc['trace_budget']=budget(opt)
    return z,doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--width',type=int,default=2)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--sweeps',type=int,default=24)
    p.add_argument('--stages',type=int,default=6)
    p.add_argument('--corrections',type=int,default=3)
    p.add_argument('--scale',type=float,default=.55)
    p.add_argument('--radius',type=float,default=.2)
    p.add_argument('--trust',type=float,default=.9)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--polish',type=int,default=35)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--radau',action='store_true')
    p.add_argument('--at',type=int,default=-1,choices=range(-1,16))
    p.add_argument('--order',default='hard',choices=['easy','hard'])
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not (0<a.radius<=1 and 1<=a.stages<=32 and 1<=a.sweeps<=256 and 1<=a.width<=12 and a.keep<=6*a.width):raise ValueError(a)
    L.run(a,method,('active at base','active at mandatory increment'))
