"""All changed glass triples on power-compensated full-field local models.
Compare contact-freezing at current versus mandatory increment, equal starts.
"""
from pathlib import Path
from itertools import combinations
import argparse
import time
from o6host import cp,pulse
import r6cone as C
import r6lag as L
from r6free import gram,response
from r6gpu_search import Batch,kernel,empty,down,budget

def trilist(mod,base,g,use,Q,order,a,profile=False):
    n=len(g);count=a.width
    order=cp.asarray(order,cp.int32)
    E=empty(3,n,n)
    solo=empty(3,n);allow=cp.empty((3,n),cp.int32);V=empty(3,n,3)
    meta=cp.zeros(4,cp.float64)
    kernel(mod,'rtData',(3*n+127)//128,(Q,order,base,g,use,n,a.minrad,a.maxrad,V,solo,allow,meta))
    mod.get_function('rtTable')(((n*n+127)//128,3),(128,),(Q,order,V,solo,allow,n,E,meta))
    pair=empty(n*n,2)
    for i in range(0,n,a.slice):
        mod.get_function('triMin')(((n+15)//16,(min(n-i,a.slice)+15)//16),(256,),
                                  (E,cp.int32(n),cp.int32(i),pair))
        pulse()
    def reduce(p):
        while len(p)>count:
            b=(len(p)+511)//512
            dest=empty(b*count,2)
            kernel(mod,'triMerge',b,(p,cp.int32(len(p)),cp.int32(count),dest),threads=256)
            p=dest;pulse()
        return p
    if profile:
        cand=empty(n,2)
        kernel(mod,'rtProfile',n,(pair,n,cand),threads=128)
        pulse()
        wins=reduce(cand)
    else:
        sub=reduce(pair)
        del pair
        cand=empty(n*count,2)
        mod.get_function('triFull')(((n+127)//128,count),(128,),(sub,E,cp.int32(n),cand))
        wins=reduce(cand)
    out=cp.empty((count,6),cp.int32);stats=empty(count,3)
    kernel(mod,'rtRead',count,(Q,base,order,wins,g,n,out,stats),threads=1)
    pulse()
    if cp.any(stats[:,0]>1.e35).item() or cp.any(stats[:,1:]>1.e-8).item():
        raise ValueError(('insufficient candidates or inconsistent contraction',down(meta),down(stats)))
    return out,dict(positions=down(order),catalogue=down(meta),values=down(stats),ids=down(out))

def method(opt,base,g,use,a):
    extra=Path('r6tri.cu').read_text()+Path('../../o6tri.cuh').read_text()
    mod=C.build(False,True,'hard',extra)
    ref=Batch(opt,5,1,(7,14,48),2.e4,6.e-7)
    plan=cp.zeros((1,6),cp.int32)
    root,S,A,diag,sig=response(mod,base,g,plan,a,gram(opt,mod,base,ref.p),0)
    doc=dict(root=down(diag),contacts=down(sig),metric=down(root),groups=[],
             contraction='score (raw local loss /625), raw absolute difference, order violation',
             nominal='initial predicted, coupled predicted, geometry norm, damping',
             fields='failed normalized_stationarity equality_error score min_slack min_mu max_complementarity active_count',
             stages=[])
    if diag[0,0].item():raise RuntimeError('root LCP failed')
    orders=list(combinations(range(6),3))
    if a.which:
        orders=[tuple(int(s)-1 for s in q) for q in a.which]
        if any(q not in list(combinations(range(6),3)) for q in orders):raise ValueError('trio order')
    picks=[]
    for k in orders:
        t0=time.monotonic()
        out,q=trilist(mod,base,g,use,root,k,a)
        q['wall_s']=time.monotonic()-t0
        doc['groups'].append(q)
        print('triple',k,q['catalogue'],q['values'][0],q['ids'][0],q['wall_s'],flush=True)
        picks.append(out[a.skip:a.skip+a.accept])
    goals=cp.concatenate(picks,axis=0)
    b=2*len(goals)
    batch=Batch(opt,5,b,(4,8,20),2.e4,6.e-7)
    z=cp.broadcast_to(base,(b,64)).copy()
    report=empty(b,4)
    for epoch in range(a.stages):
        left=a.stages-epoch
        items=gram(opt,mod,z,batch.p)
        Q,S,A,diag,sig=response(mod,z,g,goals,a,items,-left)
        kernel(mod,'rtMove',b,(z,g,goals,S,Q,left,a.scale,report))
        del items
        _,quality=batch.optimize(z,a.corrections,3,.85)
        pulse()
        row=dict(remaining=left,diagnostics=down(diag),model=down(report),active=down(sig),quality=down(quality))
        doc['stages'].append(row)
        print('step',epoch,'first paired paths',down(quality[:2]),flush=True)
    check=empty(b,3)
    kernel(mod,'cnreal',b,(z,g,use,len(g),base,check),threads=1)
    if cp.any(check[:,0]!=0.).item() or cp.any(check[:,1]!=3.).item():
        raise ValueError(('noncatalogue or wrong number of changes',down(check[:3])))
    doc['final_material_check']=down(check)
    doc['trace_budget']=budget(opt)
    return z,doc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--accept',type=int,default=2)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--which',nargs='+')
    p.add_argument('--minrad',type=float,default=.00001)
    p.add_argument('--maxrad',type=float,default=12.)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--slice',type=int,default=16)
    p.add_argument('--stages',type=int,default=4)
    p.add_argument('--corrections',type=int,default=3)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--steps',type=int,default=26)
    p.add_argument('--polish',type=int,default=38)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--radau',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.skip+a.accept<=a.width<=256 and a.skip>=0 and a.slice%16==0 and a.slice>0 and 1<=a.stages<=32):raise ValueError()
    L.run(a,method,('active at base','active at joint glass increment'))
