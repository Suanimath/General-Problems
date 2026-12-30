"""Compare a profile around f4n5 and a profile around a virtual, real-ray
optimized point. Same glass sets and identical physical continuation from
f4n5 in both arms. GPU arithmetic, ranking, optimization and verification.
"""
from pathlib import Path
from itertools import combinations
import argparse,time
from o6host import cp,pulse
import r6lag as L,r6cone as C
from r6free import gram,response
from r6gpu_search import kernel,Batch,empty,down,budget
from r6arc import finish
def plan(mod,base,v,Q,g,use,a,labels,orders):
    n=len(g);k=len(labels);cnt=len(orders)
    E=empty(3,n,n);V=empty(3,n,3)
    solo=empty(3,n);ok=cp.empty((3,n),cp.int32)
    stats=empty(cnt,k,3);arg=cp.empty((cnt,k,6),cp.int32)
    meta=cp.zeros((cnt,4))
    M=empty(19,19)
    kernel(mod,'rwShift',1,(Q,base,v,M))
    for l,order in enumerate(orders):
        p=cp.asarray(order,cp.int32)
        kernel(mod,'rtData',(3*n+127)//128,(M,p,base,g,use,n,0.,1.e9,V,solo,ok,meta[l]))
        mod.get_function('rtTable')(((n*n+127)//128,3),(128,),(M,p,V,solo,ok,n,E,meta[l]))
        res=empty(k,2)
        for off in range(0,k,a.slice):
            m=min(a.slice,k-off)
            rows=empty(m,n,2)
            mod.get_function('rwRows')((n,m),(128,),(E,labels[off:],V,n,a.changes,rows))
            kernel(mod,'rtProfile',m,(rows,n,res[off:]))
            pulse()
        kernel(mod,'rtRead',k,(M,base,p,res,g,n,arg[l],stats[l]),threads=1)
        pulse()
    if cp.any(stats[:,:,0]>1.e25).item() or cp.any(stats[:,:,1]>1.e-8).item():raise RuntimeError(('table',down(stats[0])))
    if not cp.all(arg[:,:,0:6][:,:,a.pivot-1]==labels[None,:]).item():raise ValueError('pivot')
    return arg,stats,meta
def method(opt,base,g,use,a):
    tri=Path('r6tri.cu').read_text().replace('r>near*near','r>=near*near')
    tri+='\n'+'\n'.join(Path(f).read_text() for f in ('../../o6tri.cuh','r6profile.cu','r6wedge.cu'))
    mod=C.build(False,True,'hard',tri)
    labels=cp.empty(len(g),cp.int32);num=cp.zeros(1,cp.int32);h=a.pivot-1
    kernel(mod,'rwBook',1,(base,g,use,len(g),h,a.low,a.high,labels,num),threads=1)
    k=int(num.item());labels=labels[:k]
    if k<a.force or k>256:raise ValueError(('change pivot range',k))
    orders=[(h,i,j) for i,j in combinations([l for l in range(6) if l!=h],2)]
    print('wedges',k,down(labels),flush=True)
    doc=dict(original=down(base[0,42:48]),slot_sets=orders,pivots=down(labels),virtual=[],stages=[],groups=[],
       result='index translated_score anchor_score error_um2 changed diversified',
       selection='for each high-index glass and each possible other pair, take the exact minimum on both free slots')
    v=cp.repeat(base,2,axis=0)
    v[:,51]=2
    ref=Batch(opt,5,2,(7,14,48),2.e5,5.e-7)
    target=cp.asarray([a.goal],cp.int32)
    rep=empty(2,4)
    fine=Batch(opt,5,2,(16,32,128),2.e5,5.e-7)
    for i in range(a.nodes):
        left=a.parts-i
        Q,S,A,d,m=response(mod,v,g,target,a,gram(opt,mod,v,ref.p),-left)
        kernel(mod,'rtMove',2,(v,g,target,S,Q,left,a.scale,rep))
        v[:,51]=2
        _,q=ref.optimize(v,a.anchorsteps,3,.75)
        f=fine.evaluate(v)[3]
        doc['virtual'].append(dict(node=i+1,model=down(rep),current=down(v),quality=down(q),check=down(f)))
        print('midpoint',i+1,down(f),flush=True)
    v[0]=base[0];v[:,51]=2
    Q,S,A,d,m=response(mod,v,g,target,a,gram(opt,mod,v,ref.p),0)
    if cp.any(d[:,0]!=0.).item():raise ValueError(('anchors',down(d)))
    doc.update(anchors=down(v),contacts=down(m),quality=down(d))
    ids=[];values=[]
    for j in range(2):
        start=time.monotonic()
        arg,val,met=plan(mod,base,v[j],Q[j],g,use,a,labels,orders)
        ids.append(arg);values.append(val)
        doc['groups'].append(dict(representatives=down(arg),values=down(val[:,:,0]),sizes=down(met),
             max_err=down(cp.max(val[:,:,1])),wall=time.monotonic()-start))
        print('profile',j,doc['groups'][-1]['max_err'],flush=True)
    y=cp.empty((2*a.accept,6),cp.int32);report=empty(2*a.accept,6);fail=cp.zeros(1,cp.int32)
    kernel(mod,'rwChoose',2,(base,v,g,Q,cp.stack(ids),cp.stack(values),len(orders)*k,k,a.force,a.accept,y,report,fail),threads=1)
    if fail.item():raise RuntimeError(('choices',down(report)))
    doc.update(chosen=down(y),checks=down(report),before_real=budget(opt))
    print('pivot',down(y[:2]),down(report[:2]),flush=True)
    # Interleaved selections have different goals. Use a separate
    # compilation so each route sees exactly its own target.
    tri=tri.replace('goal+=(b>>1)*6;','goal+=b*6;')
    if 'goal+=b*6;' not in tri:raise ValueError('layout')
    mod2=C.build(False,True,'hard',tri)
    z=cp.repeat(base,2*a.accept,axis=0);z[0::2,51]=0;z[1::2,51]=1
    return finish(opt,mod2,z,y,g,use,base,doc,a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pivot',type=int,choices=range(1,7),default=5)
    p.add_argument('--low',type=float,default=1.93)
    p.add_argument('--high',type=float,default=2.3)
    p.add_argument('--goal',nargs=6,type=int,default=[1540,59,1540,756,1441,30])
    p.add_argument('--parts',type=int,default=8)
    p.add_argument('--nodes',type=int,default=2)
    p.add_argument('--anchorsteps',type=int,default=15)
    p.add_argument('--accept',type=int,default=24)
    p.add_argument('--force',type=int,default=8)
    p.add_argument('--changes',type=int,choices=range(1,4),default=2)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--scale',type=float,default=1.3)
    p.add_argument('--stages',type=int,default=3)
    p.add_argument('--corrections',type=int,default=5)
    p.add_argument('--steps',type=int,default=38)
    p.add_argument('--polish',type=int,default=55)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--slice',type=int,default=6)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args();a.radau=True;a.rule=(5,5,9)
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.force<=a.accept<=96 and 1<=a.keep<=a.accept and 1<=a.nodes<a.parts<=64 and a.slice>0):raise ValueError('quota')
    L.run(a,method,('reference geometry','conditioned geometry'))

