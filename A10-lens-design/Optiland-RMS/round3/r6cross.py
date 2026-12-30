"""Quadratic search on a Cartesian product with real, slot-specific spectra.
New anchors are read from the recorded chord, re-evaluated and re-linearized.
"""
import argparse,time
from pathlib import Path
from o6host import cp,pulse
import r6lag as L
import r6cone as C
from r6free import gram,response
from r6gpu_search import kernel,Batch,read,down,empty,budget
from r6arc import finish
def pool(mod,v,Q,g,use,base,a,deposit):
    w=a.width
    profiles=empty(6,4,4);checks=empty(6,2)
    kernel(mod,'rcEnvelope',6,(Q,deposit,profiles,checks),threads=1)
    pulse()
    if not cp.all((checks[:,0]>0.)&(checks[:,1]<2.e-6)).item():raise RuntimeError(('envelope',down(checks)))
    ids=cp.empty((6,w),cp.int32);feat=empty(6,w,3);table=empty(6,6,w,w)
    kernel(mod,'rcInvite',6,(Q,profiles,v,g,use,len(g),base,w,a.policy,a.radius,ids,feat),shared=24*len(g))
    if cp.any(ids<0).item() or not cp.all(ids[:,0]==base[0,42:48]).item():raise RuntimeError(('invitation',down(ids)))
    kernel(mod,'rcPairTable',36,(Q,feat,w,table))
    pulse()
    return table,ids,dict(support=down(ids),envelope=down(checks),surcharge=deposit,profiles=down(profiles))
def search(mod,table,ids,v,Q,g,base,a,order):
    seq=tuple(int(i)-1 for i in order)
    if set(seq)!=set(range(6)) or len(seq)!=6:raise ValueError(order)
    view=cp.asarray(seq,cp.int32)
    n=a.width;N=n**3;b=a.accept
    y=empty(N);I=cp.zeros((N,6),cp.int32)
    for off in range(0,N,512):
        kernel(mod,'c6run',min(512,N-off),(table,view,n,off,a.changes,y,I))
        pulse()
    dest=cp.empty((b,6),cp.int32);val=empty(b);check=empty(b,3)
    ranks=cp.empty(b,cp.int32);err=cp.zeros(1,cp.int32)
    kernel(mod,'c6prune',1,(y,I,ids,n,b,a.distance,dest,val,ranks,err))
    if err.item():raise RuntimeError('insufficient diverse winners')
    kernel(mod,'rcReplay',b,(Q,v,base,g,dest,val,check),threads=1)
    pulse()
    if not cp.all((check[:,1]<1.e-8)&(check[:,2]>=a.changes)).item():raise RuntimeError(('model mismatch',down(check)))
    return dest,dict(order=order,check=down(check),front_index=down(ranks),endpoint=down(dest))
def method(opt,base,g,use,a):
    code='\n'.join(Path(f).read_text() for f in ('r6tri.cu','../../o6cross.cuh','r6cross.cu'))
    mod=C.build(False,True,'hard',code)
    arc=read(a.source)['variation']['virtual']
    doc=dict(groups=[],stages=[],meaning='front compressed to one best rear completion, then hamming pruning',
        checks='score_quadratic replay_error_um2 changed_slots',original_ids=down(base[0,42:48]))
    N=a.accept*len(a.nodes)*len(a.order)*len(a.deposit)
    z=cp.repeat(base,2*N,axis=0);dest=cp.empty((N,6),cp.int32)
    blank=cp.zeros((1,6),cp.int32)
    ref=Batch(opt,5,1,(7,14,48),2.e5,5.e-7)
    off=0
    for j in a.nodes:
        v=cp.asarray([arc[j-1]['states'][a.tangent]],cp.float64)
        v[:,51]=2
        Q,S,A,d,m=response(mod,v,g,blank,a,gram(opt,mod,v,ref.p),0)
        if d[0,0].item():raise RuntimeError('invalid chord')
        for price in a.deposit:
            start=time.monotonic()
            table,ids,row=pool(mod,v,Q,g,use,base,a,price)
            row.update(origin=j,contact=down(m),quality=down(d),views=[])
            for order in a.order:
                y,item=search(mod,table,ids,v,Q,g,base,a,order)
                z[2*off+1:2*(off+a.accept):2]=v
                dest[off:off+a.accept]=y
                item['offset']=off
                row['views'].append(item)
                print('six',j,price,order,item['check'][0],item['endpoint'][0],flush=True)
                off+=a.accept
            row['selection_wall']=time.monotonic()-start
            doc['groups'].append(row)
    if off!=N:raise ValueError('incomplete')
    z[0::2,51]=0.
    z[1::2,51]=1.
    doc.update(endpoints=down(dest),before_real=budget(opt))
    return finish(opt,mod,z,dest,g,use,base,doc,a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/r6arc02.json')
    p.add_argument('--nodes',type=int,nargs='+',choices=range(1,5),default=[2,3])
    p.add_argument('--deposit',type=float,nargs='+',default=[.0008])
    p.add_argument('--order',nargs='+',default=['134256','256134'])
    p.add_argument('--tangent',type=int,choices=[0,1],default=1)
    p.add_argument('--width',type=int,default=32,choices=range(8,33))
    p.add_argument('--policy',type=int,choices=range(4),default=3)
    p.add_argument('--radius',type=float,default=12.)
    p.add_argument('--distance',type=int,default=2,choices=range(1,4))
    p.add_argument('--changes',type=int,default=4,choices=range(1,7))
    p.add_argument('--accept',type=int,default=12)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--stages',type=int,default=3)
    p.add_argument('--corrections',type=int,default=5)
    p.add_argument('--scale',type=float,default=1.3)
    p.add_argument('--steps',type=int,default=33)
    p.add_argument('--polish',type=int,default=57)
    p.add_argument('--keep',type=int,default=6)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args();a.radau=True
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.accept<=32 and 1<=a.stages<=16 and
           a.keep<=a.accept*len(a.nodes)*len(a.deposit)*len(a.order)<=144):raise ValueError('quota')
    L.run(a,method,('start at reference','start at chord'))
