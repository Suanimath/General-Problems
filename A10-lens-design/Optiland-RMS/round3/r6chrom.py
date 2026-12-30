"""Two paired catalogue contractions with E1 and E3 both changed."""
import argparse,time
from pathlib import Path
from o6host import cp,pulse
import r6lag as L, r6cone as C
from r6cross import pool
from r6free import gram,response
from r6gpu_search import kernel,Batch,read,down,empty,budget
from r6arc import finish

def search(mod,table,ids,v,Q,g,base,a,order,K,split,w,s):
    seq=tuple(int(i)-1 for i in order)
    if set(seq)!=set(range(6)) or len(seq)!=6:raise ValueError(order)
    view=cp.asarray(seq,cp.int32)
    n=a.width;N=n**3;b=a.accept
    y=empty(N);I=cp.zeros((N,6),cp.int32);full=cp.empty_like(table)
    kernel(mod,'chTables',36,(base,g,ids,n,K,split,table,a.mask,w,s,full))
    pulse()
    for off in range(0,N,512):
        kernel(mod,'c6run',min(512,N-off),(full,view,n,off,a.changes,y,I))
        pulse()
    dest=cp.empty((b,6),cp.int32);val=empty(b);check=empty(b,7)
    ranks=cp.empty(b,cp.int32);err=cp.zeros(1,cp.int32)
    kernel(mod,'c6prune',1,(y,I,ids,n,b,a.distance,dest,val,ranks,err))
    if err.item():raise RuntimeError('insufficient diverse winners')
    kernel(mod,'chReplay',b,(base,v,g,dest,Q,K,split,val,w,s,check),threads=1)
    pulse()
    if not cp.all((check[:,4]<1.e-8)&(check[:,5]>=a.changes)&
                  ((check[:,6].astype(cp.int32)&a.mask)==a.mask)).item():raise RuntimeError(('model mismatch',down(check)))
    return dest,dict(order=order,weight=w,split=s,check=down(check),front_index=down(ranks),endpoint=down(dest))
def method(opt,base,g,use,a):
    tri=Path('r6tri.cu').read_text()
    if tri.count('goal+=(b>>1)*6;')!=1:raise RuntimeError('rtMove')
    # There is a separate endpoint per arm. No odd/even asymmetry in
    # contact tests since all mandatory moves are zero for the QP.
    tri=tri.replace('goal+=(b>>1)*6;','goal+=b*6;')
    code=tri+'\n'+'\n'.join(Path(f).read_text() for f in ('../../o6cross.cuh','r6cross.cu','r6chrom.cu'))
    mod=C.build(False,True,'hard',code)
    arc=read(a.source)['variation']['virtual']
    d,=[x for x in read(a.dispersion)['rows'] if x['source']=='r' and x['grid'][0]==32]
    K=cp.asarray([d['pairs'][p]['gram_um2'] for p in ('FC','Fd','dC')],cp.float64)
    split=cp.asarray(d['pairs']['FC']['glass_astig_um'][-1],cp.float64)
    actual=cp.asarray(d['pairs']['FC']['delta_n'],cp.float64)
    if K.shape!=(3,5,6,6) or split.shape!=(6,) or not cp.all(cp.abs(
       base[0,24:42:3]-base[0,26:42:3]-actual)<1.e-12).item():raise ValueError('reference mismatch')
    doc=dict(groups=[],stages=[],meaning='matched support, ray and continuation quotas, independent endpoints',
        checks='Q/625 frozen_chroma_um2 FC_astig_um criterion/625 replay_error_um2 changed_slots bits',original_ids=down(base[0,42:48]))
    N=a.accept*len(a.nodes)*len(a.order)*len(a.deposit)
    z=cp.repeat(base,2*N,axis=0);dest=cp.empty((2*N,6),cp.int32)
    blank=cp.zeros((1,6),cp.int32)
    ref=Batch(opt,5,1,(7,14,48),2.e5,5.e-7)
    off=0
    for j in a.nodes:
        v=cp.asarray([arc[j-1]['states'][a.tangent]],cp.float64) if j else base.copy()
        v[:,51]=2
        Q,S,A,d,m=response(mod,v,g,blank,a,gram(opt,mod,v,ref.p),0)
        if d[0,0].item():raise RuntimeError('invalid anchor')
        for price in a.deposit:
            start=time.monotonic()
            table,ids,row=pool(mod,v,Q,g,use,base,a,price)
            row.update(origin=j,contact=down(m),quality=down(d),views=[])
            for order in a.order:
                z[off:off+2*a.accept]=v
                for arm,(w,s) in enumerate([(0.,0.),(a.chroma,a.split)]):
                    y,item=search(mod,table,ids,v,Q,g,base,a,order,K,split,w,s)
                    dest[off+arm:off+2*a.accept:2]=y
                    item['offset']=off+arm
                    row['views'].append(item)
                    print('split',j,price,order,arm,item['check'][0],item['endpoint'][0],flush=True)
                off+=2*a.accept
            row['selection_wall']=time.monotonic()-start
            doc['groups'].append(row)
    if off!=2*N:raise ValueError('incomplete')
    z[0::2,51]=0.
    z[1::2,51]=1.
    doc.update(endpoints=down(dest),before_real=budget(opt))
    return finish(opt,mod,z,dest,g,use,base,doc,a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/r6arc02.json')
    p.add_argument('--dispersion',default='runs/r6disp1.json')
    p.add_argument('--nodes',type=int,nargs='+',choices=range(5),default=[0,2])
    p.add_argument('--deposit',type=float,nargs='+',default=[.00008])
    p.add_argument('--order',nargs='+',default=['134256'])
    p.add_argument('--tangent',type=int,choices=[0,1],default=1)
    p.add_argument('--width',type=int,default=32,choices=range(8,33))
    p.add_argument('--policy',type=int,choices=range(4),default=3)
    p.add_argument('--radius',type=float,default=12.)
    p.add_argument('--distance',type=int,default=2,choices=range(1,4))
    p.add_argument('--changes',type=int,default=2,choices=range(1,7))
    p.add_argument('--mask',type=int,default=5,choices=range(64))
    p.add_argument('--accept',type=int,default=12)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--stages',type=int,default=4)
    p.add_argument('--corrections',type=int,default=4)
    p.add_argument('--scale',type=float,default=1.3)
    p.add_argument('--chroma',type=float,default=.00015)
    p.add_argument('--split',type=float,default=.00006)
    p.add_argument('--steps',type=int,default=35)
    p.add_argument('--polish',type=int,default=64)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args();a.radau=True;a.rule=(5,5,9)
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.accept<=32 and 1<=a.stages<=16 and
           a.keep<=a.accept*len(a.nodes)*len(a.deposit)*len(a.order)<=144):raise ValueError('quota')
    L.run(a,method,('geometry response only','geometry response plus spectral chords'))

