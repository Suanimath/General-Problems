"""Matched two-centre cubic vs one-centre glass choice under the same
regularization. All computations and lens selection run on CUDA.
"""
import argparse,time
from pathlib import Path
from o6host import cp,pulse
import r6lag as L, r6cone as C
from r6cross import pool
from r6free import gram,response
from r6gpu_search import kernel,Batch,read,down,empty,budget
from r6arc import finish

def solve(mod,orig,ids,Q,g,base,fit,axis,arm,a):
    order=cp.asarray(tuple(int(i)-1 for i in a.order),cp.int32)
    n=a.width;N=n**3;b=a.accept
    y=empty(N);I=cp.zeros((N,6),cp.int32);table=cp.empty_like(orig)
    sc=a.cubic if arm else 0.
    kernel(mod,'rhModify',36,(fit,orig,ids,base,g,n,axis,a.mask,sc,a.tube,table))
    pulse()
    for off in range(0,N,512):
        kernel(mod,'c6run',min(512,N-off),(table,order,n,off,a.changes,y,I))
        pulse()
    dest=cp.empty((b,6),cp.int32);val=empty(b);check=empty(b,7)
    ranks=cp.empty(b,cp.int32);err=cp.zeros(1,cp.int32)
    kernel(mod,'c6prune',1,(y,I,ids,n,b,a.distance,dest,val,ranks,err))
    if err.item():raise RuntimeError('insufficient diverse winners')
    kernel(mod,'rhCheck',b,(Q,fit,dest,base,g,val,sc,a.tube,check),threads=1)
    pulse()
    if not cp.all((check[:,5]<1.e-8)&(check[:,6]>=a.changes)).item():raise RuntimeError(('mismatch',down(check)))
    return dest,dict(arm=arm,scale=sc,check=down(check),front_index=down(ranks),endpoint=down(dest))
def method(opt,base,g,use,a):
    tri=Path('r6tri.cu').read_text()
    if tri.count('goal+=(b>>1)*6;')!=1:raise RuntimeError('rtMove')
    tri=tri.replace('goal+=(b>>1)*6;','goal+=b*6;')
    code=tri+'\n'+'\n'.join(Path(f).read_text() for f in ('../../o6cross.cuh','r6cross.cu','r6hermite.cu'))
    mod=C.build(False,True,'hard',code)
    lib=read(a.source)
    right=cp.asarray([lib['chosen'][a.row]],cp.float64)
    held=cp.asarray([lib['chosen'][a.validation]],cp.float64)
    u=cp.concatenate((base,right,held));u[:,51]=2.
    doc=dict(groups=[],stages=[],meaning='two reduced models. identical physical starts from f4n5 and same terms apart from cubic',
        checks='left cubic right t tube assembly_error changes',original_ids=down(base[0,42:48]),
        fitting='length2 t left right left_at_right value_error slope_error t_hold left_hold cubic_hold right_hold')
    N=a.accept*len(a.axis)
    z=cp.repeat(base,2*N,axis=0);dest=cp.empty((2*N,6),cp.int32)
    blank=cp.zeros((3,6),cp.int32)
    ref=Batch(opt,5,3,(8,16,64),2.e5,5.e-7)
    Q,S,A,d,m=response(mod,u,g,blank,a,gram(opt,mod,u,ref.p),0)
    if cp.any(d[:,0]!=0).item():raise RuntimeError(('anchor',down(d)))
    doc.update(quality=down(d),contacts=down(m))
    table,ids,support=pool(mod,base,Q[0],g,use,base,a,a.deposit)
    doc['support']=support
    off=0
    for j in a.axis:
        start=time.monotonic()
        fit=empty(70);err=cp.zeros(11)
        kernel(mod,'rhFit',1,(Q,base,right,j-1,held,fit,err),threads=1)
        if not ((err[0]>0.)&(cp.max(cp.abs(err[5:7]))<1.e-9)).item():raise ArithmeticError(down(err))
        row=dict(axis=j,fit=down(err),views=[])
        print('fit',j,down(err),flush=True)
        for arm in range(2):
            y,item=solve(mod,table,ids,Q,g,base,fit,j-1,arm,a)
            dest[off+arm:off+2*a.accept:2]=y
            item['offset']=off+arm
            row['views'].append(item)
            print('hermite',j,arm,item['check'][0],item['endpoint'][0],flush=True)
        off+=2*a.accept
        row['selection_wall']=time.monotonic()-start
        doc['groups'].append(row)
    if off!=2*N:raise ValueError('incomplete')
    z[0::2,51]=0.;z[1::2,51]=1.
    doc.update(endpoints=down(dest),before_real=budget(opt))
    return finish(opt,mod,z,dest,g,use,base,doc,a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/r6chrom1.json')
    p.add_argument('--row',type=int,default=0)
    p.add_argument('--validation',type=int,default=5)
    p.add_argument('--axis',type=int,nargs='+',choices=range(1,7),default=[1,3,4])
    p.add_argument('--deposit',type=float,default=.00012)
    p.add_argument('--tube',type=float,default=.00021)
    p.add_argument('--cubic',type=float,default=1.)
    p.add_argument('--order',default='134256')
    p.add_argument('--width',type=int,default=32,choices=range(8,33))
    p.add_argument('--policy',type=int,choices=range(4),default=3)
    p.add_argument('--radius',type=float,default=12.)
    p.add_argument('--distance',type=int,default=2,choices=range(1,4))
    p.add_argument('--changes',type=int,default=2,choices=range(1,7))
    p.add_argument('--mask',type=int,default=0,choices=range(64))
    p.add_argument('--accept',type=int,default=8)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--stages',type=int,default=3)
    p.add_argument('--corrections',type=int,default=4)
    p.add_argument('--scale',type=float,default=1.3)
    p.add_argument('--steps',type=int,default=35)
    p.add_argument('--polish',type=int,default=57)
    p.add_argument('--keep',type=int,default=5)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args();a.radau=True;a.rule=(5,5,9)
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not(1<=a.accept<=32 and 1<=a.stages<=16 and
           a.keep<=a.accept*len(a.axis)<=144 and len(a.order)==6 and set(a.order)==set('123456')):raise ValueError('quota')
    L.run(a,method,('quadratic','cubic Hermite'))

