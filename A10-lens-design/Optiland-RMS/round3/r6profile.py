"""Catalogue profiles followed by real-ray racing. GPU FP64 only.
The two selection rules see the same corrected and physically evaluated pool.
"""
from pathlib import Path
import argparse,time
import r6cone as C
import r6lag as L
from r6free import gram,response
from r6gpu_search import Batch,kernel,empty,down,budget
from r6tri import trilist
from o6host import cp,pulse
def method(opt,base,g,use,a):
    extra='\n'.join(Path(f).read_text() for f in ('r6tri.cu','../../o6tri.cuh','r6profile.cu'))
    # Each distinct launch has one goal throughout screening. Do not use
    # parity to alter the active set during this common prescreen.
    extra=extra.replace('goal+=(b>>1)*6;', 'goal+=b*6;')
    mod=C.build(False,True,'hard',extra)
    ref=Batch(opt,5,1,(7,14,48),2.e4,6.e-7)
    blank=cp.zeros((1,6),cp.int32)
    root,_,_,diag,sig=response(mod,base,g,blank,a,gram(opt,mod,base,ref.p),0)
    doc=dict(root=down(diag),active=down(sig),groups=[],fee='Shared screen including temporary glasses once; split budgets at pruning',
       profile='one best completion per first-slot spectrum in the reference three-slot quadratic',
       order='penalized mean_square_um min_slack failed',quality='same physical states for fixed rank and ray rank',
       order_fields='slot numbers are zero based in positions. ids refer to full catalog order with mask')
    if diag[0,0].item():raise RuntimeError('root')
    out=[]
    for group,key in enumerate(a.which):
        start=time.monotonic()
        seq=tuple(int(i)-1 for i in key)
        if len(set(seq))!=3 or len(seq)!=3 or min(seq)<0 or max(seq)>=6:raise ValueError('trio')
        goals,report=trilist(mod,base,g,use,root,seq,a,True)
        doc['groups'].append(report)
        print('profile',seq,report['catalogue'],report['values'][0],report['ids'][0],flush=True)
        n=len(goals)
        z=cp.repeat(base,n,axis=0)
        z[:,51]=0
        evals=empty(n,4);alive=cp.zeros(1,cp.int32)
        traces=[]
        for at in range(0,n,a.batch):
            v=z[at:at+a.batch];dest=goals[at:at+a.batch];b=len(v)
            work=Batch(opt,5,b,(3,5,11),1.e3,3.e-6)
            check=Batch(opt,5,b,(5,8,28),1.e4,7.e-7)
            for left in range(a.stages,0,-1):
                items=gram(opt,mod,v,work.p)
                Q,S,A,ds,sg=response(mod,v,g,dest,a,items,0)
                note=empty(b,4)
                kernel(mod,'rtMove',b,(v,g,dest,S,Q,left,a.scale,note))
                del items
                _,value=work.optimize(v,a.warm,3,1.35)
                pulse()
                traces.append(dict(at=at,left=left,kkt=down(ds[:,0].copy()),state=down(value)))
            checkmat=empty(b,3)
            kernel(mod,'cnreal',b,(v,g,use,len(g),base,checkmat),threads=1)
            pulse()
            if cp.any(checkmat[:,0]!=0.).item() or cp.any(checkmat[:,1]!=3.).item():raise RuntimeError('glass')
            _,_,_,val=check.evaluate(v)
            evals[at:at+b]=val
        bad=cp.zeros(1,cp.int32)
        picks=cp.empty((a.keep0,2),cp.int32);both=empty(2*a.keep0,64)
        kernel(mod,'rtPrune',1,(z,evals,n,a.keep0,group,both,picks,bad),threads=1);pulse()
        if bad.item():raise RuntimeError(('prune',seq,down(evals[:a.keep0])))
        out.append(both)
        report.update(screen_scores=down(evals),ranks=down(picks),steps=traces,wall=time.monotonic()-start)
        print('ranks',seq,report['ranks'],flush=True)
    doc['trace_budget_before_select']=budget(opt)
    return cp.concatenate(out,axis=0),doc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--which',nargs='+',default=['134','314','413'])
    p.add_argument('--width',type=int,default=96)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--keep0',type=int,default=12)
    p.add_argument('--slice',type=int,default=16)
    p.add_argument('--minrad',type=float,default=.00001)
    p.add_argument('--maxrad',type=float,default=12.)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--scale',type=float,default=1.6)
    p.add_argument('--stages',type=int,default=2)
    p.add_argument('--warm',type=int,default=5)
    p.add_argument('--steps',type=int,default=37)
    p.add_argument('--polish',type=int,default=62)
    p.add_argument('--keep',type=int,default=6)
    p.add_argument('--seed',type=int,default=91)
    p.add_argument('--rule',type=int,nargs=3,default=[5,5,9])
    p.add_argument('--out',required=True)
    p.add_argument('--dry',action='store_true')
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    a.radau=True
    if not(1<=a.keep<=a.keep0<=a.width<=256 and 1<=a.stages<=8 and a.slice%16==0):raise ValueError('quota')
    L.run(a,method,('first catalogue rank','corrected physical ray rank'))
