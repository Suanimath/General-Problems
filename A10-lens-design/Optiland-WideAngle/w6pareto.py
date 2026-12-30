"""Simultaneously descend two measured scores on a nominal contact branch.
Optical arithmetic, linear algebra, decision and acceptance on CUDA FP64.
The surrogate quadratic is shared. No true curvature assumption at grid 512.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,upload,read,getstate,pulse,ident,save,flat,NV,NZ,NC,unpack,get,lens
from w6morse import Morse,NDIM,WPN,sym,host,maximum,asym
from w6border import mat,arrayint,Border

def mv(A,x):return cp.sum(A*x[...,None,:],axis=-1)
def quad(G,d):return .5*cp.sum(d*mv(G,d),axis=-1)

class Joint(Morse):
    solve=Border.solve
    right=Border.right
    def __init__(self,src):
        p=src['params']
        super().__init__(p['profile'],tuple(p['order']),p['rim'])
        self.which=arrayint(src['kkt']['active'])
        self.m=len(self.which)
        self.base=upload(src['source_lens']).reshape(1,NV)
        self.H=mat(src['lagrangian'])
        self.A=mat(src['probe_diff'])
        self.mu=upload(src['kkt']['mu'])
        self.glass=src['glass']
        self.seed=getstate(p['source'])
        if None in self.glass or self.glass!=self.seed['glass']:raise ValueError('real materials')
        if maximum(upload(lens(self.seed))[:85]-self.base[0,:85])>1.e-11:
            raise ValueError('reference lens')
        self.c=upload(src['constraints'])
        self.ignore=cp.ones(NC,cp.bool_)
        self.ignore[self.which]=False
        self.centre=arr=self.base.copy()
        self.base_ref=[]
        self.initial=mat(self.seed['direct'])[:2]
        self.low=cp.asarray([0.],cp.float64)
        self.best=arr.copy()
    def refresh(self,h):
        states=cp.empty((NDIM,NV));self.K('wmProbes',(NDIM,),1,self.centre,h,states)
        c,q=self.geometry(states)
        bad=cp.zeros(1,cp.int32);A=cp.empty_like(self.A)
        self.K('wmContacts',(WPN,),128,c,q,h,A,bad)
        pulse()
        if bad.item():raise ArithmeticError('geometric derivative')
        self.A=A;self.c=c[0].copy()
    def at(self,s,grad):
        value=cp.empty((2,9));g=cp.zeros((2,NZ))
        lag=cp.empty((2,24));bad=cp.zeros(2,cp.int32)
        for j,n in enumerate((256,512)):
            flag=bad[j:j+1]
            val,r,p,w=self.image(s,n,flag,grad)
            if len(self.base_ref)==j:self.base_ref.append(r.copy())
            self.K('wmDad',(1,),32,r,n,self.base_ref[j],lag[j])
            if grad:
                u,_,_=self.reverse(s,n,r,p,w,flag)
                g[j]=u[:NZ]
            value[j]=val
        pulse()
        if cp.any(bad!=0).item() or not cp.all(cp.isfinite(value)).item():
            raise ValueError('failed pupil')
        return value,g,cp.min(lag,axis=1)
    def move(self,X,d):
        m=len(d);steps=cp.zeros((m,2,NZ+NC+8))
        steps[:,:,0:NZ]=d[:,None,:]
        steps[:,:,NZ+NC+1]=cp.max(cp.abs(d),axis=1)[:,None]
        out=cp.empty((m,10,NV))
        self.K('trial',(m,),32,X,out,steps,1.e4)
        return out[:,0].copy()
    def path(self,a,d):
        c=self.c[self.which]
        A=self.A[self.which,:NZ]
        H=self.H[:NZ,:NZ]
        P=self.right()[:NZ,:self.m]
        # Here P=-A^T(AA^T)^-1. Do not contract the feasibility restore
        # when trying shorter tangent moves.
        normal=mv(P,c-a.reserve)
        tangent=d-normal
        t=cp.minimum(1.,a.radius/cp.maximum(1.e-24,cp.max(cp.abs(tangent),axis=1)))
        factors=upload(a.fractions)
        step=tangent[:,None,:]*(t[:,None,None]*factors[None,:,None])+normal
        step=step.reshape(-1,NZ)
        X=cp.broadcast_to(self.centre,(len(step),NV)).copy()
        moved=self.move(X,step)
        c0,q0=self.geometry(moved)
        e=c0[:,self.which]-a.reserve
        seq=[host(cp.max(cp.abs(e),axis=1))]
        correction=cp.zeros_like(step)
        for _ in range(a.fix):
            v=mv(P,e)
            correction+=v
            moved=self.move(moved,v)
            c1,q1=self.geometry(moved)
            e=c1[:,self.which]-a.reserve
            seq.append(host(cp.max(cp.abs(e),axis=1)))
        r,con,bq=self.evaluate(moved)
        if maximum(moved[:,37:85]-self.base[0,37:85])>1.e-13:raise ArithmeticError('glass')
        info=dict(restore=seq,retraction=host(cp.max(cp.abs(correction),axis=1)),
                 normal_norm=maximum(normal),scales=host(t),shift=host(step),
                 linear=maximum(mv(A,step)+c-a.reserve),
                 inactive_min=host(cp.min(con[:,self.ignore],axis=1)),
                 full_extra=maximum(con-c1),pilot=host(bq[:,8:15]))
        return moved,step,con,bq,info
    def solve2(self,grad,a):
        H=self.H.copy();A=self.A.copy()
        ma=self.m
        C=A[self.which,:NZ]
        c=self.c[self.which]-a.reserve
        # Multiple RHS with the *same* bordered system.
        H[:NZ,NZ:NZ+2]=grad.T
        A[:,NZ:NZ+2]=(self.c-a.reserve)[:,None]
        result=self.solve(H,A,a.shift)[:,:2].T
        x=result[:,:NZ].copy();mu=result[:,NZ:].copy()
        K=H[:NZ,:NZ]
        primal=mv(C,x)+c
        dual=grad+mv(K,x)+a.shift*x-mv(C.T,mu)
        dg=grad[0]-grad[1];direction=x[0]-x[1]
        gamma=-cp.sum(dg*direction)
        w=cp.clip(cp.sum(dg*x[1])/cp.maximum(gamma,1.e-27),0.,1.)
        t=cp.concatenate([w.reshape(1),upload(a.weights)])
        d=x[1]+t[:,None]*direction
        y=mu[1]+t[:,None]*(mu[0]-mu[1])
        offset=mv(C.T,self.mu[self.which])
        info=dict(primal=maximum(primal),stationarity=maximum(dual),
             gamma=host(gamma),contact_duals=host(y),min_dual=host(cp.min(y,axis=1)),
             active=host(self.which),grad_norm=host(cp.max(cp.abs(grad-offset),axis=1)),
             weights=host(t),max_steps=host(cp.max(cp.abs(d),axis=1)))
        if info['primal']>2.e-9 or info['stationarity']>1.e-9:raise ArithmeticError(info)
        return d,info


    def epoch2(self,a,k):
        if k:self.refresh(a.fd)
        before,grad,lag0=self.at(self.centre,True)
        if not k and maximum(self.initial-before)>1.e-10:raise ArithmeticError('reference grids')
        d,kk=self.solve2(grad,a)
        x,step,c,q,walk=self.path(a,d)
        if cp.any(q[:,11]!=0.).item():raise ArithmeticError('pilot mis-trace')
        H=self.H[:NZ,:NZ]
        pred=mv(grad,step)+quad(H,step)[:,None]
        out=cp.empty((len(x),2,9));lag=cp.empty((len(x),2))
        for i in range(len(x)):out[i],_,lag[i]=self.at(x[i:i+1],False)
        diff=out[:,:,0]-before[:,0]
        valid=(cp.min(c,axis=1)>=-2.e-10)&(q[:,12]>0.)&(q[:,11]==0.)&cp.all(lag>=0.,axis=1)
        ok=valid&cp.all(diff<0.,axis=1)
        score=cp.where(ok,cp.max(diff,axis=1),1.e100)
        win=int(cp.where(cp.any(ok),cp.argmin(score),-1).item())
        result=dict(iteration=k,origin=host(before),grad=host(grad),lag0=host(lag0),kkt=kk,walk=walk,
                pred=host(pred),diff=host(diff),value=host(out),lag=host(lag),valid=host(valid),
                improved=host(ok),winner=win,lowest_256_difference=host(cp.min(diff[:,0])),
                lowest_512_difference=host(cp.min(diff[:,1])),
                off_centre=host(out[:,:,0]-self.initial[:,0]))
        pulse()
        if win>=0:
            self.centre=x[win:win+1].copy()
            payload=dict(unpack(get(self.centre[0])),source=a.out,glass=self.glass,
                         direct=host(out[win]),physical_stop=True,air34=False,stop_surface=5,
                         improvement=host(out[win,:,0]-self.initial[:,0]),quality=host(q[win]),iteration=k)
            result.update(best=payload)
        print('curve',k,kk['weights'],kk['min_dual'],result['diff'],win,flush=True)
        return result
def main(a):
    if not (a.fix>0 and a.steps>0 and a.reserve>=0. and a.fractions):raise ValueError(a)
    dest=Path(a.out)
    alt=dest.with_suffix('.best.json')
    if dest.exists() or alt.exists():raise FileExistsError(dest)
    t=time.monotonic()
    src=read(a.matrix)
    if src.get('params',{}).get('grid')!=256 or src.get('row_max_error',1.)>1.e-10:
        raise ValueError('need complete 256 matrix')
    e=Joint(src)
    doc=dict(device=ident(),official=False,params=vars(a),iterations=[])
    print('start',doc,flush=True)
    for k in range(a.steps):
        rec=e.epoch2(a,k)
        doc['iterations'].append(rec)
        doc['elapsed_seconds']=time.monotonic()-t
        if 'best' in rec:
            doc['best']=rec['best']
            save(alt,rec['best'])
        save(dest,doc)
        if rec['winner']<0:break
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--matrix',default='runs/w6contact1.json')
    p.add_argument('--out',required=True)
    p.add_argument('--radius',type=float,default=.0015)
    p.add_argument('--weights',nargs='*',type=float,default=[.85,1.,0.])
    p.add_argument('--fractions',nargs='+',type=float,default=[1.,.5])
    p.add_argument('--shift',type=float,default=0.)
    p.add_argument('--reserve',type=float,default=1.e-10)
    p.add_argument('--fd',type=float,default=4.e-6)
    p.add_argument('--fix',type=int,default=4)
    p.add_argument('--steps',type=int,default=2)
    main(p.parse_args())

