"""Dense discrete pupil merit and projection of its complex adjoint.
Host: CUDA dispatch, metadata I/O and structural shape checks only.
"""
import argparse
from pathlib import Path
import time
from w6gpu import cp,get,save,ident,pulse,getstate,unpack,QKEYS,NV,NC,NY,NZ
from w6opt import Solver,NS,LOGS,TRIALS,NUMD,HISTORY

class Pixel(Solver):
    def __init__(self,grids,order,rim,adapt=None):
        super().__init__(order,rim,extra=('w6pixel.cuh',),adapt=adapt)
        self.grids=grids
        self.bases={}
        r,a,_,_=order
        for n in grids:
            basis=cp.empty((n*n//2,2*r+a))
            self.K('basis6',(n*n//256,),128,n,basis)
            self.bases[n]=basis
            pulse()
    def sampled(self,s):
        b=len(s)
        env=cp.zeros((b,51))
        r=cp.empty((b,12,6))
        w=cp.empty((b,12,self.np,2))
        self.K('launch',(b,13),self.wt,s,self.xy,env,r,w)
        return r,w
    def complete(self,s,r,n,score,invalid,w=None,grad=None):
        # All arrays are device resident. power per pupil point is exp(2 log A).
        lng=n*n//256
        E=cp.empty((12,n*n//2,2))
        rows=cp.empty((12,n,10))
        T=cp.empty((12,10))
        adj=cp.empty((12,14))
        self.K('pupil6',(lng,12),128,s,r,n,E,invalid)
        self.K('autocorr6',(n,12),n,r,n,E,rows,invalid)
        self.K('sum6',(12,),n,rows,n,T)
        self.K('back6',(1,),1,T,r,n,adj,score,invalid)
        if grad is not None:
            pix=cp.empty_like(E)
            nodal=cp.empty((12,self.np,2))
            self.K('pixel6',(lng,12),128,adj,n,r,E,pix)
            self.K('project6',(self.np,12),256,self.bases[n],n,pix,nodal)
            self.K('contract6',(NZ,),256,w,r,nodal,adj,grad)
        pulse()
    def verify(self,s,n,jac,directions,delta):
        result=[]
        for i in directions:
            dx=cp.empty(NZ)
            self.K('pixelDirection',(1,),32,i,delta,dx)
            step=cp.empty_like(s)
            tmp=cp.empty((2,9))
            invalid=cp.zeros(2,cp.int32)
            for j,sign in enumerate((1,-1)):
                self.K('pixelMove',(1,),1,s,dx,sign,step)
                refs,_=self.sampled(step)
                self.complete(step,refs,n,tmp[j],invalid[j:j+1])
            tests=cp.empty(6)
            self.K('pixelCheck',(1,),1,dx,jac,tmp[0],tmp[1],tests)
            row=dict(direction=i,invalid=invalid.get().tolist(),values=get(tests))
            print('adjoint check',n,row,flush=True)
            result.append(row)
        return result
    def fit(self,a,state,doc):
        s,_=self.init([state])
        lm=cp.empty(1)
        outq=cp.empty((1,NY));out=s.copy()
        self.K('reset0',(1,),1,outq,lm,a.eta)
        dummy=s.copy()
        dummyq=outq.copy()
        dirs=cp.empty((1,NUMD,NZ+NC+8))
        trial=cp.empty((TRIALS,NV))
        z=cp.empty((NS,NV))
        rec=cp.empty(7)
        y=cp.empty((len(self.grids),9))
        jac=cp.empty((len(self.grids),NZ))
        st=cp.empty((3,NZ))
        h=cp.empty(NZ)
        history=cp.empty((1,LOGS))
        fname=Path(a.out).with_suffix('.best.json')
        t0=time.monotonic()
        for it in range(a.steps+1):
            _,c,q,_,G,H,fail=self.stencil(s)
            self.K('variations',(1,),64,s,z)
            refs,w=self.sampled(z)
            inv=cp.zeros(len(self.grids),cp.int32)
            for j,n in enumerate(self.grids):
                self.complete(s,refs,n,y[j],inv[j:j+1],w,jac[j])
            self.K('setGradient',(1,),32,s,q,y,jac,len(self.grids),a.weight,H,inv,
                   fail,h,st,out,outq,rec)
            pulse()
            info=get(rec)
            print('pixel',it,info,inv.get().tolist(),flush=True)
            row=dict(iteration=it,record=info,full_otf=[get(v) for v in y],invalid=inv.get().tolist(),
                     adjoint=[get(v) for v in jac],gradient_comparison=[get(v) for v in st],
                     wall_s=time.monotonic()-t0)
            doc['results'].append(row)
            save(a.out,doc)
            if info[3]:raise RuntimeError('Corrupt stencil or failed physical ray')
            if info[6]:
                cand=dict(unpack(get(out[0])),source=a.source,glass=state['glass'],air34=False,
                          stop_surface=5,physical_stop=True,iteration=it,
                          direct=[get(v) for v in y],fields='score M0T M0S M10T M10S M20T M20S M30T M30S')
                save(fname,cand)
                doc.update(best_file=str(fname),best_iteration=it)
            if it==0 and a.check:
                # Mandatory for development before relying on a new interpolation basis.
                row['directions']=self.verify(s,self.grids[0],jac[0],a.check,a.delta)
            if it==a.steps:break
            self.K('solve',(1,NUMD),128,H,G,c,fail,lm,dirs)
            self.K('trial',(1,),32,s,trial,dirs,a.limit)
            _,d,p=self.evaluate(trial)
            self.K('tiltTrial',(TRIALS,),1,s,trial,h,p)
            # Dummy is deliberately discarded; only a full dense-grid record
            # at the next iteration may be saved as a candidate.
            self.K('select0',(1,),1,s,trial,q,c,p,d,dirs,fail,a.limit,lm,history,
                   dummy,dummyq,1.e-14)
            pulse()
            row.update(trial_model=get(history[0]))
            save(a.out,doc)
        doc['wall_s']=time.monotonic()-t0
        save(a.out,doc)
def main(adapt=None,domain=None):
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/w6p01.q12.json')
    p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--grids',choices=[256,512],nargs='+',type=int,default=[256])
    p.add_argument('--weight',type=float,default=.75)
    p.add_argument('--limit',type=float,default=.02)
    p.add_argument('--eta',type=float,default=3.e-10)
    p.add_argument('--delta',type=float,default=2.e-6)
    p.add_argument('--check',type=int,nargs='*',default=[5,21,28,-1])
    p.add_argument('--order',type=int,nargs=4,default=[12,14,10,12])
    p.add_argument('--rim',type=int,default=64)
    a=p.parse_args()
    if Path(a.out).exists() or Path(a.out).with_suffix('.best.json').exists():raise FileExistsError(a.out)
    if len(a.grids)>2:raise ValueError(a.grids)
    seed=getstate(a.source)
    if seed.get('stop_surface',5)!=5 or seed.get('air34') or None in seed['glass']:raise ValueError('Wrong layout')
    doc=dict(device=ident(),official=False,params=vars(a),results=[],
             fields='proxy combined_score slack failed grid0 grid1 best_update'.split(),
             gradient_comparison='GN dense_adjoint central_proxy'.split(),
             check_names='plus minus central_change projected_change error relative_error'.split(),
             trial_names=HISTORY)
    print('W6 dense adjoint',doc,flush=True)
    if domain is not None:doc['internal_targets']=domain
    eng=Pixel(a.grids,tuple(a.order),a.rim,adapt=adapt)
    eng.fit(a,seed,doc)
if __name__=='__main__':main()
