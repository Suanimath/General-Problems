"""Release and re-enter physical contacts for matched real glass proposals.
CUDA-only postprocessing of discrete-adjoint Hessians. Uses the normal
curvature completed by a nonnegative penalty on *opened* active contacts.
"""
from pathlib import Path
import time,argparse
from w6border import Border,COLS,SENS,mat,read,save,host,ident,cp,NC,NV,NZ,WPN,sym,maximum,asym,pulse,upload
from w6opt import NUMD,NS
KINFO=('first second predicted slack multiplier comp shifted_stationarity '
       'base_stationarity max_move norm open add release act iters primal '
       'movement_penalized passed').split()
SLOTS=('pilot','quadratic','switched','switched_quadratic')
def mul(a,b):
    # Explicit double reductions; library CPU fallbacks are not allowed.
    return cp.sum(a[:,:,None]*b[None,:,:],axis=1)
class Release(Border):
    def __init__(self,src,a):
        self.floor=src['kkt']['minimum_priority']
        super().__init__(src,a,('w6release.cuh',))
    def normal(self,H):
        h=H.copy();h[:,NZ:]=0.
        A=self.A.copy()
        A[:,NZ:]=0.
        A[self.which,NZ:NZ+self.m]=-cp.eye(self.m)
        Q=self.solve(h,A,0.)[:,:self.m].copy()
        U=Q[:NZ]
        D=Q[NZ:]
        V=self.A[self.which]
        B=V[:,:NZ]
        W=cp.sqrt(cp.sum(B*B,axis=1))
        diag=self.eig(sym(D)*W[:,None]*W[None,:])
        e=upload(diag['eigenvalues'])
        J=mat(diag['vectors'])/W[:,None]
        adj=cp.maximum(self.cfg.regular-e,0.)
        R=sym(mul(J*adj,J.T))
        G=sym(H+mul(V.T,mul(R,V)))
        shift=cp.sum(mul(V.T,R)*self.c[self.which][None,:],axis=1)
        g=self.grad0+shift
        top=maximum(mul(H[:NZ,:NZ],U)-mul(B.T,D))
        bot=maximum(mul(B,U)-cp.eye(self.m))
        free=self.eig(G[:NZ,:NZ].copy())
        diff=mul(self.B,mul((G-H)[:NZ,:NZ],self.B.T))
        report=dict(active=self.m,normalized_response=diag['eigenvalues'],check=diag['residual'],
               normal_asym=asym(D),response_primal=bot,response_stationarity=top,
               tangent_change=maximum(diff),regular=self.cfg.regular,
               spectrum=free['eigenvalues'],residual=free['residual'],
               opening_cost=host(R),original=host(D))
        print('normal diagnostics',{k:v for k,v in report.items() if k not in ('opening_cost','original')},flush=True)
        if not cp.all(upload(free['eigenvalues'])>0.).item():raise ValueError('unstable tangent or opening')
        return G,g,report
    def released(self,H,info):
        G,g,report=self.normal(H)
        m=len(info)
        test=cp.zeros((m,len(KINFO)))
        out=cp.empty((m,NV))
        mu=cp.zeros((m,NC))
        for k in range(0,m,96):
            subset=info[k:k+96];n=len(subset)
            h=cp.empty((n,NZ+1,NZ));f=cp.empty((n,NC,NZ));c=cp.empty((n,NS,NC))
            flags=cp.empty(n,cp.int32);d=cp.empty((n,48));lm=cp.zeros(n)
            dirs=cp.empty((n,NUMD,NZ+NC+8))
            self.K('wkPrepare',(n,),128,self.ref,self.table,subset,G,self.A,self.c,g,d,h,f,c,flags)
            self.K('solve',(n,1),128,h,f,c,flags,lm,dirs)
            self.K('wkCheck',(n,),128,self.ref,self.table,subset,H,self.grad0,d,f,c,h,dirs,
                 self.mu,self.floor,test[k:],out[k:],mu[k:])
            pulse()
        return out,mu,test,report
    def arm(self,desc,info,x,mu,test,fix):
        a=self.cfg
        m=len(x)
        start=time.monotonic()
        c0,q0=self.geometry(x)
        initial=q0.copy()
        for j in range(a.fix):
            self.K('wkQr',(m,),32,self.A,c0,mu,self.floor,info,q0,x,int(fix))
            if j+1<a.fix:c0,q0=self.geometry(x)
            pulse()
        q=cp.empty((m,16))
        for off in range(0,m,96):
            _,_,q[off:off+96]=self.evaluate(x[off:off+96])
            pulse()
        ev=cp.zeros((m,8));rank=cp.full((4,m),1.e80)
        stats=cp.zeros((2,8),cp.int32)
        t=cp.zeros(7,cp.int32)
        self.K('waScreen',((m+127)//128,),128,m,info,initial,q,1.,self.prox,ev,rank,stats)
        self.K('wkMark',((m+127)//128,),128,m,test,info,q,rank,t,int(fix))
        ix=cp.full((4,a.take),-1,cp.int32);cnt=cp.zeros(4,cp.int32)
        self.K('waSelect',(4,),256,m,a.take,info,rank,ix,cnt)
        pulse(force=True)
        report=dict(statistics=host(stats),matched=host(t),offers={})
        print(desc,report,flush=True)
        for slot,num in enumerate(host(cnt)):
            sel=ix[slot,:num]
            arr=cp.concatenate([info[sel],ev[sel],test[sel],x[sel]],axis=1)
            rows=[]
            for r in host(arr):
                labels=self.glass.copy()
                labels[int(r[0])]=self.labels[int(r[2])]
                if r[1]>=0.:labels[int(r[1])]=self.labels[int(r[3])]
                rows.append(dict(glass=labels,prediction=dict(zip(COLS,r)),finite=dict(zip(SENS,r[len(COLS):])),
                  switch_qp=dict(zip(KINFO,r[len(COLS)+len(SENS):])),state=r[-NV:]))
            report['offers'][SLOTS[slot]]=rows
            if rows:
                r=rows[0]
                print(desc,SLOTS[slot],r['glass'],r['finite']['proxy'],r['finite']['recentered_slack'],
                      r['switch_qp']['add'],r['switch_qp']['release'],flush=True)
        report['wall_s']=time.monotonic()-start
        return report,q
    def run(self,H,name):
        t0=time.monotonic()
        quality,count,x,info=self.pool(H)
        f,mu,test,proof=self.released(H,info)
        fixed,a=self.arm('held',info,x,self.mu,test,True)
        switched,b=self.arm('free',info,f,mu,test,False)
        valid=(info[:,0]>=0.)&(test[:,17]>0.)
        same=valid&(test[:,11]==0.)&(test[:,12]==0.)&(info[:,9]>=0.)&(info[:,10]>=0.)
        good=valid&(a[:,11]==0.)&(b[:,11]==0.)
        both=good&(a[:,10]>=-1.e-7)&(b[:,10]>=-1.e-7)
        def top(x,mask):return host(cp.max(cp.where(mask,x,0.)))
        def nn(x):return host(cp.sum(x))
        res=dict(assignments=host(cp.sum(count)),slots=host(count),fixed_geometry=quality,
                 stabilization=proof,passed=nn(valid),unchanged=nn(same),
                 unchanged_max_difference=top(cp.max(cp.abs(x-f),axis=1),same),
                 launched_both=nn(good),both_screen_clear=nn(both),released_proxy_lower=nn(both&(b[:,8]<a[:,8])),
                 largest_gain=top(a[:,8]-b[:,8],both),
                 changed_max_open=top(test[:,10],valid),stationarity=top(test[:,6],valid),
                 unregularized_stationarity=top(test[:,7],valid),complementarity=top(test[:,5],valid),
                 primal=top(test[:,15],valid),wall_s=time.monotonic()-t0)
        print('paired comparison',name,{k:v for k,v in res.items() if k not in ('slots','fixed_geometry','stabilization')},flush=True)
        return fixed,switched,res
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    raw=read(a.matrix)
    if 'schur' not in raw or raw.get('row_max_error',1.)>1.e-9:raise ValueError('unfinished or unverified Hessian')
    e=Release(raw,a)
    doc=dict(params=vars(a),device=ident(),official=False,base=raw['params']['source'],catalogue=e.n,unique=e.total,
          matched='proposals qp_verified added dropped verified_switch finite_switched screened_switched',
          statistics='reduced_candidates negative flagged negative_without_switch pilot_ok approximately_feasible proxy_improvements both',
          offers=SLOTS,arms={},audit={})
    H,J,doc['check']=e.model(raw,a.compare)
    for k in a.arms:
        held,free,res=e.run(H if k=='lagrange' else J,k)
        doc['arms'][k+'_fixed']=held
        doc['arms'][k+'_free']=free
        doc['audit'][k]=res
        save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--matrix',default='runs/w6morse2.json')
    p.add_argument('--compare',default='runs/w6morse3.json')
    p.add_argument('--order',nargs=4,type=int,default=[7,9,6,8])
    p.add_argument('--arms',choices=('lagrange','gn'),nargs='+',default=['lagrange'])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--per',type=int,default=4)
    p.add_argument('--take',type=int,default=16)
    p.add_argument('--fix',type=int,default=3)
    p.add_argument('--regular',type=float,default=3.e-5)
    p.add_argument('--out',required=True)
    p.set_defaults(portion=1.,damping=0.)
    main(p.parse_args())
