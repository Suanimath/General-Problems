"""Catalogue trust shells from the joint KKT, using only CUDA arithmetic.
Two approximate quadratic models share the gradient, constraints, radius
definition, nominal geometry and all ordered catalogue slot assignments.
"""
import time,argparse
from pathlib import Path
from w6gpu import cp,upload,read,getstate,pulse,ident,save,flat,NV,NZ,NC
from w6morse import Morse,NDIM,WPN,sym,host,maximum,asym
from w6search import book
WAB=6;WAS=2;WAP=36;F=116;WAD=20
COLS='slot_i slot_j glass_i glass_j linear quadratic joint radius max_move min_slack min_dual primal_fraction dual_fraction neg_slack neg_dual equation_residual wall multiplier first_order shell'.split()
SENS='pilot_bad pilot_slack recentered_bad recentered_slack proxy transmission delta predicted'.split()
OPTIONS=['pilot','switch_adjusted','active_change','raw_schur']
def mat(x):return upload(flat(x)).reshape(len(x),len(x[0]))
def arrayint(x):return cp.asarray(x,dtype=cp.int32)
class Border(Morse):
    def __init__(self,doc,args,extra=()):
        self.cfg=args
        super().__init__(doc['params']['profile'],tuple(args.order),args.rim,('w6border.cuh',*extra))
        self.labels,self.table=book()
        self.n=n=len(self.labels)
        self.use=cp.zeros(n,cp.int32);total=cp.zeros(1,cp.int32)
        self.K('waUnique',((n+127)//128,),128,self.table,n,self.use,total)
        self.total=total.item()
        self.ref=upload(doc['source_lens']).reshape(1,NV)
        self.glass=doc['glass']
        self.which=arrayint(doc['kkt']['active'])
        self.m=len(self.which)
        self.B=mat(doc['kkt']['null'])
        self.c=upload(doc['constraints'])
        self.mu=upload(doc['kkt']['mu'])
        self.grad0=upload(doc['central']['gradient'])
        self.A=mat(doc['probe_diff'])
        self.time=time.monotonic()
        self.rows={}
    def solve(self,H,A,eta):
        n=NZ+self.m
        buf=cp.empty((n,n+48));S=cp.empty((n,48));p=cp.zeros(1)
        bad=cp.zeros(1,cp.int32)
        self.K('wmSchur',(1,),128,H,A,self.which,self.m,eta,buf,S,p,bad)
        if bad.item():raise ArithmeticError('border')
        return S
    def right(self):
        # Minimum-distance projection on active constraint values only.
        G=cp.eye(WPN,dtype=cp.float64)
        M=self.A.copy()
        M[:,NZ:]=0.
        M[self.which,NZ:NZ+self.m]=cp.eye(self.m,dtype=cp.float64)
        return self.solve(G,M,0.)
    def model(self,src,second):
        a=self.cfg
        G=mat(src['lagrangian'])
        q=src['params']['step']
        z=cp.empty((NDIM,NV))
        self.K('wmProbes',(NDIM,),1,self.ref,q,z)
        r,c,f=self.evaluate(z)
        gr=cp.empty((WPN,WPN))
        bad=cp.zeros(1,cp.int32)
        self.K('waGN',(WPN,WPN),128,r,f,q,gr,bad)
        pulse()
        if bad.item():raise ArithmeticError('GN invalid')
        self.prox=host(f[0,8])
        report=dict(proxy=self.prox,contact_error=maximum(self.c-c[0]),
                    gn_norm=maximum(gr),lag_norm=maximum(G))
        if second:
            T=read(second)
            assert T['kkt']['active']==src['kkt']['active']
            assert T['source_lens']==src['source_lens'] and T['params']['grid']==src['params']['grid']
            assert T['params']['step']==T['params']['mech']
            assert src['params']['step']==src['params']['mech']
            # Central-difference extrapolation. Keep numerical conditioning
            # diagnostics, since near-flat spectra are not trustworthy.
            u=cp.asarray([q,T['params']['step']],dtype=cp.float64)
            wt=u[1]**2/(u[0]**2-u[1]**2)
            P=mat(T['probe_diff'])
            M=mat(T['lagrangian'])
            F=mat(T['optical_matrix'])
            S=mat(src['optical_matrix'])
            Q=mat(T['schur']['raw']);L=mat(src['schur']['raw'])
            report.update(step_jump=maximum(M-G),ratio_weight=host(wt),
                   A_change=maximum(P-self.A),active_A_change=maximum((P-self.A)[self.which]),
                   optical_asym_extrapolated=asym(F+wt*(F-S)),
                   schur_change=maximum(Q-L),
                   mu_change=maximum(upload(T['kkt']['mu'])-self.mu))
            self.mu=upload(T['kkt']['mu'])
            self.A=P+wt*(P-self.A)
            G=M+wt*(M-G)
        self.grad=self.grad0-cp.sum(self.A*self.mu[:,None],axis=0)
        act=cp.empty(NZ,cp.int32);ma=cp.zeros(1,cp.int32)
        bas=cp.empty((NZ,NZ));check=cp.empty(3)
        self.K('wmBasis',(1,),1,self.A,self.mu,src['kkt']['minimum_priority'],act,ma,bas,check)
        if ma.item()!=self.m or not cp.all(act[:self.m]==self.which).item():
            raise ValueError('contact set changed')
        self.B=bas[:NZ-self.m].copy()
        report['check_basis']=host(check)
        self.P=self.right()
        j=cp.empty((self.m,NZ))
        j[:]=self.A[self.which,:NZ]
        # Check right-inverse contact projection, without a BLAS fallback.
        ref=self.P[:NZ,:self.m]
        report['projection_res']=maximum(cp.sum(j[:,:,None]*ref[None,:,:],axis=1)+cp.eye(self.m))
        print('models',report,flush=True)
        return G,gr,report
    def features(self,H):
        a=self.cfg
        obj=self.projected(H,self.A,self.which,self.B,a.damping)
        S=mat(obj['response'])
        R=sym(mat(obj['raw'])).copy()
        d=H.copy();e=self.A.copy()
        self.K('waAffine',(1,),128,d,e,self.grad,self.c)
        center=self.solve(d,e,a.damping)[:,0].copy()
        val=cp.empty(48)
        self.K('waValue',(1,),64,self.grad,center,S,self.c,self.which,self.m,val)
        feats=cp.empty((8,self.n,F))
        self.K('waBuild',((8*self.n+127)//128,),128,self.ref,self.table,self.use,self.n,val,R,S,feats)
        pulse()
        quality=dict(stationarity=obj['quality'],reduced_proof=obj['material']['residual'],
             eigen=obj['material']['eigenvalues'],spectrum=obj['geometry']['eigenvalues'],
             center=host(center),gradient=host(val),response=host(S),reduced=host(R))
        return quality,S,center,feats
    def pool(self,H):
        a=self.cfg
        quality,S,center,feats=self.features(H)
        n=self.n
        ids=cp.full((WAP,WAS,WAB,n),-1,cp.int32)
        cost=cp.full((WAP,WAS,WAB,n),1.e80,cp.float64)
        count=cp.zeros(WAP,cp.uint64)
        original2,original3=(self.labels.index(s) for s in self.glass[2:4])
        for p in range(WAP):
            self.K('waPairs',(n,),128,n,p,feats,original2,original3,cost,ids,count)
            if p%3==2:pulse()
        m=WAP*WAS*WAB*a.per
        choice=cp.full((m,2),-1,cp.int32)
        self.K('waOrder',(WAP*WAS*WAB,),128,cost,ids,n,a.per,choice)
        info=cp.zeros((m,WAD))
        x=cp.empty((m,NV))
        self.K('waTrial',((m+63)//64,),64,self.ref,self.table,n,feats,center,S,self.A,self.c,self.which,
               self.m,self.mu,choice,a.per,a.portion,x,info)
        pulse()
        return quality,count,x,info
    def scan(self,H,name):
        a=self.cfg;start=time.monotonic()
        quality,count,x,info=self.pool(H)
        m=len(info)
        c0,q0=self.geometry(x)
        original=q0.copy()
        for it in range(a.fix):
            self.K('waRecenter',(m,),32,c0,self.which,self.m,self.P,info,q0,x)
            if it+1<a.fix:c0,q0=self.geometry(x)
        pulse()
        # Full finite rays on the compressed OTF nodes. Invalid candidates
        # are tagged by the ray evaluator before ranking by the score.
        q=cp.empty((m,16))
        for off in range(0,m,96):
            _,_,q[off:off+96]=self.evaluate(x[off:off+96])
            pulse()
        test=cp.zeros((m,8))
        rank=cp.full((4,m),1.e80,dtype=cp.float64)
        stats=cp.zeros((2,8),cp.int32)
        self.K('waScreen',((m+127)//128,),128,m,info,original,q,a.portion,self.prox,test,rank,stats)
        take=a.take
        ix=cp.full((4,take),-1,cp.int32);cnt=cp.zeros(4,cp.int32)
        self.K('waSelect',(4,),256,m,take,info,rank,ix,cnt)
        pulse(force=True)
        doc=dict(statistics=host(stats),shell_sizes=host(count),total_assignments=host(cp.sum(count)),
                 active_closure=maximum(info[:,15]),quality=quality,offers={})
        print('tested',name,doc['statistics'],doc['total_assignments'],doc['active_closure'],flush=True)
        for k,num in enumerate(host(cnt)):
            sel=ix[k,:num];rows=[]
            # Record the lenses needed to replay any nonlinear correction
            # path in a separate worker. No host merit sorting.
            tmp=cp.concatenate((info[sel],test[sel],x[sel]),axis=1)
            for r in host(tmp):
                labels=self.glass.copy()
                labels[int(r[0])]=self.labels[int(r[2])]
                if r[1]>=0:labels[int(r[1])]=self.labels[int(r[3])]
                rows.append(dict(glass=labels,prediction=dict(zip(COLS,r)),finite=dict(zip(SENS,r[WAD:])),state=r[WAD+8:]))
            doc['offers'][OPTIONS[k]]=rows
            if rows:print('offer',name,OPTIONS[k],rows[0]['glass'],rows[0]['prediction']['joint'],rows[0]['finite'],flush=True)
        doc['wall']=time.monotonic()-start
        return doc

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    raw=read(a.matrix)
    if 'schur' not in raw or raw.get('row_max_error',1.)>1.e-9:raise ValueError('unfinished or unverified Hessian')
    e=Border(raw,a)
    doc=dict(params=vars(a),device=ident(),official=False,base=raw['params']['source'],catalogue=e.n,unique=e.total,
        stats='reduced_candidates negative flagged negative_without_switch pilot_ok approximately_feasible proxy_improvements both',
        groups='predicted quadratic, linear within slot and shell; duplicate spectra removed, lists may overlap',
        shells='[0,.25),[.25,.5),[.5,1),[1,2),[2,4),[4,infinity)',arms={})
    H,J,doc['check']=e.model(raw,a.compare)
    for name in a.arms:
        doc['arms'][name]=e.scan(H if name=='lagrange' else J,name)
        save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--matrix',default='runs/w6morse2.json')
    p.add_argument('--compare',default='runs/w6morse3.json')
    p.add_argument('--order',nargs=4,type=int,default=[7,9,6,8])
    p.add_argument('--arms',choices=('lagrange','gn'),nargs='+',default=['lagrange','gn'])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--per',type=int,default=4)
    p.add_argument('--take',type=int,default=16)
    p.add_argument('--fix',type=int,default=3)
    p.add_argument('--damping',type=float,default=0.)
    p.add_argument('--portion',type=float,default=1.)
    p.add_argument('--out',required=True)
    main(p.parse_args())
