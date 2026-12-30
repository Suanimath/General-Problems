"""Budget counts all trials incl seeds & gradient centers.
r5_hsearch.py run TAG FORM MODE ARM SEED LIMIT CAP [NR]. See R5_HYPER.md.
"""
from r5_hlens import Model,sha,counts,names,K,pupil,save
from r5_mega import Emitter,Archive
import os,sys,time,json,numpy as np
from pathlib import Path
from scipy.optimize import minimize
def stamp():
    return {p:sha(p)for p in ('r5_hlens.cpp','r5_hlens.py','runs/r5_hlens.so','r5_mega.py','r5_hsearch.py')}
def atomic(p,**a):
    q=p.with_suffix('.new.npz')
    np.savez_compressed(q,**a);q.replace(p)
def distinct(x,threshold=.2):
    ids=[]
    for i,r in enumerate(x):
        if not ids or np.min(np.linalg.norm(x[ids]-r,axis=1))>=2*threshold:ids.append(i)
    return ids
def stats(y,x):
    if len(y)==0:return dict(n=0)
    values=1e3*y[:,17]
    return dict(n=len(x),um_q=np.quantile(values,[0,.25,.50,.75,1.]).tolist(),
      eq6_um_q=np.quantile(1e3*y[:,18],[0,.5,1.]).tolist(),under_100=int(sum(values<100)),
      under_30=int(sum(values<30)),eps02=len(distinct(x)),eps03=len(distinct(x,.3)),
      fno_q=np.quantile(y[:,4],[0,.5,1.]).tolist(),best=dict(zip(names,y[np.argmin(values)])))
class Trial:
    def __init__(self,tag,form,mode,arm,seed,limit,cap,nr='256'):
        assert arm in ('HL','RP','ONE','SA') and tag.startswith('r5_')
        self.tag=tag
        self.form,self.mode,self.seed,self.limit,self.cap,self.nr=map(int,[form,mode,seed,limit,cap,nr])
        assert self.limit>=1500 and self.limit%25==0 and self.mode in (0,2,4,6)
        self.arm=arm
        self.stage=Path('runs/'+tag+'_state.npz')
        self.path=Path('runs/'+tag+'_sample.npz')
        self.finish=Path('runs/'+tag+'_refine.npz')
        self.signature=json.dumps(dict(form=form,mode=mode,arm=arm,seed=seed,limit=limit,cap=cap,nr=nr,versions=stamp()),sort_keys=True)
        self.rng=np.random.default_rng(self.seed)
        self.model=Model(self.form,self.mode,self.nr)
        self.opt=Emitter()
        self.G=np.random.default_rng(1391+self.seed).normal(size=(2,K))
        self.prog=[]
        self.restarts=0;self.stale=0;self.dry=0
        self.calib=min(2000,25*(self.limit//625))
        self.seed_count=min(5000,25*(self.limit//125))
        self.w0=time.monotonic();self.t0=time.process_time()
    def dt(self):return np.array([time.process_time()-self.t0,time.monotonic()-self.w0])
    def restore(self,r):
        assert self.signature==str(r['signature'])
        c,w=r['elapsed'];self.w0-=w;self.t0-=c
        self.rng.bit_generator.state=json.loads(str(r['rng']))
        self.model.count=r['count'].copy()
    def checkpoint(self):
        return dict(signature=self.signature,rng=json.dumps(self.rng.bit_generator.state),
                    count=self.model.count,elapsed=self.dt())
    def describe(self,x,y):
        if self.arm=='RP':return x@self.G.T
        if self.arm=='ONE':return np.zeros((len(x),2))
        return y[:,1:3]
    def prep(self):
        x=self.rng.uniform(-1,1,(self.calib,K))
        y=self.model(x);desc=self.describe(x,y)
        ok=y[:,0]<1e7
        lo,hi=np.quantile(desc[ok],[.005,.995],axis=0)
        self.observed=np.r_[lo,hi]
        if self.arm!='RP':hi=np.array([.008,.012]);lo=-hi
        self.A=Archive(lo,hi,[2048]*2 if self.arm!='ONE' else [1,1])
        x=self.rng.uniform(-1,1,(self.seed_count,K));y=self.model(x)
        self.x=x[np.argmin(y[:,0])].copy()
        self.best=float(y[:,0].min());self.best_x=self.x.copy()
        self.A.insert(x,y,self.describe(x,y))
        self.rank0=y[np.argmin(y[:,0])].copy()
        ids=np.argsort(y[:,0])[:16]
        self.sx=x[ids].copy();self.sy=y[ids].copy()
        self.sz=self.sx.copy();self.sw=self.sy.copy()
        self.align=np.zeros(2);self.nalign=0
    def sa(self):
        n=25;d=self.model.count[0]/self.limit;ri=self.rng
        ids=ri.permutation(n)%16;j=ri.integers(16,size=n)
        a=np.where((ri.random((n,K))<.25)&(ri.random((n,1))<.35),self.sz[j],self.sx[ids])
        a+=ri.normal(size=a.shape)*(.12*(1.e-3**d))*(ri.random(a.shape)<.32)
        a=np.clip(a,-1,1);y=self.model(a)
        temp=.3*(1e-6**d)
        for m,i in enumerate(ids):
            if y[m,0]<self.sy[i,0]+temp*ri.exponential():self.sx[i]=a[m];self.sy[i]=y[m]
            if y[m,0]<self.sw[i,0]:self.sz[i]=a[m];self.sw[i]=y[m]
        self.best=float(self.sw[:,0].min())
        self.best_x=self.sz[np.argmin(self.sw[:,0])].copy()
    def generate(self):
        y,g=self.model(self.x,True)
        if self.arm=='RP':g[1:]=self.G
        u=g/np.maximum(1.e-20,np.linalg.norm(g,axis=1))[:,None]
        if y[0]<1.e7:
            self.align+=abs(u[1:]@u[0]);self.nalign+=1
        delta=self.opt.sample(g,self.rng)
        a=np.clip(self.x+delta,-1.,1.)
        Y=self.model(a)
        order,n=self.A.insert(a,Y,self.describe(a,Y))
        good,w=self.opt.select(order)
        self.x=.9*self.x+.1*(w@a[good])
        self.dry=0 if n else self.dry+1
        i=np.argmin(Y[:,0])
        if Y[i,0]<self.best:
            self.best=Y[i,0];self.best_x=a[i].copy();self.stale=0
        else:self.stale+=1
        if self.dry>=3 or self.stale>=30 or y[0]>=1.e7:
            self.restarts+=1;self.stale=0;self.dry=0
            self.x=self.A.restart(self.rng) if self.A.data else self.best_x.copy()
            self.opt.reset()
    fields='x best best_x observed rank0 sx sy sz sw align nalign stale dry restarts'.split()
    def search(self):
        if self.path.exists():
            self.restore(np.load(self.path));return
        if self.stage.exists():
            r=np.load(self.stage);self.restore(r)
            self.A=Archive(r['lo'],r['hi'],r['bins']);self.A.load(r,K)
            self.opt.restore(r['state'])
            self.prog=r['prog'].tolist()
            for f in self.fields:
                q=r[f];setattr(self,f,q if q.ndim else q.item())
        else:
            self.prep()
        while self.model.count[0]<self.limit:
            if self.arm=='SA':self.sa()
            else:self.generate()
            n=int(self.model.count[0])
            if n%10000==0 or n==self.limit:
                a=self.A
                row=[n,len(a.data),self.best,self.restarts,a.edge,*self.dt()]
                print(self.tag,*row,flush=True)
                self.prog.append(row)
                atomic(self.stage,prog=self.prog,**self.checkpoint(),state=self.opt.state(),
                    **a.dump(K),**{f:getattr(self,f)for f in self.fields})
        assert self.model.count[0]==self.limit
        self.snapshot()
    def snapshot(self):
        rows=sorted(zip(self.sz,self.sw),key=lambda z:z[1][0])if self.arm=='SA' else self.A.top(500)
        if not rows:
            # diagnostic saved separately when fewer than one point landed in the published grid
            rows=[(self.best_x,self.model(self.best_x))]
        X,Y=map(np.array,zip(*rows))
        atomic(self.path,**self.checkpoint(),X=X,Y=Y,observed=self.observed,progress=self.prog,
           best_x=self.best_x,start=self.rank0,cos=self.align/max(1,self.nalign),ncos=self.nalign,
           bounds=np.array([self.A.lo,self.A.hi]))
    def refine(self):
        r=np.load(self.path)
        self.model.mode=self.mode|1
        X,Y=r['X'],r['Y']
        claim=(Y[:,0]<.1)
        ids=np.arange(min(self.cap,len(X))) # label outside-threshold diagnostics separately
        log=[];x=[];y=[]
        if self.finish.exists():
            ck=np.load(self.finish);self.restore(ck)
            log=ck['log'].tolist();x=list(ck['x']);y=list(ck['y'])
        for i in ids[len(log):]:
            start=self.model.count.copy()
            def fg(u):
                val,g=self.model(u,True)
                return val[0],g[0]
            m=minimize(fg,X[i],jac=True,method='L-BFGS-B',bounds=[(-1.,1.)]*K,
                       options={'maxiter':100,'maxls':30,'ftol':1e-12,'gtol':1.e-9})
            val=self.model(m.x)
            x.append(m.x);y.append(val)
            log.append([i,m.status,m.nit,m.nfev,*list(map(int,self.model.count-start))])
            if (i+1)%16==0 or i+1==len(ids):
                atomic(self.finish,**self.checkpoint(),x=x,y=y,log=log)
                print('refined',self.tag,i+1,'best L/um',min(a[0]for a in y),
                      min(a[17]for a in y if a[0]<1e7)*1.e3,flush=True)
        x=np.asarray(x);y=np.asarray(y);log=np.asarray(log)
        order=np.argsort(y[:,0]);y=y[order];x=x[order];log=log[order]
        hit=claim[ids[order]]
        available=(y[:,0]<1e7)&(abs(y[:,3]-50)<.75)&(y[:,19]<=.2)&(y[:,23]>=.099999)
        converged=log[:,1]==0
        itable=bool(self.arm=='SA' or r['progress'][-1,1]>0)
        official=available & converged & hit & itable
        band=available & (abs(y[:,4]-4)<=.4)
        best=np.argmin(y[:,0])
        doc=dict(implementation=json.loads(self.signature),metrics=names,calibration=self.calib,seeding=self.seed_count,
            initial=r['start'].tolist(),archive=r['progress'].tolist(),observed=r['observed'].tolist(),
            bounds=r['bounds'].tolist(),alignment=r['cos'].tolist(),align_samples=int(r['ncos']),
            cpu_wall_s=self.dt().tolist(),search_cpu_wall_s=r['elapsed'].tolist(),
            cost=dict(zip(counts,self.model.count.tolist())),search_cost=dict(zip(counts,r['count'].tolist())),
            raw=stats(Y,X),under_threshold=int(claim.sum()),n_polished=len(y),
            best_loss=dict(zip(names,y[best])),admitted=stats(y[official],x[official]),
            diagnostic=stats(y[available],x[available]),band=stats(y[band],x[band]),
            best_per_input_index=int(log[best,0]))
        save('runs/'+self.tag+'.json',doc)
        print('complete',self.tag,doc['cost'],doc['admitted']['n'],doc['diagnostic'].get('um_q'),flush=True)
def run(*a):
    z=Trial(*a);z.search();z.refine()
if __name__=='__main__':assert sys.argv[1]=='run';run(*sys.argv[2:])

