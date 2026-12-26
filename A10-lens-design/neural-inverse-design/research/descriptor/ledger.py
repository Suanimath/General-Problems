"""CPU search with separate hard budgets on value and derivative packets.

Each call reserves a whole packet even on a failed trace. Derivative packets
include the primal. They are counted once, separately from value packets.
The telemetry below never sees the final independent audit.
"""
from envelope import *
from moves import true_merit,POLICY
from quality_dg import dense,export,point,actual
from dataclasses import dataclass

@dataclass
class Cap:
    fwd:int=100000
    jac:int=63000
    cpu:float=20.
def record_cost(call):
    d=call['cost']
    return int(d['forward_rays']),int(d['derivative_rays'])
def summary(v):
    return {k:v[k] for k in ('cost','pure','color','poly_um','issue','smallest','min_forward','inside','status') if k in v}
def combine(fits):
    return sum(x[0] for x in fits),sum(x[1] for x in fits)

class Ledger:
    def __init__(self,cap,guard,f=CODE_F,free=True,beta=.025,cylinder=True,margin=.32,buff=.006):
        self.start=process_time();self.start_wall=perf_counter()
        self.guard=guard;self.cap=cap;self.f=f;self.free=free;self.beta=beta;self.cyl=cylinder
        self.margin=margin;self.buff=buff
        self.F=0;self.J=0;self.log=[];self.best=None;self.book=[];self.decisions=[]
        self.deadline=self.start+cap.cpu
    def elapsed(self):return process_time()-self.start
    def available(self,need=0,jac=0):
        if self.guard is not None:self.guard.tick(0,1)
        return self.F+need<=self.cap.fwd and self.J+jac<=self.cap.jac and process_time()<self.deadline
    def checkpoint(self):
        return dict(fwd=self.F,jac=self.J,cpu=self.elapsed(),wall=perf_counter()-self.start_wall)
    def charge(self,fwd,jac,entry):
        self.F+=int(fwd);self.J+=int(jac)
        require(self.F<=self.cap.fwd and self.J<=self.cap.jac,'budget exceeded')
        self.log.append(dict(**self.checkpoint(),**entry))
    def fit(self,z,steps=32,which='6b',rim=5,mu=.003,model=None,correction=True,tag='local',nj=100000,options=None):
        e=samples(which,rim)
        maxcall=min(steps,(self.cap.fwd-self.F+(30 if correction else 0))//(e.packet+(30 if correction else 0)))
        jac=min(nj,(self.cap.jac-self.J)//e.packet)
        if not self.available() or maxcall<1 or (steps>1 and jac<1):return None
        out=solve(np.asarray(z),self.f,self.free,maxcall=maxcall,beta=self.beta,correction=correction,
            guard=self.guard,mu=mu,model=model,cylinder=self.cyl,pivot=0,evaluator=e,jac_limit=jac,
            margin=self.margin,buff=self.buff,deadline=self.deadline,**(options or {}))
        self.charge(*record_cost(out),dict(stage=tag,which=which,spent=summary(out)))
        return out
    def tangent(self,z,which='6b',rim=5):
        e=samples(which,rim)
        if not self.available(0,e.packet):return None
        try:C=newchart(z,self.f,self.free,self.beta,self.cyl,which,rim,self.margin,self.buff)
        except ArithmeticError:C=None
        self.charge(0,e.packet,dict(stage='tangent',which=which,failed=C is None))
        return C
    def score(self,z,g,which='7b',rim=9,tag='candidate'):
        e=samples(which,rim)
        if not self.available(e.packet):return None
        actual(z,g);q=unpack(z,self.free)
        try:
            _,_,meta=metric(z,e,False,self.margin,self.buff,self.beta,1.,probe=getattr(self,"observer",None),pivot=0,cylinder=self.cyl)
            row=dict(z=z,q=q,ids=g,inside=inside(q),**meta)
            valid=allowed(row,self.cyl) and abs(meta['efl']-self.f)<1.e-7
        except ArithmeticError as ex:
            row=dict(issue=str(ex));valid=False
        self.charge(e.packet,0,dict(stage=tag,which=which,eligible=valid,spent=summary(row)))
        if not valid:return None
        row['selected']=true_merit(row,self.beta)
        return row
    def take(self,r):
        if r is None or process_time()>self.deadline:return False
        if self.best is not None and self.best['selected']<=r['selected']:return False
        self.best=r
        self.book.append(dict(**self.checkpoint(),idx=len(self.log)-1,
                             **{k:r[k] for k in ('z','ids','pure','color','poly_um','selected')}))
        return True
    def data(self):
        return dict(cap=vars(self.cap),total=self.checkpoint(),f=self.f,free=self.free,beta=self.beta,
                cylinder=self.cyl,margin=self.margin,buff=self.buff,ledger=self.log,history=self.book,decisions=self.decisions)
    def finish(self):
        out=self.data()
        if self.best is not None:
            row=self.best;z=row['z'];g=row['ids']
            p=process_time()
            val=straight(z,g,self.f,self.free)
            out.update(full_grid=val,ids=g,audit_packet=val['packet'],audit_cpu=process_time()-p)
        return out

def shortlist(L,C,seen,idx,method='hull',current=None,trial=0,keep=1,how='joint',
              settings=None,groups=3800,iters=2,take=6):
    u=process_time()
    if method in ('legacy','legacy_single','wide'):
        ridge,mode,width,pool=POLICY[idx%len(POLICY)]
        if method=='wide':width=13
        grids=prefixes(C.z,width,mode,pool,1.4,current)
        model=C.model(grids,ridge)
        rows,rec=rank(C,grids,model,seen=tuple(code(np.array(q)) for q in seen),
                      k=8,iterations=2,limit=keep,per_slot=method=='legacy_single',kind=how)
        nqp=len(model.solved)+1
        note=dict(heuristic=True,nqp=nqp,size=rec['size'],rank=rec['rank'],history=rec['history'])
    else:
        ridge,tau=settings[idx%len(settings)]
        model=Supported(C,ridge,tau)
        proposals,rec=model.propose(seen=seen,keep=keep,k=take,rounds=iters,maxgroups=groups,
            current=current if method=='single' else None,mode='recenter' if method!='plain' else 'plain')
        rows=[]
        for y in proposals:
            try:z=C.warm(y['ids'],y['delta'],how)
            except ArithmeticError:continue
            rows.append(dict(z=z,ids=y['ids'],cost=y['cost']))
        note=dict(damp=ridge,tau=tau,priced=rec)
    L.decisions.append(dict(**L.checkpoint(),index=idx,method=method,start=current,
        cpu_rank=process_time()-u,choices=[dict(ids=q['ids'],cost=q['cost']) for q in rows],**note))
    return rows

DEFAULT=[(.0004,.00015),(.00027,.00022),(.00012,.0001),(.0005,.0004),
          (.00018,.00006),(.00031,.00012),(.00008,.00005),(.0007,.00025)]
def feedback(L,method='hull',which='6b',rim=5,steps=32,rounds=12,mu=.0035,how='joint',
             settings=DEFAULT,keep=1,full_polish=False):
    if L.best is None:return
    seen={key(L.best['ids'])};chart=None
    for i in range(rounds):
        if not L.available(1500,800):break
        if chart is None:chart=L.tangent(L.best['z'],which,rim)
        if chart is None:break
        rows=shortlist(L,chart,seen,i,method,L.best['ids'],keep=keep,how=how,settings=settings)
        for row in rows:
            g=row['ids'];seen.add(key(g))
            s=L.fit(row['z'],steps,which,rim,mu)
            if s is None:return
            if 'z' in s:
                c=L.score(s['z'],g)
                if L.take(c):chart=None;break
    if full_polish and L.best is not None:
        g=L.best['ids']
        v=L.fit(L.best['z'],50,'7b',9,.0007,tag='polish')
        if v and 'z' in v:L.take(L.score(v['z'],g))
def show(name,x):
    if 'full_grid' not in x:print(name,'no valid design',flush=True);return
    t=x['total'];v=x['full_grid']
    print(name,'%.6f'%(1.e6*v['F']),'poly %.4f'%max(v['poly_um']),len(x['history']),t['fwd'],t['jac'],'%.3f'%t['cpu'],flush=True)
def demo():
    root=DATA/'DG11';guard=Guard(root)
    for j,(exp,num) in enumerate([('DG06',35),('DG05',6),('DG06',12),('DG06',34),('DG05',0),('DG05',2),('DG06',4),('DG06',32)]):
        a=read(DATA/exp/f'trial_{num}.json')['full_grid']
        setup=[('hull',.025,DEFAULT),('single',.025,DEFAULT),('legacy',.025,DEFAULT),
               ('hull',.1,DEFAULT),('hull',.025,[(d*.5,t*.4) for d,t in DEFAULT])]
        for i,(method,beta,settings) in enumerate(setup):
            f=root/f'trial_{5*j+i}.json'
            if f.exists():continue
            L=Ledger(Cap(),guard,beta=beta)
            z=np.asarray(a['z']);g=np.asarray(a['ids'])
            L.take(L.score(z,g))
            fit=L.fit(z,28,'6b',5,.002,tag='initial')
            if 'z' in fit:L.take(L.score(fit['z'],g))
            feedback(L,method=method,settings=settings,full_polish=True)
            x=L.finish()
            x.update(source=[exp,num],method=method,settings=settings)
            save(f,x);show((5*j+i,exp,num,method),x)
            guard.tick(5*j+i+1,40)
    export(root)
if __name__=='__main__':demo()
