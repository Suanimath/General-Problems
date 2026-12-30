"""Equal-process-budget adaptation of projection/restart for the 50 mm challenge.

Every state has six real catalogue elements and a physical stop on S6.
A transition changes one or two neighbouring glasses and can fuse/split
a doublet away from the stop. Its subproblem dimension changes by two.
This is a benchmark adapter, not the original Teh et al. experiment.
"""
import json,time,sys,math,os
from typing import NamedTuple
import numpy as np
from collections import Counter
from r5rest_trace import qc,beam,count,pb,dual,config,OUT
from r5rest_chart import values,reconstruct,chroma,PAIRS,S
clock=time.process_time
class End(Exception): pass
class State(NamedTuple):
    x:np.ndarray
    I:np.ndarray
    mask:int
    cost:float
    rms:float
    gap:float
    distloss:float
    @property
    def key(self):return self.mask,tuple(map(int,self.I))
    def record(self):
        return dict(x=self.x.tolist(),I=self.I.tolist(),names=qc.desc(self.I),mask=self.mask,
                    merit=self.cost,rms_um=self.rms,min_slack_mm=self.gap,distortion_penalty=self.distloss)
def cols(mask):
    m=pb.weld(mask)
    return np.setdiff1d(qc.geoid,np.concatenate((m+1,m+12)))
def score(r,s,eta):
    d=np.minimum(s,0.)
    return float(r@r+eta**2*(d@d))
def solution(x,I,mask,result,eta):
    r,s=(t[0] for t in result)
    parts=r.reshape(5,-1)
    dist=float(parts[:,-1]@parts[:,-1])
    rms=float(np.linalg.norm(parts[:,:-1]))
    return State(x,I,mask,score(r,s,eta),rms,float(s.min()),dist)
class Work:
    def __init__(self,seconds,slot=11):
        self.start=clock()
        self.wall=time.monotonic()
        self.end=self.start+seconds
        self.limit=self.end
        self.stats=Counter()
        self.slot=slot
        count()
    def check(self):
        if clock()>=self.limit:raise End
    def raw(self,x,mask,k,rows=1,aim=4):
        self.check()
        b=beam(mask,k,self.slot)
        self.stats['trace_calls']+=1
        self.stats['jacobians' if rows>1 else 'forward']+=1
        self.stats['trace_'+str(k)]+=1
        r=b(x,rows,aim)
        if r is None:self.stats['invalid_trace']+=1
        self.check()
        return r
    def state(self,x,I,mask,k,eta):
        r=self.raw(x,mask,k)
        if r is None:return None
        return solution(x,I,mask,r,eta)
    def optimize(self,start,k,eta,nsteps,lm=.001):
        """Constrained local steps with the same damped dual solve in every arm."""
        x,I,mask=start[:3]
        idx=cols(mask)
        W=qc.metric[idx]**2
        old=None
        accepted=True
        y=None
        for _ in range(nsteps):
            self.check()
            self.stats['local_attempts']+=1
            if accepted:
                r=self.raw(x,mask,k,26)
                if r is None:return None
                y=solution(x,I,mask,r,eta)
                a,b=r
                J,T=a[idx+1],b[idx+1]
                H=J@J.T
                Q=np.column_stack((-J@a[0],T))
                s=b[0].copy()
                old=y.cost
            A=H.copy()
            A.flat[::len(A)+1]+=W*lm
            U=np.linalg.solve(A,Q)
            C=Q[:,1:].T@U
            try:
                mu=dual(np.ascontiguousarray(C[:,1:]),np.ascontiguousarray(C[:,0]+s),1/eta**2)
            except (RuntimeError,ValueError,np.linalg.LinAlgError):
                self.stats['failed_qp']+=1
                break
            p=x.copy()
            p[idx]+=U[:,0]+U[:,1:]@mu
            if mask:p=pb.union(p,mask)
            trial=self.state(p,I,mask,k,eta)
            accepted=trial is not None and trial.cost<old
            self.stats['local_accepted' if accepted else 'local_rejected']+=1
            if accepted:
                y=trial
                x=p
                lm=max(1.e-9,.39*lm)
            else:lm=min(1.e10,6.4*lm)
        return y

def choose_glass(rng,I,m,cold):
    # A shared, mutable-neighbour prior. Keep an occasional wide proposal.
    old=qc.h[I]
    pool=qc.catalogue
    U=rng.random((m,4))
    out=np.empty((m,2),int)
    for i in range(2):
        d=(qc.h[pool]-old[i])*np.array([1.,2.,1.])
        d=np.einsum('ij,ij->i',d,d)
        rank=np.argsort(d)
        rank=rank[pool[rank]!=I[i]]
        size=len(rank)
        ix=(np.exp(np.log(size)*U[:,i]**(1. if cold else 2.45))).astype(int)-1
        out[:,i]=pool[rank[ix]]
    out[U[:,2]<.37,0]=I[0]
    out[U[:,2]>.63,1]=I[1]
    return out

def proposal(rng,state,m,cold=False,onlyglass=False):
    x,I,mask=state[:3]
    # Do not place a new contact across S6. An edited pair may be cemented
    # internally, but cannot lie across an already cemented boundary.
    ids=[j for j in PAIRS if not mask & ((1<<(j+1))|(1<<(j-1) if j else 0))]
    j=ids[rng.integers(len(ids))]
    prev=bool(mask&(1<<j))
    toggle=not onlyglass and rng.random() < (.65 if prev else .22)
    bond=prev!=toggle
    mask2=mask^(1<<j) if toggle else mask
    I2=choose_glass(rng,I[j:j+2],m,cold)
    if toggle:
        I2[rng.random(m)<.55]=I[j:j+2]
    a,b,c,d,e,f,g=values(x,j)
    n=20./x[25+3*j:31+3*j:3]
    nn=qc.G[I2,1]
    amp=rng.choice([.0,.005,.025,.08],size=m,p=[.25,.25,.3,.2])
    Z=rng.normal(size=(4,m))*amp
    b1=b*(nn[:,0]-1)/(n[0]-1)+.025*Z[0]
    c1=c*(nn[:,1]-1)/(n[1]-1)+.025*Z[1]
    e1=e*(n[0]/nn[:,0])*np.exp(Z[2])
    f1=f*(n[1]/nn[:,1])*np.exp(Z[3])
    g1=np.full(m,g)
    if prev and not bond:
        g1=np.exp(rng.uniform(-4.,1.,m))
    if onlyglass:
        amp[:]=0.
        b1[:]=b;c1[:]=c;e1[:]=e;f1[:]=f
    return mask2,j,I2,b1,c1,e1,f1,g1,bond

def selected(work,src,j,mask,J,Y,mode,rng,prior):
    # A projected change X -> X+d is profiled over all subsequent geometry moves.
    # The inexpensive quadratic is used for selection only. Large perturbations
    # can fail exact Snell, stop, contact or determinant checks.
    x,I,oldmask=src[:3];n=len(Y)
    z=chroma(Y,j,J)
    z0=chroma(x,j,I[j:j+2])
    mismatch=((z-z0)*np.array([1.,.05,25.,1.]))[:,[0,2],:]
    chromcost=np.square(mismatch).sum((1,2))
    if mode=='colour':
        # No Jacobian uses the changed bond topology. Compare only the two
        # endpoint matrices and a conservative bending prior for those moves.
        val=chromcost
    elif mode in ('profile','forced','blue'):
        v=None if mask!=oldmask else work.raw(x,mask,5,44)
        if v is not None:
            r,s=v
            block=r.copy()
            if mode=='blue':
                q=r.reshape((len(r),5,-1))[:,:, :-1].reshape(len(r),5,3,-1)
                block=np.column_stack((r,.43*(q[:,2:,0]-q[:,2:,2]).reshape((len(r),-1))))
            idx=cols(mask)
            active=s[0]<.01
            B=np.column_stack((block,4.*s[:,active]))
            G=B@B.T
            d=Y-x
            V=np.column_stack((np.ones(n),d))
            H=G[np.ix_(idx+1,idx+1)].copy()
            H.flat[::len(H)+1]+=qc.metric[idx]**2*.0002
            # Material coordinates are fixed in the profiled subproblem.
            da=-np.linalg.solve(H,G[idx+1]@V.T).T
            V[:,idx+1]+=da
            rhs=V@s
            merit=np.einsum('ni,ni->n',V@(block@block.T),V)
            penalty=np.minimum(rhs,0.)
            val=merit+36.*np.einsum('ni,ni->n',penalty,penalty)+.0002*np.square(da*qc.metric[idx]).sum(1)
            val+=100.*chromcost
        else:val=chromcost
    else:raise ValueError(mode)
    # Discourage repeated identically-labelled proposals, retain 15% exploratory draws.
    val=val*(1+prior)
    val[~np.isfinite(val)]=np.inf
    order=np.argsort(val)
    width=min(n,1+int(rng.exponential(.36))) if rng.random()<.85 else n
    return int(order[rng.integers(width)])

def jump(work,state,rng,mode,cold,visits):
    work.stats['regen']+=1
    if cold:work.stats['broad']+=1
    x,I,mask=state[:3]
    directed=mode in ('colour','profile','blue','forced')
    m=48 if directed else 1
    mask2,j,J,b,c,e,f,g,bond=proposal(rng,state,m,cold,mode=='glass')
    if mask!=mask2:work.stats['weld' if bond else 'split']+=1
    projection=dict(raw='none',axial='axial').get(mode,'full')
    with np.errstate(all='ignore'):
        Y=reconstruct(x,j,J,b,c,e,f,g,bond,projection)
    work.stats['generated']+=m
    work.check()
    z=2*j
    ok=np.isfinite(Y).all(1)&(np.abs(Y[:,:12])<20.).all(1)&(Y[:,12:23:2]>.8).all(1)
    ok &= (Y[:,13+z]>-.2)
    if bond:
        ok &= J[:,0]!=J[:,1]
    pos=np.flatnonzero(ok)
    work.stats['filter_reject']+=m-len(pos)
    if not len(pos):
        work.stats['jump_failed']+=1
        return None
    J=J[pos]
    Y=Y[pos]
    labels=np.broadcast_to(I,(len(pos),6)).copy()
    labels[:,j:j+2]=J
    prior=np.array([min(10,visits[mask2,tuple(L)]) for L in labels])
    k=selected(work,state,j,mask2,J,Y,mode,rng,prior) if directed else 0
    work.check()
    cand=work.state(Y[k].copy(),labels[k].copy(),mask2,5,6.)
    if cand is None:
        work.stats['jump_failed']+=1
        return None
    visits[cand.key]+=1
    work.stats['valid_jump']+=1
    return cand
def reservoir_update(pool,state):
    for k,old in enumerate(pool):
        if state.key==old.key:
            if state.cost<old.cost:pool[k]=state
            return
    if len(pool)<5:pool.append(state)
    else:
        i=max(range(len(pool)),key=lambda j:pool[j].cost)
        if state.cost<pool[i].cost:pool[i]=state
def hazard(old,new,T=.045):
    # Adapt the upstream constant schedule and six-of-twelve glass model.
    # Compute P(t > k) directly for independent unit exponential clocks.
    mu=.25/(.16*9.99*9.9)
    if new is None:return 1.
    rate=math.exp(np.clip((new.cost-old.cost)/T,-50,50))-1+5*T*mu*math.exp(min(50.,new.cost/T))
    return rate/(1.+rate) if rate>0 else 0.
def search(work,key,seed,mode,seconds):
    if mode in ('siew','frozen','inverse'):
        from r5rest_frozen import screen
        work.limit=work.start+.82*seconds
        ranked,log=screen(work,key,seed,mode=='frozen',inverse=mode=='inverse')
        work.stats['distinct']+=len(ranked)
        work.stats['screen_min_slack_ge0']+=sum(row.gap>=0 for row in ranked)
        return finish_candidates(work,ranked,log,ranked[0].cost if ranked else None)
    x,I,_=qc.baseline(key)
    I=np.array([qc.catalogue[np.flatnonzero((qc.G[qc.catalogue]==qc.G[i]).all(1))[0]] for i in I])
    work.limit=work.start+.82*seconds
    base=work.state(x,I,0,5,6.)
    assert base is not None
    pool=[base]
    state=base
    visits=Counter([base.key])
    got={};log=[]
    try:
        step=0
        while True:
            work.check()
            step+=1
            rng=np.random.default_rng([int(seed),int(step)])
            # Independent outer keys avoid shifting future random streams on failures.
            k,t,cold=rng.random(3)
            nxt=work.optimize(state,5,6.,20)
            work.stats['outer']+=1
            if nxt is not None and nxt.key!=base.key:
                prev=got.get(nxt.key)
                if prev is None or prev.cost>nxt.cost:got[nxt.key]=nxt
            p=hazard(state,nxt)
            death=(step%2==0) if mode in ('glass','forced') else k<p
            death=bool(death or nxt is None)
            log.append((step,clock()-work.start,state.cost,nxt.cost if nxt else None,p,death,state.mask))
            if death:
                reservoir_update(pool,state)
                src=pool[int(t*len(pool))]
                proposal1=jump(work,src,rng,mode,cold<.1/(len(pool)+.1),visits)
                state=src if proposal1 is None else proposal1
            else:state=nxt
    except End:
        pass
    work.stats['distinct']+=len(got)
    work.stats['bonded']+=sum(row.mask!=0 for row in got.values())
    work.stats['pool_size']+=len(pool)
    work.stats['distinct_attempted']+=len(visits)-1
    work.stats['screen_min_slack_ge0']+=sum(row.gap>=0 for row in got.values())
    # No inherited anchor may be selected. Each arm ranks only its own candidates.
    ranked=sorted(got.values(),key=lambda r:r.cost)
    return finish_candidates(work,ranked,log,min(s.cost for s in pool))

def finish_candidates(work,ranked,log,pool_best):
    finish=[]
    work.limit=work.end-.006
    try:
        for trial in ranked:
            y=trial
            work.stats['finish_started']+=1
            for level,eta,niter in ((7,12.,24),(13,100.,18),(14,600.,8)):
                y=work.optimize(y,level,eta,niter,.0001)
                if y is None:break
            if y is None:continue
            work.check()
            finish.append(y)
            work.stats['finish_done']+=1
    except End:pass
    return ranked,finish,log,pool_best

