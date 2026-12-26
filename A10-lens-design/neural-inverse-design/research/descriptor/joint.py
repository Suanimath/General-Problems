"""DG05. Pricing joint catalog jumps after eliminating the focal constraint.

Per-slot anchor and material columns are evaluated in a common reduced
space. All true prescriptions are re-solved at exact catalog triples.
"""
from pivot import *
from box_price import Mixed,stack_choice

def ordered_unique(d,width,pool=1.,spread=.0,keep=None):
    m=glass()
    idx=np.argsort(d,kind='stable')
    # Distinct names can have exactly the same d,C,F indices.
    _,first=np.unique(m.index[idx],axis=0,return_index=True)
    idx=idx[np.sort(first)]
    if keep is not None:
        diff=np.any(m.index[idx]!=m.index[keep],axis=1)
        idx=np.r_[keep,idx[diff]]
    if pool<=1. or spread<=0.:return idx[:width]
    idx=idx[:int(width*pool)]
    X=np.c_[m.nd[idx],12.*m.D[idx]]
    seen=[0]
    gap=np.full(len(idx),np.inf)
    sigma=np.median(d[idx[:width]])+.00000001
    while len(seen)<min(len(idx),width):
        gap=np.minimum(gap,np.sum((X-X[seen[-1]])**2,axis=1))
        score=gap/np.power(.1*sigma+d[idx],spread)
        score[seen]=-1.
        seen.append(int(np.argmax(score)))
    return idx[seen]
def prefixes(z,width=9,mode='delta',pool=1.,spread=.0,keep=None):
    return [ordered_unique(x,width,pool,spread,keep[i] if keep is not None else None)
             for i,x in enumerate(glass().distances(z,mode))]

class LocalChart:
    def __init__(self,z,f=CODE_F,free=True,k=5,beta=.15,cylinder=True,margin=.32,buff=.006,pivot=0,rim=9,evaluator=None):
        self.z=z=np.asarray(z)
        self.e=e=rule(k,False,rim) if evaluator is None else evaluator
        self.free=free;self.f=f;self.beta=beta;self.cylinder=cylinder;self.pivot=pivot
        self.margin=margin;self.buff=buff
        P=Parameterization(z,f,free,pivot=pivot);self.P=P
        delta=z[18]-parax(z)[1] if free else 0.
        x,M=focus(z,f,delta,True,pivot)
        require(max(abs(x-z))<1.e-7,'chart start must satisfy focus')
        r,J,meta=metric(z,e,True,margin,buff,beta,P.sign[pivot],pivot=pivot,cylinder=cylinder)
        # QR compression preserves costs of *all* linear glass and shape moves.
        B=J@M[:,P.var];D=J@M[:,19:]
        T=np.linalg.qr(np.column_stack([B,D,r]),mode='r')
        self.B=T[:,:B.shape[1]];self.D=T[:,B.shape[1]:-1];self.r=T[:,-1]
        self.meta=meta
        self.ids=None
        self.forward=0;self.jac=e.packet
    def tangent(self,idx):
        U=[];S=[]
        for i,g in enumerate(idx):
            a=material(i)
            offset=catalog()[0][g].T-self.z[a,None]
            U.append(self.D[:,a-19]@offset)
            S.append(np.zeros((self.B.shape[1],len(g))))
        return self.B,self.r,U,S
    def model(self,idx,ridge=.0005,columns=None):
        P=self.P
        B,r,U,S=self.tangent(idx) if columns is None else columns
        return Mixed(B,r,U,S,P.lo-P.x0,P.hi-P.x0,ridge,P.units)
    def warm(self,ids,step,kind='joint'):
        if kind=='power':return apply_material(self.z,ids)
        # Retain the original signs and use the new catalog in the focal solve.
        p=self.P
        x=p.x0+step if kind=='joint' else p.x0
        z=self.z.copy()
        z[19:]=catalog()[0][ids].T.ravel()
        z[p.var]=np.clip(x,p.lo,p.hi)
        z,_=focus(z,self.f,z[18] if self.free else 0.,False,self.pivot)
        return z
def code(ids):
    return tuple(catalog()[0][np.asarray(ids)].ravel())
def choice(idx,ix):return np.array([row[i] for row,i in zip(idx,ix)],int)

def rank(chart,idx,model,seen=(),k=8,iterations=2,limit=3,kind='joint',assignment=choice,per_slot=False):
    """Common dual prices. Optional exclusion of already fitted assignments.
    Candidate lists are heuristic if 'unseen_lower' is below the first price.
    """
    best={};history=[]
    b=model.anchor_dual() if iterations>0 else np.zeros(len(model.low))
    origin=None
    if per_slot:
        # Group only one change relative to index zero in each slot.
        tail=[]
        for i,n in enumerate(model.groups):
            a=np.zeros((n-1,len(model.groups)),int);a[:,i]=np.arange(1,n);tail.append(a)
        tail=np.vstack(tail)
    floor=-np.inf
    for j in range(max(1,iterations)):
        if per_slot:
            common,w=model.terms(b)
            vals=np.broadcast_to(model.t,(len(tail),len(model.t))).copy()
            pen=np.full(len(tail),common)
            for u,t,a in zip(model.W,tail.T,w):
                vals+=u.T[t]
                pen+=a[t]
            vals=np.sum(vals*vals,axis=1)+pen
            take=np.argsort(vals,kind='stable')[:k]
            I,values=tail[take],vals[take]
        else:I,values=model.query(b,top=k)
        tail_value=values[-1]
        for ix,value in zip(I,values):
            g=assignment(idx,ix)
            idkey=code(g)
            if idkey in seen or idkey in best:continue
            if len(best)>=limit and value>=sorted(a['upper'] for a in best.values())[limit-1]:
                tail_value=value;break
            row=model.solve(ix)
            best[idkey]=dict(**row,ids=g,step=row['delta']+stack_choice(model.S,ix))
        floor=max(floor,tail_value)
        ordered=sorted(best.values(),key=lambda a:a['upper'])
        history.append([j,len(best),values[0],tail_value,ordered[0]['upper'] if best else None])
        if len(best)>=limit and ordered[limit-1]['upper']<=floor+1.e-13:break
        if best:b=ordered[0]['b']
        k*=2
    result=[]
    for row in ordered[:limit]:
        g=row['ids']
        try:z=chart.warm(g,row['step'],kind)
        except ArithmeticError:continue
        result.append(dict(ids=g,z=z,cost=row['upper'],number=len(result),step=row['step']))
    return result,dict(size=model.size if not per_slot else len(tail),solved=len(model.solved),
          lower_unexamined=floor,history=history,rank=model.rank,tiny=model.tail)
def drop(c):
    return {k:c[k] for k in ('ids','z','cost','number','step')}
def fit_block(z,f,free,beta,cylinder,steps,guard,k=5,rim=9,mu=.008,pivot=0):
    return solve(z,f,free,k,steps,beta,True,guard=guard,pivot=pivot,cylinder=cylinder,rim=rim,mu=mu)
def one(z,free,cylinder,beta,guard,mode,width,ridge,kind,source=None,k=5,steps=65,iterations=2,pool=1.,f=CODE_F):
    t=process_time();ts=perf_counter()
    chart=LocalChart(z,f,free,k,beta,cylinder)
    current=glass().nearest(z) if source is not None else None
    idx=prefixes(z,width,mode,pool,1.4,current)
    model=chart.model(idx,ridge)
    seen=[] if current is None else [code(current)]
    rows,info=rank(chart,idx,model,seen,k=8,iterations=iterations,limit=2,kind=kind)
    info.update(cpu=process_time()-t,wall=perf_counter()-ts,ids=idx,jac_rays=chart.jac)
    record=dict(rank=info,mode=mode,width=width,ridge=ridge,anchor=kind,free=free,beta=beta,cylinder=cylinder)
    if not rows:record.update(issue='empty list');return record
    row=rows[0];g=row['ids']
    v=fit_block(row['z'],f,free,beta,cylinder,steps,guard,k=k)
    record.update(ids=g,choice=row,fit=v)
    if allowed(v,cylinder):
        record['full_grid']=straight(v['z'],g,f,free)
    return record
def study():
    root=DATA/'DG05';guard=Guard(root)
    sources=(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30)
    setup=[('delta',9,.0006,'joint',1.),('abbe',9,.0002,'joint',1.),
           ('mahal',10,.00035,'power',1.),('delta',11,.00010,'joint',3.)]
    for j,i in enumerate(sources):
        a=read(DATA/f'DG04/trial_{i}.json')
        z=np.array(a['relaxed']['z'])
        for k,(mode,width,ridge,kind,pool) in enumerate(setup):
            p=root/f'trial_{4*j+k}.json'
            if p.exists():continue
            x=one(z,a['free'],a['cylinder'],.15,guard,mode,width,ridge,kind,pool=pool)
            x.update(source=i)
            if 'fit' in x:
                brief((i,k),x['fit'])
            save(p,x)
            guard.tick(j,len(sources))
        guard.tick(j+1,len(sources))
    export(root)
if __name__=='__main__':study()
