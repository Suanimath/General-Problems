"""J14. Bounded Gauss-Newton with a small-ray nonlinear correction.

Each trial is accepted only on the complete working residual. Additional
probe traces are counted at their true ray count, with no free line search.
"""
from relax import *
from scipy.optimize import lsq_linear

class Probe:
    def __init__(self,rule):
        self.rule=rule
        # One on-axis marginal, 2 rim directions and one skew direction per field.
        n=rule.n0;k=rule.k
        half=k//n
        group=[n-1]
        for j in range(2):
            group.extend([n+(j+1)*k-half+u for u in (0,half//2,half-1)])
        group=np.array(group)
        self.take=[np.r_[0,1,group+rule.nbase],group,group]
        self.bundle=[np.ascontiguousarray(p[t]) for p,t in zip((rule.main,rule.extra,rule.extra),self.take)]
        self.values=[None]*3
        self.cost=0
    def capture(self,k,yy):
        self.values[k]=yy[self.take[k]].reshape(-1,yy.shape[2])
    def trace(self,z):
        ys=[]
        for k,p in enumerate(self.bundle):
            self.cost+=len(p)
            values,info=trace(z[:25],p,self.rule.spec[1],False,None if k==0 else z[19+k*6:25+k*6])
            ys.append(values.ravel())
        return np.concatenate(ys)
    def prepare(self,M,units):
        a=np.vstack(self.values)
        self.ys=a[:,0]
        self.A=(a[:,1:]@M if M is not None else a[:,1:20])*units[None,:]
    def correction(self,z,y,step,lo,hi,mu):
        movable=(step>lo+1.e-7)&(step<hi-1.e-7)
        if not movable.any():return step
        A=self.A[:,movable]
        defect=y-self.ys-self.A@step
        P=A.T@A
        P.flat[::len(P)+1]+=mu*mu
        delta=-np.linalg.solve(P,A.T@defect)
        full=step.copy();full[movable]+=delta
        return np.clip(full,lo,hi)

def sqp(H,q,lo,hi):
    """Solve the strictly convex local box problem. Use a feasible active set.
    Bounds include zero. The only approximations are regularization and
    the KKT tolerance. A BVLS fallback covers rare ill-conditioned systems."""
    n=len(q)
    v=np.clip(-np.linalg.solve(H,q),lo,hi)
    state=(v>=hi).astype(int)-(v<=lo).astype(int)
    for k in range(3*n+2):
        active=state!=0
        free=~active
        if free.any():
            a=v.copy()
            a[free]=np.linalg.solve(H[free][:,free],-q[free]-H[free][:,active]@v[active])
            bad=free&((a<lo)|(a>hi))
            if bad.any():
                indices=np.flatnonzero(bad)
                fac=(np.where(a[bad]>hi[bad],hi[bad],lo[bad])-v[bad])/(a[bad]-v[bad])
                t=np.argmin(fac);j=indices[t]
                v=np.clip(v+fac[t]*(a-v),lo,hi)
                state[j]=1 if a[j]>hi[j] else -1
                v[j]=hi[j] if state[j]==1 else lo[j]
                continue
            v=a
        d=(H@v+q)*state
        j=np.argmax(d)
        if d[j]<=1.e-11*max(1.,np.linalg.norm(q,np.inf)):return v
        state[j]=0
    A=np.linalg.cholesky(H).T;b=-np.linalg.solve(A.T,q)
    return lsq_linear(A,b,bounds=(lo,hi),method='bvls',tol=1.e-11).x

def trust(z0,spec=BASE_SPEC,variable=False,maxcall=80,beta=1.,margin=.35,buff=.01,w=1.,
          guard=None,settings=(3,8,9,True),correction=True,mu=.12,history=False,
          accept=.001,model_fn=None,correction_factor=.18,scale=None,jac_limit=None):
    start=perf_counter();cpu=process_time()
    count=Counter()
    m=model() if model_fn is None else model_fn
    e=color_rule(tuple(spec),*settings)
    pr=Probe(e)
    lo,hi=limits(np.sign(z0[:8]),variable,m.bounds)
    units=np.r_[np.full(8,.37),np.full(11,2.)]
    if variable:
        lo=np.r_[lo,np.zeros(6)];hi=np.r_[hi,np.ones(6)]
        units=np.r_[units,np.full(6,.055),np.full(6,.17)]
    if scale is not None:units=scale
    x=np.clip(m.encode(z0) if variable else z0[:19],lo,hi)
    def decode(x,grad):return m.decode(x,grad) if variable else (np.r_[x,z0[19:]],None)
    def cost():
        return dict(**count.report(),rays=e.cost,value_rays=count.value*e.cost+pr.cost,
                    jac_rays=count.jac*e.cost,probe_rays=pr.cost,seconds=perf_counter()-start,cpu=process_time()-cpu)
    logs=[]
    iteration=0
    def tick():
        if guard is not None and (count.value+count.jac)%12==0:guard.tick(0,1)
    def mark(u,code):
        return dict(z=z,q=unpack(z),**u,cost=cost(),iterations=iteration,status=code,history=logs)
    try:
        z,_=decode(x,False)
        count.value+=1;tick()
        r,_,u=e.evaluate(z,False,beta,margin,buff,w)
        val=r@r
        status=0
        while count.value<maxcall and (jac_limit is None or count.jac<jac_limit):
            tick()
            z,M=decode(x,True)
            count.jac+=1
            r,J,u=e.evaluate(z,True,beta,margin,buff,w,pr if correction else None)
            A=(J@M if variable else J[:,:19])*units[None,:]
            if correction:pr.prepare(M,units)
            H=A.T@A;q=A.T@r
            val=r@r
            lower=(lo-x)/units;upper=(hi-x)/units
            accepted=False
            while count.value<maxcall:
                tick()
                count.value+=1
                G=H.copy();G.flat[::len(q)+1]+=mu**2
                step=sqp(G,q,lower,upper)
                a=r+A@step
                predicted=val-a@a
                if predicted<=2.e-14*max(1.,val) or mu>1.e6:
                    status=1
                    count.value-=1
                    break
                reduction=-1.
                try:
                    trial=np.clip(x+units*step,lo,hi)
                    zt,_=decode(trial,False)
                    if correction:
                        y=pr.trace(zt)
                        fixed=pr.correction(zt,y,step,lower,upper,max(correction_factor*mu,.008))
                        trial=np.clip(x+units*fixed,lo,hi)
                        zt,_=decode(trial,False)
                    rt,_,met=e.evaluate(zt,False,beta,margin,buff,w)
                    new=rt@rt;reduction=(val-new)/predicted
                    accepted=(reduction>accept)
                except ArithmeticError:
                    new=None
                    count.invalid+=1
                if history:logs.append([count.value,val,new,mu,reduction,predicted,float(np.linalg.norm(step))])
                if accepted:
                    x=trial;z=zt;u=met;r=rt;iteration+=1
                    if reduction>.82:mu=max(1.e-5,.5*mu)
                    elif reduction<.20:mu*=2.
                    break
                mu*=3.
            if not accepted:break
        require(inside(unpack(z),1.e-8),'bounds')
        return mark(u,status)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as ex:
        return dict(issue=str(ex),cost=cost(),history=logs)

def testqp():
    from scipy.optimize import lsq_linear
    g=np.random.default_rng(5381)
    rec=[]
    for i in range(64):
        n=[19,31][i%2]
        A=g.normal(size=(n+8,n))*10**g.uniform(-2.,2.,size=(1,n))
        b=g.normal(size=n+8)
        lo=-g.uniform(0.,.5,size=n);hi=g.uniform(0.,.5,size=n)
        lo[:i%8]=0.
        best=lsq_linear(A,b,bounds=(lo,hi),method='bvls',tol=1.e-13)
        w=sqp(A.T@A,-A.T@b,lo,hi)
        rec.append([np.linalg.norm(A@w-b),np.linalg.norm(A@best.x-b),np.max(abs(w-best.x))])
    return np.array(rec)
def run():
    root=DATA/'J14';guard=Guard(root)
    if not (root/'qp.json').exists():
        rec=testqp();save(root/'qp.json',rec)
        err=abs(rec[:,0]-rec[:,1]).max();print('qp',err,flush=True)
        require(err<1.e-7,'QP')
    for j,(k,var) in enumerate([(3,False),(0,False),(2,False),(1,False),(3,True),(0,True),(2,True),(1,True)]):
        r=read(DATA/f'J07/trial_{k}.json')
        z=np.array(r['init'] if var else r['rounded']['z'])
        for tag in ('correct','plain','trf'):
            path=root/f'{j}_{tag}.json'
            if path.exists():continue
            er=dict(variable=var,guard=guard,maxcall=80 if tag!='correct' else 74)
            fit=polychromatic(z,**er) if tag=='trf' else trust(z,**er,correction=tag=='correct',history=True)
            save(path,fit)
            brief(f'{j} {tag}',fit)
            guard.tick(j,8)
        guard.tick(j+1,8)
if __name__=='__main__':run()

