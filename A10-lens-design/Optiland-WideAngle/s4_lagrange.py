"""Primal-dual SQP for motion on the geometry and spectral polytope.
Loss = r^T r / 8, feasible sides g >= 0. No interpolated glass at export.
"""
from branch_refine import *
from shadow import labels
from moments import energy
from scipy.spatial import ConvexHull
from scipy.linalg import cholesky,solve_triangular
from scipy.optimize import nnls
import contextlib
alpha=np.asarray([bulk.get(k,[np.nan]*3) for k in names])
known=np.flatnonzero(np.isfinite(alpha).all(1))
grey=names.index('MISC:Rubin-grey')
E0,F0=23.52001,3.800002
def val(r):return float(r.v@r.v/8.)

def qp(H,c,g,A,eps=3.e-12,report=False):
    """min d' H d/2 + c'd for g + A d >= 0, H positive definite.
    Solve the dual in the active subspace of a normalized Gram system.
    Tiny diagonal regularization is excluded from stationarity diagnostics.
    """
    L=cholesky(H,lower=True,check_finite=False)
    t=solve_triangular(L,np.column_stack([-c,A.T]),lower=True,check_finite=False)
    U=t[:,1:].T.copy()
    diag=np.maximum(1.e-11,np.linalg.norm(U,axis=1))
    b=-(g+U@t[:,0])/diag
    U/=diag[:,None]
    nu=np.zeros(len(g));active=np.zeros(len(g),bool)
    z=t[:,0].copy()
    for it in range(160):
        v=b-U@(z-t[:,0])
        v[active]=-np.inf
        j=v.argmax()
        if v[j]<eps:break
        active[j]=True
        while np.any(active):
            p=np.flatnonzero(active)
            B=U[p];D=B@B.T
            D.flat[::len(p)+1]+=2.e-12
            a=np.linalg.solve(D,b[p])
            if a.min()>=-5.e-15:
                nu[p]=a.clip(0)
                break
            k=nu[p]
            f=np.divide(k,k-a,out=np.full_like(k,np.inf),where=a<0.)
            cut=f.argmin()
            nu[p]=(k+f[cut]*(a-k)).clip(0.)
            active[p[cut]]=False;nu[p[cut]]=0.
        z=t[:,0]+nu@U
    d=solve_triangular(L.T,z,check_finite=False)
    mul=nu/diag
    if report:
        diag_info=dict(stationarity=float(np.max(abs(H@d+c-mul@A))),minimum=float(min(g+A@d)),
                complementarity=float(max(abs((g+A@d)*mul))),dual_min=float(min(mul)),passes=it+1)
        return d,mul,diag_info
    return d,mul


def setup(key,fix=None,gridstep=.5,guard=1.,limits=(E0,F0),X=None,I=None):
    cfg=json.loads(Path('models/'+key+'.json').read_bytes())
    z,i=load(key)
    if I is None:I=i
    k=cfg['slot']
    job=Task(I,k,gap=.0003*guard,margin=.00006*guard)
    job.stop_clearance=.0006*guard;job.full_stop=False
    job.cap_limit=1.-max(.00005*guard,.000015)
    job.blank_buffer=(1.+.00001*guard,.00012*guard)
    job.hold_nominal=True;job.dlimit=.02-.000002*min(guard,1.)
    job.extras=tuple(sorted(set(np.arange(gridstep,30.01,gridstep))-set(job.fields)))
    if X is None:X=np.r_[transfer(z,G[i],np.full((8,3),1.65)),limits,coords[I].ravel()]
    job.lock=np.array((I==grey) if fix is None else fix,dtype=bool)
    job.zero=int(np.argmax(abs(X[:16])))
    if k==13 and os.getenv('S4_ARC'):
        from x4safe import Safe
        job.__class__=Safe
        job.cosine=float(os.environ['S4_ARC'])
        job.floor=float(os.environ.get('S4_FLOOR','.30'))
        job.cap_limit=.9965
    return job,X.copy()

def unpack(x,I):
    return transfer(x[:33],np.full((8,3),1.65),G[I])

def geometry(job,x):
    return np.r_[unpack(x,job.I),x[33:35]]

def hull(job,ordinary=True):
    ids=known
    if ordinary:ids=ids[coords[ids,2]>-.35]
    eq=ConvexHull(coords[ids]).equations
    eq=eq[np.sort(np.unique(np.round(eq,9),axis=0,return_index=True)[1])]
    a=-eq[:,:3];b=-eq[:,3]
    free=np.flatnonzero(~job.lock)
    rows=np.zeros((len(free),len(b),59))
    for k,j in enumerate(free):rows[k,:,35+3*j:38+3*j]=a
    return rows.reshape(-1,59),np.tile(b,len(free))

SCALES=np.r_[np.ones(16),np.full(15,3.),1.,.4,.5,.05,np.tile([1.,.70,.55],8)]
def state(job,X,n,m,disk=0):
    os.environ['WIDE_DISCRETE']=str(disk)
    if disk:energy(job,disk,10,8)
    else:
        if hasattr(job,'energy_weights'):del job.energy_weights
        job.nodes=np.vstack([job.nodes[:5],grid(1)[1:-3,:2]])
    return job.evaluate(X,n,m)

def solve(job,x,n,m,steps,disk=0,ordinary=True,lm=1.e-6,verbose=0,limit=.85,
          attract=None,penalty=0.,marker=None):
    z0=x.copy()
    free=np.r_[np.delete(np.arange(33),job.zero),35+np.flatnonzero(np.repeat(~job.lock,3))]
    if len(x)==35:
        assert job.lock.all()
        B=np.empty((0,35));b=np.empty(0)
    else:B,b=hull(job,ordinary)
    P=np.zeros((len(x),len(x)))
    if attract is not None:
        P[35:,35:]=penalty*np.eye(24)
        target=x.copy();target[35:]=coords[attract].ravel()
    else:target=np.zeros_like(x)
    L=P[np.ix_(free,free)]
    weights=SCALES[free]
    def read(y,first=False):
        u,w,mt=state(job,y,n,m,disk) if first else job.evaluate(y,n,m)
        value=val(u)+(y-target)@P@(y-target)*.5
        if not np.isfinite(value) or not np.isfinite(w.v).all():raise ArithmeticError('invalid residual')
        return u,w,mt,value,np.r_[w.v,B@y+b]
    r,w,mt,cost,g=read(x,True);qcount=1
    initial=cost;soc=0;acc=0
    best=cost if min(g)>=-5.e-8 else np.inf;bx=x.copy()
    for it in range(steps):
        J=r.j[:,free]
        H=.25*(J.T@J)+L
        c=.25*(r.v@J)+(P@(x-target))[free]
        A=np.vstack((w.j[:,free],B[:,free]))
        for k in range(15):
            Q=H+np.diag(lm/(weights**2))
            d,mu=qp(Q,c,g,A)
            length=max(abs(d)/weights)
            if length<limit or lm>=.25:break
            lm=min(.25,lm*min(10.,max(1.6,(length/limit)**1.6)))
        rho=np.clip(2.6*mu+1.e-5,1.e-5,2.)
        old=cost+np.maximum(-g,0)@rho
        prediction=max(1.e-17,old-cost-d@(c+.5*H@d)-np.maximum(-(g+A@d),0)@rho)
        candidate=None
        for step in (1.,.5,.25):
            y=x.copy();y[free]+=step*d
            qcount+=1
            try:
                r2,w2,M2,v2,g2=read(y)
            except (ValueError,ArithmeticError):continue
            new=v2+np.maximum(-g2,0)@rho
            if min(g2)<-5.e-8 and (v2<old+prediction*.4 or new<old):
                T=np.vstack((w2.j[:,free],B[:,free]))
                correction,_=qp(Q,np.zeros(len(free)),g2,T)
                if max(abs(correction)/weights)<max(1.e-5,.5*step*length):
                    tmp=y.copy();tmp[free]+=correction
                    qcount+=1
                    try:
                        r3,w3,M3,v3,g3=read(tmp)
                        val3=v3+np.maximum(-g3,0)@rho
                        if val3<new:
                            y,r2,w2,M2,v2,g2,new=tmp,r3,w3,M3,v3,g3,val3
                            soc+=1
                    except (ValueError,ArithmeticError):pass
            if new<old or (min(g2)>-1.e-8 and v2<cost-1.e-14):
                candidate=(y,r2,w2,M2,v2,g2,new,step)
                break
            if step==1. and length<.012:break
        if candidate:
            x,r,w,mt,cost,g,new,step=candidate
            acc+=1
            gain=(old-new)/prediction
            lm=max(3.e-12,lm*(.35 if gain>.65 else (1. if gain>.15 else 2.1)))
            if min(g)>=-5.e-8 and cost<best:best=cost;bx=x.copy()
        else:lm=min(1.,lm*5.)
        if verbose and (it%max(1,verbose)==0 or it==steps-1):
            print('step',it,round(cost,12),round(min(g),11),length,lm,acc,soc,flush=True)
        if length<3.e-7 and min(g)>=-1.e-7:break
    if np.isfinite(best) and (best<cost+1.e-11 or (min(g)<-2.e-6 and best-cost<1.e-5)):
        x=bx
        r,w,mt,cost,g=read(x);qcount+=1
    if marker is not None:
        info=dict(start=initial,final=cost,raw=val(r),slack=float(min(g)),gain=float(initial-cost),
            n=n,m=m,disk=disk,steps=it+1,accepted=acc,evaluations=qcount,corrections=soc,
            shift=float(np.linalg.norm(x-z0)),shortest=float(np.min(w.v)))
        marker.append(info)
    print('stage',disk,n,m,it+1,qcount,acc,soc,val(r),'slack',min(g),'lens',np.linalg.norm(x-z0),flush=True)
    return x

def run(key,name,ordinary='1',lock='grey'):
    start=time.monotonic()
    job,x=setup(key,gridstep=.25)
    if lock=='all':job.lock[:]=True
    elif lock!='grey':job.lock[:]=[str(j+1) in lock for j in range(8)]
    if not job.lock[0] and job.I[0]==grey:raise ValueError('strong front absorption requires fixed material')
    print(key,job.I,job.lock,flush=True)
    r,w,M=state(job,x,6,7,256)
    u,g,M0=job.evaluate(geometry(job,x),6,7)
    assert max(abs(r.v-u.v))<1.e-7 and max(abs(w.v-g.v))<1.e-8
    print('initial',val(r),min(w.v),'time',time.monotonic()-start)
    stages=[];X=[x]
    phases=[(5,6,65,0),(7,9,50,0),(6,7,32,256)]
    if os.getenv('S4_ARC'):
        phases=[(5,6,46,0),(6,7,41,256),(8,10,27,256)]
    for n,m,steps,disk in phases:
        x=solve(job,x,n,m,steps,disk,bool(int(ordinary)),verbose=15,marker=stages)
        X.append(x)
    r,w,M=state(job,x,8,10,256)
    spectra=x[35:].reshape(8,3)
    e,p=cKDTree(coords[known]).query(spectra)
    ids=known[p];ids[job.lock]=job.I[job.lock]
    print('final',key,val(r),min(w.v),'nearest',[(names[m],round(v,4))for m,v in zip(ids,e)],'time',time.monotonic()-start)
    record=dict(key=key,stable=job.lock.tolist(),ordinary=bool(int(ordinary)),score=val(r),slack=min(w.v),stages=stages,
        actual=False,closest=[names[k]for k in ids],distance=e.tolist(),spectra=spectra.tolist())
    Path('runs/'+name+'.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    np.savez('models/'+name+'.npz',I=job.I,closest=ids,x=x,X=np.stack(X),lock=job.lock,slot=job.slot)

if __name__=='__main__':run(*sys.argv[1:])

