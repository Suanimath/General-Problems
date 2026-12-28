"""Select six real F,d,C triplets by successive partial minimization.
At every depth first eliminate the suffix. For retained partial prefixes
also enforce one suffix slot at a time. The largest such conditional
increment is necessary for ANY completion of the positive-definite suffix.
Pruning a finite beam is heuristic. The nonlinear optical problem is always
retested with true catalogue triplets.
"""
from p4_rejoin import *
from q4_core import coord,inverse,h
from p4_joint import kkt

def scale(p):
    # Optical feature differential used only to set a metric in F,d,C.
    return np.stack([coord((p['x'][26:]+1.e-24j*e).reshape(6,3)).imag.ravel()*1.e24 for e in np.eye(18)],axis=1)

def affine(p,reg,which=None):
    # Generalized Schur reduction. A released nominal contact usually
    # causes a nonzero drift even for dn=0; retain the affine constant.
    if which is None:which=p['active']
    H=p['H'].copy();H[:25,:25]+=reg*np.eye(25)
    c=p['g'];A=p['J'][which]
    Q=kkt(H[:25,:25],A[:,:25])
    rhs=np.vstack((-np.c_[c[:25],H[:25,25:]],np.c_[p['slack'][which],A[:,25:]]))
    sol=np.linalg.solve(Q.astype(float),rhs)
    lift=np.zeros((44,19));lift[0,0]=1;lift[1:26]=sol[:25];lift[26:,1:]=np.eye(18)
    mat=np.zeros((44,44));mat[0,0]=p['f'];mat[0,1:]=mat[1:,0]=c/2;mat[1:,1:]=H/2
    red=lift.T@mat@lift
    # Avoid infinite step rewards when a dropped inequality is violated.
    free=np.setdiff1d(p['active'],which)
    if len(free):
        # Trust penalty for drift, separate from physical merit.
        lens=np.c_[p['slack'][free],p['J'][free]]@lift
        red+=4.e-8*(lens.T@lens)
    return (red+red.T)/2,lift,sol[25:]

def matrix(p,reg,which=None):
    J=scale(p)
    cost,lift,prices=affine(p,reg,which)
    A=np.eye(19);A[1:,1:]=np.linalg.inv(J)
    metric=A.T@cost@A
    metric=(metric+metric.T)/2
    values=(G[catalogue][None,:,:]-spectrum(p)[:,None,:])
    values=np.stack([v@J[3*i:3*i+3,3*i:3*i+3].T for i,v in enumerate(values)])
    return metric,values,lift@A,prices@A

def partial(R,i,reg):
    n=1+3*i
    A=R[:n,:n].copy()
    if n==len(R):return A,None
    B=R[n:,:n];C=R[n:,n:].copy()
    rid=max(.5*reg,1.e-8-1.02*float(np.linalg.eigvalsh(C).min()))
    C.flat[::len(C)+1]+=rid
    inv=np.linalg.inv(C);inv=(inv+inv.T)*.5
    M=-inv@B
    A+=B.T@M
    return (A+A.T)*.5,(M,inv,rid)
def first(v,count):
    if len(v)<=count:return np.argsort(v)
    ix=np.argpartition(v,count-1)[:count]
    return ix[np.argsort(v[ix])]


def search(model,order,width,regularizer,look=6,trust=0.,extra=0.,box=0.):
    H,V,T,U=model
    order=np.array(order)
    L=np.r_[0,1+coords(order)]
    R=H[np.ix_(L,L)].copy();T=T[:,L]
    R[1:,1:]+=np.eye(18)*(.5*extra)
    V=V[order]
    choices=np.zeros((1,6),np.int32)
    previous=np.ones((1,1))
    for i,j in enumerate(order):
        A,rest=partial(R,i+1,regularizer)
        X=V[i]
        # All ordered catalogue points including the current choice.
        base=np.sum((previous@A[:-3,:-3])*previous,axis=1)
        unary=np.einsum('ij,ij->i',X@A[-3:,-3:],X)
        cost=2.*(previous@A[:-3,-3:])@X.T
        cost+=base[:,None];cost+=unary
        if box>0.:
            allowed=np.linalg.norm(X,axis=1)<=box
            assert allowed.any()
            cost[:,~allowed]=np.inf
        candid=first(cost.ravel(),width*(look if rest is not None else 2))
        candid=candid[np.isfinite(cost.ravel()[candid])]
        f=cost.ravel()[candid]
        back,glass=np.divmod(candid,len(catalogue))
        Z=np.column_stack((previous[back],X[glass]))
        if rest is not None:
            M,inv,ridge=rest
            mid=Z@M.T
            loss=[]
            for k in range(5-i):
                s=slice(3*k,3*k+3)
                P=np.linalg.cholesky(np.linalg.inv(inv[s,s]))
                best=cKDTree(V[i+1+k]@P).query(mid[:,s]@P,workers=1)[0]**2
                loss.append(best)
            # 'max' is a valid local increment. Any added mean term is a
            # ranking heuristic, never used as a certificate.
            f+=np.max(loss,axis=0)+.25*np.mean(loss,axis=0)
            zz=np.c_[Z,mid]
        else:zz=Z
        if trust:
            amount=np.maximum(abs(zz@T[1:26].T)-trust,0.)
            f+=1.e-6*np.sum(amount**2,axis=1)
        keep=first(f,width)
        choices=choices[back[keep]]
        choices[:,j]=catalogue[glass[keep]]
        previous=Z[keep]
    return choices,f[keep]
def pool6(p,width=112,norders=10,seed=20261228,local=True):
    settings=[(2.e-7,None,.000012,.000001,.8),(2.e-6,None,1.e-6,0.,1.25),
              (6.e-6,None,.000002,0.,0.),(2.e-7,10,.000005,.000001,.70),
              (7.e-7,19,1.e-5,0.,1.0),(5.e-7,1,4.e-6,1.e-6,1.),
              (5.e-7,24,1.e-5,.000002,1.4),(7.e-7,14,3.e-6,0.,.85)]
    rng=np.random.default_rng(seed)
    all_orders=[(0,1,3,2,5,4),(3,4,5,2,0,1),(1,2,0,5,3,4),(5,0,1,2,4,3),(4,1,3,2,5,0)]
    for _ in range(max(0,norders-5)):all_orders.append(rng.permutation(6))
    pool=[];t0=time.monotonic()
    for reg,event,ridge,bias,radius in settings:
        active=p['active'].copy()
        if event is not None:active=np.setxor1d(active,[event])
        model=matrix(p,reg,active)
        if local:
            # A remote saddle direction is a poor guide to the discrete
            # branch. Restrict individual layers and stabilize negative
            # curvature before, not after, prefix pruning.
            Q=model[0];values,vectors=np.linalg.eigh(Q[1:,1:])
            near=Q.copy()
            near[1:,1:]=(vectors*np.maximum(values,1.e-6))@vectors.T
        for t,order in enumerate(all_orders[:norders]):
            boxed=(.42,.60,.83,1.30)[t%4] if local else 0.
            use=(near,*model[1:]) if local and t%3!=0 else model
            reg2=(3.e-6 if t%2 else 1.e-5) if local else 0.
            a,f=search(use,order,width,ridge,look=9,trust=radius,extra=bias+reg2,box=boxed)
            pool.append(a[:max(30,width//2)])
        print('event',event,reg,flush=True)
    I=np.unique(np.vstack(pool),axis=0)
    count=np.sum(I!=p['I0'],axis=1)
    print('choices',len(I),'differing',np.bincount(count,minlength=7),'time',time.monotonic()-t0,flush=True)
    return I[count>0]
def explore(names,prefix='p4m',num='112',orders='10',tested='22'):
    for key in names.split(','):
        p=load_anchor(key)
        if 'I0' not in p:p['I0']=p['I1']=p['I']
        ids=pool6(p,int(num),int(orders),local=(prefix!='p4m'))
        np.savez('models/'+prefix+key+'_pool.npz',I=ids.astype(np.int32),source=key)
        evaluate(p,ids,prefix+key,int(tested),alternate=7)
if __name__=='__main__':explore(*sys.argv[1:])

