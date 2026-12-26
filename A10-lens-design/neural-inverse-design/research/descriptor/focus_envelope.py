"""Closed-form one-sensor variable projection for a fixed exit bundle.

Coefficient order is a,b,c for a*t*t+2*b*t+c. Without any retrace, the
candidate step is the closest point to the scalar optimum in the intersection
of the old worst-field bound and the mechanical constraints. It must still
pass the real solver and pay for an original scalar evaluation.
"""
from base_dg import require,np

def sublevel(a,b,c):
    """Return the component of a*t^2+2*b*t+c<=0 containing zero.

    The sublevel is convex and c<=0. A rationalized expression avoids
    cancellation when the current lens is near the active threshold.
    """
    require(a>=0. and c<=0. and np.isfinite([a,b,c]).all(),'convex interval')
    if a==0.:
        if b<0.:return -.5*c/b,np.inf
        if b>0.:return -np.inf,-.5*c/b
        return -np.inf,np.inf
    t=np.sqrt(b*b-a*c)
    h=-b-np.copysign(t,b)
    if h==0.:return 0.,0.
    return tuple(sorted((h/a,c/h)))

def evaluate(t,Q):
    A,B,C=np.asarray(Q).T
    return (A*t+2.*B)*t+C

def assign(Q,zmax,affine):
    """First row is the native mean, other rows are common-centroid fields.

    affine rows (b,c) require c+b*t>=0 and contain 0. zmax is a trust cap in mm.
    """
    Q=np.asarray(Q,dtype=float)
    require(Q.ndim==2 and Q.shape[1]==3 and len(Q)>1 and np.isfinite(Q).all() and
            np.all(Q[:,0]>=0.) and Q[0,0]>0. and np.all(Q[:,2]>=0.) and zmax>0.,'focus polynomials')
    a,b,c=Q[0]
    desired=-b/a
    hi=zmax;lo=-zmax
    worst=max(Q[1:,2])
    for k,(i,j,q) in enumerate(Q):
        base=c if k==0 else worst
        u,v=sublevel(i,j,q-base)
        lo=max(lo,u);hi=min(hi,v)
    for i,j in affine:
        u,v=sublevel(0.,-.5*i,-j)
        lo=max(lo,u);hi=min(hi,v)
    require(lo<=0<=hi,'input was not feasible')
    step=float(np.clip(desired,lo,hi))
    old=Q[:,2];new=evaluate(step,Q)
    require(new[0]<=c+16.*np.spacing(c) and max(new[1:])<=worst+16.*np.spacing(worst),'invalid profile')
    return dict(stationary=desired,interval=[lo,hi],step=step,old=old,new=new)

def test(count=4096):
    rng=np.random.default_rng(20260415)
    tight=stationary=clipped=0
    err=0.
    gain=[]
    for k in range(count):
        rays=rng.normal(size=(4,9,2))*10**rng.uniform(-2.,1.,size=(4,1,2))
        if k%4==0:rays[:,0,:]*=.001
        a,b=rays.transpose(2,0,1)
        a[0,0]+=.01
        if k%13==0:a[1]=0.
        Q=np.stack(((a*a).sum(axis=1),(a*b).sum(axis=1),(b*b).sum(axis=1)),axis=1)
        affine=np.c_[rng.normal(size=3),rng.uniform(0.,1.,size=3)]
        if k%5==0:affine[0,1]=0.
        x=assign(Q,1.,affine)
        t=x['step']
        ref=((t*a+b)**2).sum(axis=1)
        err=max(err,np.max(abs(ref-x['new'])/np.maximum(1.,ref)))
        require(np.min(affine[:,0]*t+affine[:,1])>=-1.e-13,'affine bound')
        # All sampled feasible steps on an independent grid must be dominated.
        u=np.linspace(-1.,1.,257)
        V=np.sum((a[:,None,:]*u[None,:,None]+b[:,None,:])**2,axis=2)
        ok=(np.max(V[1:],axis=0)<=max(Q[1:,2])) & np.all(
                     affine[:,0,None]*u+affine[:,1,None]>=0.,axis=0)
        require(ref[0]<=np.min(V[0,ok],initial=np.inf)+2.e-12*max(1.,ref[0]),'missed feasible improvement')
        if t==0.:tight+=1
        elif t==x['stationary']:stationary+=1
        else:clipped+=1
        gain.append(1.-ref[0]/Q[0,2])
    hard=[]
    for c in (-1.e-28,0.):
        for b in (1.,-1.,0.):
            ends=sublevel(1.,b,c)
            residual=max(abs(evaluate(t,np.array([1.,b,c]))) for t in ends)
            require(residual<1.e-24,'near-zero sublevel')
            hard.append([b,c,ends])
    return dict(nonoptical=True,tests=count,grid=257,tight=tight,stationary=stationary,other_boundary=clipped,
         exact_error=err,near_zero=hard,seed=20260415)

if __name__=='__main__':
    import sys
    from base_dg import save
    rec=test()
    print(rec)
    if len(sys.argv)>1:save(sys.argv[1],rec)


def choice(model,z,distortion=.0178,window=.12):
    """Keep the submitted edge and working constraints; reject infeasible anchors."""
    from base_dg import CODE_F
    q=model['quadratics']
    h=model['h'][:,0]
    # These slacks have slopes 1 while all other penalized margins are fixed.
    require(min(h)>=0. and model['last_forward']>0.,'active penalty on anchor')
    affine=[(1.,model['last_forward']-1.e-6),(1.,z[18]-3.1),(1.,h[10])]
    target=CODE_F*np.tan(np.deg2rad([9.8,14.]))
    for t,y,v in zip(target,model['chief'],model['slopes'],strict=True):
        for sign in [-1,1]:
            affine.append((sign*v,distortion*t+sign*(y-t)))
    require(abs(model['value']-(q[0,2]+model['f'][0]**2))<1.e-11,'not an unpenalized bundle')
    return assign(q,window,affine)

def project(branch,count=24):
    """A nested, billed ablation, calculated before any independent checks."""
    candidates=sorted(branch.selected,key=lambda r:r['estimate'])[:count]
    L=branch.L
    log=[]
    # Establish parentage before any further nominations.
    for item in candidates:
        z=np.array(item['z'],float)
        entry=dict(parent=item['name'])
        log.append(entry)
        try:
            model=L.nominal(z,profile=True)
            branch.M.algebra('plane',1)
            a=choice(model,z)
            entry.update(a)
            if a['new'][0]>=a['old'][0]-1.e-16:continue
            z[18]+=a['step']
            # L.nominate tests all constraints again, then bills for the native
            # check and both release calls. No optical result is free.
            s=L.nominate(z,item['ids'],'common_plane')
            if s is not None:
                require(abs(s['estimate']-a['new'][0]-model['f'][0]**2)<1.e-11,
                        'sensor prediction differs from trace')
                entry.update(child=s['name'],actual=s['estimate'])
        except ArithmeticError as err:
            entry.update(issue=str(err))
    return log

