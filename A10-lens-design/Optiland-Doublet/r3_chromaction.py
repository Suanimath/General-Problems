"""Resolve chromatic energy by the finite secants of Snell refraction.

At each fixed shape the exact variance decomposition first forms the mean
ray across wavelengths, then profiles the index increments for each edge of
the F,d,C triangle. Independent path integration vs endpoint differences.
"""
from r3_action import inputs,action,data,weighted,center,np,Path,json,report
from r3_skew import refract


def endpoint(c,t,g,q,p):
    theta=np.arcsin(p[...,1])
    return refract(c,t,g[:,None,:,None],q,theta)[1]


def derivative(c,t,g,q,p):
    a=[]
    for v in np.eye(2):
        x=endpoint(c,t,g+v[:,None]*1.e-22j,q,p)
        a.append(x.imag*1.e22)
    return np.stack(a,axis=-1)


def integral(c,t,g,q,p,k,l,count):
    nodes,w=np.polynomial.legendre.leggauss(count)
    v=.5*(nodes+1.)
    mix=g[:,k,None]+(g[:,l,None]-g[:,k,None])*v
    D=derivative(c,t,mix,q,p)
    return np.einsum('j,fjrla->frla',.5*w,D)


def between(X,w):
    # All three input variables here denote the same ray label at F,d,C.
    a=X-X.mean(axis=1,keepdims=True)
    u=X.mean(axis=1)
    d=u-np.einsum('r,frk->fk',w,u)[:,None,:]
    e=lambda x:float(1.e6*np.sum(w[:,None]*x*x)/np.prod(x.shape[:-2]))
    ctr=np.einsum('r,fjrk->fjk',w,a)
    return dict(mean_ray_um2=e(d),dispersion_um2=e(a),lateral_um2=float(1.e6*np.mean(np.sum(ctr**2,axis=-1))),
        colour_shape_um2=e(a-ctr[:,:,None,:]),total_um2=e(center(X,w)))


def split(X,D,dg,w):
    # D_fru is the integrated image response to index n or m.
    def inner(a,b):return float(np.einsum('r,frc,frc->',w,a,b)/len(a))
    a,b=D[...,0],D[...,1]
    A=inner(a,a);B=inner(a,b);C=inner(b,b)
    ratio=-B/C
    orth=a+ratio*b
    fixed=dg[0]*orth
    move=(dg[1]-ratio*dg[0])*b
    residual=X-fixed-move
    # Identity includes the small numerical integration defect explicitly.
    err=inner(residual,residual)+2.*inner(fixed+move,residual)+2.*inner(fixed,move)
    assert abs(inner(X,X)-inner(fixed,fixed)-inner(move,move)-err)<1.e-15
    return dict(delta=dg.tolist(),ratio=dg[1]/dg[0],null_ratio=ratio,
        gram=[[A,B],[B,C]],cos=B/np.sqrt(A*C),edge_um2=1.e6*inner(X,X),
        orthogonal_um2=1.e6*inner(fixed,fixed),ratio_cost_um2=1.e6*inner(move,move),
        correction_um2=1.e6*err,max_endpoint_error_mm=float(np.max(abs(residual))),
        energy_slope=float(2.*B*dg[0]+2.*C*dg[1]))


def analyze(key):
    c,t,g=data(key)
    q,p,w=inputs()
    w=w/w.sum()
    X=endpoint(c,t,g,q,p)
    ref=action(c,t,g,q,p)[0]
    assert np.max(abs(X-ref))<1.e-10
    d=between(X,w)
    assert abs(d['total_um2']-400.*report(key)['score'])<1.e-7
    assert abs(d['total_um2']-d['mean_ray_um2']-d['dispersion_um2'])<1.e-8
    cases=[]
    for k,l in [(2,1),(1,0),(2,0)]:
        D=integral(c,t,g,q,p,k,l,6)
        R=integral(c,t,g,q,p,k,l,10)
        delta=g[:,l]-g[:,k]
        edge=split(X[:,l]-X[:,k],R,delta,w)
        edge['from_to']=['FdC'[k],'FdC'[l]]
        edge['max_differential_change']=float(np.max(abs(R-D)))
        assert edge['max_endpoint_error_mm']<1.e-8
        cases.append(edge)
    assert abs(sum(x['edge_um2']for x in cases)/9.-d['dispersion_um2'])<1.e-8
    d['ratio_cost_um2']=sum(x['ratio_cost_um2'] for x in cases)/9.
    d['path_orthogonal_um2']=sum(x['orthogonal_um2']for x in cases)/9.
    d['correction_um2']=sum(x['correction_um2']for x in cases)/9.
    d['dispersion_fraction']=d['dispersion_um2']/d['total_um2']
    # Relaxation: both increments in m would have to close a triangle.
    # The least squares solution here freezes each secant response.
    n=np.array([x['delta'][0] for x in cases])
    v=n*np.array([x['null_ratio']for x in cases])
    weights=np.array([x['gram'][1][1]for x in cases])
    signs=np.array([1.,1.,-1.])
    z=v@signs
    feasible=v-z/(1./weights).sum()*(signs/weights)
    assert abs(feasible@signs)<1.e-16
    floor=z*z/(1./weights).sum()/9.*1.e6
    d.update(triangle_minimum_frozen_um2=float(floor),
        triangle_gap=float(z),best_closed_increments_m=feasible.tolist(),
        inferred_partial_m=float(feasible[0]/feasible[2]),
        actual_partial_m=(g[1,1]-g[1,2])/(g[1,0]-g[1,2]),key=key,edges=cases)
    assert floor<=d['ratio_cost_um2']+1.e-13
    print(key,'dispersion',d['dispersion_fraction'],'energies',d['mean_ray_um2'],d['path_orthogonal_um2'],
            d['ratio_cost_um2'],floor,'partial',d['actual_partial_m'],d['inferred_partial_m'])
    return d


def run():
    ks=['r3focus','r3split0','r3split1','r2pair01','r2fit180','r2finite','r3_cubic_collimated',
        'r3ray_sine','r3skew_skew','r2pair02','r2pair03','r2flint00','r2flint01']
    rows=[analyze(k)for k in ks]
    Path('runs/r3chromaction.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':run()
