"""DG16. Unit checks for the physical bounds, including truncated catalog search."""
from cold import *
from scipy.optimize import minimize
def chart(i,guard):
    t=read(DATA/'DG14'/f'trial_{i}.json')
    L=Bench(Cap(),guard,shop=t['shop'],beta=t['beta'])
    return L,PhysicalChart(L,t['full_grid']['z']),np.array(t['ids'])
def jacobian(L,z,rng):
    # At smooth points interior to the simple box. One-sided at active bounds
    # is not a check of the unprojected map, so nudge the starting chart first.
    P=Parameter(z,L,True,(),material_scale=.5)
    x=P.start.copy()
    d=P.d
    x[:d]=np.clip(x[:d],P.P.lo/P.P.units+.0001,P.P.hi/P.P.units-.0001)
    Z,D=P.decode(x,True)
    out=[]
    E=samples('6b')
    y,h,_=E.real(Z,True)
    H,B=constraints(Z,h,True,L,7,P.P.sign[7],y[0])
    J=view(y,E,L.beta)[:,1:]@D
    for _ in range(6):
        v=rng.normal(size=x.shape);v/=np.linalg.norm(v)
        def eval_at(a):
            w=P.decode(x+a*v,False)[0]
            Y,H,_=E.real(w,False)
            return w,view(Y,E,L.beta)[:,0],constraints(w,H,False,L,7,P.P.sign[7],Y[0])[0]
        step=1.e-5;lo=eval_at(-step);hi=eval_at(step)
        diff=[(a-b)/2/step for a,b in zip(hi,lo)]
        out.append([np.linalg.norm(m@v-t)/max(1.e-10,np.linalg.norm(t)) for m,t in zip([D,J,B@D],diff)])
    return out
def crosscheck(S,g):
    # Direct objective and constraint matrices at one composition. This path uses
    # no QR or shared multipliers in its gradients and uses SciPy SLSQP.
    C=S.chart;P=C.P
    d=C.z[18]-parax(C.z)[1]
    _,M=focus(C.z,C.f,d,True,C.pivot)
    Y,H,_=C.e.real(C.z,True)
    a=view(Y,C.e,C._beta)
    R=a[:,1:]@M
    m=(catalog()[0][g]-optics(C.z)).T.ravel()
    c=a[:,0]+R[:,19:]@m
    B=R[:,P.var]*P.units
    z=S.offsets(g)
    T=C.G;o=C.g+C.L@m
    A=np.column_stack([T,np.full(len(T),1./S.rho)])
    def cost(q):
        y=q[:-1];v=c+B@y
        return (v@v+(y@y)*S.damp**2+(z@z)*S.trust**2+q[-1]**2)*1.e3
    def grad(q):
        y=q[:-1]
        return np.r_[B.T@(c+B@y)+S.damp**2*y,q[-1]]*2.e3
    j=S.fit(g);y=j['delta']/S.units
    p=np.r_[y,j['slack']*S.rho]
    err=abs(cost(p)*.001-j['cost'])
    # Start the independent optimizer near (but off) the solution, with
    # different bounds handling. The primal/dual interval itself is checked below.
    x=p*.8
    opt=minimize(cost,x,jac=grad,method='SLSQP',
                 constraints=dict(type='ineq',fun=lambda x:o+A@x,jac=lambda x:A),
                 bounds=[*zip(S.lo,S.hi),(0.,None)],options={'ftol':1.e-12,'maxiter':200})
    return dict(raw_error=err,independent=opt.fun*.001,opt_success=bool(opt.success),value=j['cost'],
                scipy_gap=opt.fun*.001-j['cost'],primal_violation=max(0.,-min(o+A@p)),min_gap=j['qp_gap'])
def audit(i,guard):
    L,C,g=chart(i,guard);C._beta=L.beta
    rng=np.random.default_rng([261226,16,i]);q=unique()
    pts=catalog()[0][q]@TRANSFORM.T
    close=np.argsort(np.linalg.norm(pts[None,:,:]-optics(C.z)[:,None,:]@TRANSFORM.T,axis=2))
    grids=q[close[:,:3]]
    assert key(grids[:,0])==key(g)
    S=Elastic(C,.00035,.0002,grids,rng.permutation(6))
    tab=np.array(list(product(*grids)))
    true=[S.fit(x) for x in tab]
    val=np.array([v['cost'] for v in true]);gaps=np.abs([v['qp_gap'] for v in true])
    require(max(gaps)<1.e-11,'fixed QP duality')
    b,x,detail=S.relaxation()
    trials=[];errs=[0.]
    for v,u in [(b,x),(true[0]['b'],np.zeros(18)),(np.abs(rng.normal(size=len(b)))*.001,rng.normal(size=18))]:
        exact=np.array([S.price(a,v) for a in tab])
        errs.append(max(exact-val))
        for cap in [6,30,1000]:
            ids,s,r=S.weighted(v,u,14,cap)
            omitted=np.array([z for z,t in zip(exact,tab) if not (t==ids).all(axis=1).any()])
            errs.extend([r['floor']-min(omitted),r['relax_floor']-min(exact),
                         max(abs(np.array([S.price(t,v) for t in ids])-s))])
            if r['complete']:errs.append(max(abs(np.sort(exact)[:len(s)]-s)))
    for nc in (6,1024):
        rows,info=S.propose({key(g)},k=8,rounds=3,maxgroups=nc,mode='recenter')
        require(bool(rows),'empty result')
        errs.extend([info['lower']-min(val[1:]),min(val[1:])-rows[0]['cost']])
        trials.append(dict(search=info,best=rows[0]['cost'],exact=min(val[1:])))
    independent=[crosscheck(S,a) for a in tab[[0,1+np.argmin(val[1:]),105,657]]]
    fd=jacobian(L,C.z,rng)
    require(max(errs)<1.e-11 and np.max(fd)<2.e-5,'pricing/derivative error')
    require(max(u['raw_error'] for u in independent)<1.e-11,'direct profile')
    return dict(source=i,max_qp=max(gaps),max_bound=max(errs),trials=trials,grid=grids,
                profile=independent,fd_error=fd,oracle=val,order=S.order,relaxed=detail)
if __name__=='__main__':
    p=DATA/'DG16';guard=Guard(p)
    for i in (0,6,14,33,34,45):
        f=p/f'review_{i}.json'
        if not f.exists():save(f,audit(i,guard))
        t=read(f)
        print(i,t['max_bound'],t['max_qp'],np.max(t['fd_error']),[(x['opt_success'],round(x['scipy_gap'],13)) for x in t['profile']])
        guard.tick(0,1)
    guard.tick(6,6,True)
