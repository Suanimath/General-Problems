"""LD01l. Exhaustive validation of the *finite surrogate* and material chart.
Uses artificial QPs and independent optical equalities. No design selection.
"""
from half_pair import *
def artificial(guard,t):
    rng=np.random.default_rng([26122609,t])
    a,b,d,n,k=rng.integers([4,5,16,4,2],[14,14,58,12,10])
    p=Plane.__new__(Plane)
    p.meter=Meter(dict(calls=100000,gradients=1000,cpu_cap=60,wall_cap=600),guard)
    p.mu=.06;p.tau=.02;p.rho=.4
    p.J=J=rng.normal(size=(d,n));p.JT=J.T.copy()
    if t%3==0:J[:,0]=J[:,1];p.JT=J.T.copy()
    p.z=np.zeros(37);p.Q=J.T@J+p.mu**2*np.eye(n)
    p.C=np.vstack([np.eye(n),-np.eye(n),rng.normal(size=(k,n))])
    p.H=np.eye(n+1);p.H[:-1,:-1]=p.Q;p.H[-1,-1]=p.rho**2
    p.slack=np.r_[np.zeros(2*n),np.ones(k)]
    p.A=np.vstack([p.C.T,p.slack])
    p.nqp=0
    p.h=rng.uniform(.01,.7,size=2*n+k);p.h[-1]=-1.
    p.r=rng.normal(size=d)
    p.origin=p.step(p.r,p.h)
    def side(m):
        S=.5*p.h+rng.normal(size=(m,2*n+k))*.12
        S[:,:2*n]=abs(S[:,:2*n])
        return Slices(np.zeros((m,18)),np.repeat(np.arange(m)[:,None],3,axis=1),
                 rng.normal(size=(m,d)),S,rng.random(m),{})
    X,Y=side(a),side(b)
    keep=3
    rows,info=p.solve_pairs(X,Y,keep=a*b,limit=a*b)
    require(len(rows)==a*b and info['verified_model_topk'],'all pairs')
    ranked=[]
    worst=-1.e10;primal=0.
    for row in rows:
        i,j=row['index']
        r=X.residual[i]+Y.residual[j];h=X.slack[i]+Y.slack[j]
        step=row['step'];err=r+J@step
        deficit=np.maximum(0.,-h-p.C@step)
        require(np.max(deficit[:2*n])<1.e-8,'bound')
        direct=err@err+(p.mu**2)*(step@step)+(p.rho*max(deficit))**2+p.tau**2*(X.distance[i]+Y.distance[j])
        primal=max(primal,abs(direct-row['qp']))
        worst=max(worst,row['lower']-direct)
        ranked.append((direct,i,j))
    require(primal<2.e-9 and worst<1.e-8,'dual bound')
    rows,info=p.solve_pairs(X,Y,keep=keep,limit=min(40,a*b))
    error=rows[-1]['qp']-sorted(ranked)[keep-1][0]
    require(not info['verified_model_topk'] or abs(error)<2.e-8,'unsafe certificate')
    return dict(test=t,total=a*b,lower_error=worst,primal_error=primal,certified=info['verified_model_topk'],
              shortlist_excess=error)
def physical(row):
    z,g=point(row)
    mat=[]
    for side in [False,True]:
        a,b=hm.half(z),hm.half(z,True)
        own=b if side else a
        incident=shear.ray_for_right(a,b) if side else np.array([1.,0.])
        for mode in ('nearest','single','joint'):
            ids,d,tried=triples(own,76,6,0,mode)
            require(d[0]<1.e-16 and len(set(map(tuple,ids)))==len(ids),'unique triples')
            if mode=='single':require(np.all((ids!=ids[0]).sum(axis=1)<=1),'Hamming one')
            n=hm.catalog_planes(ids)
            for kind in ['full','ray']:
                h=mechanical_fit(own,n,kind,incident)
                err=hm.matrix(h)-hm.matrix(own)
                if kind=='ray':err=shear.action(err,incident)
                mat.append(np.max(abs(err)))
    require(max(mat)<1.e-8,'material transport')
    return max(mat)
if __name__=='__main__':
    root=DATA/'LD01l';guard=Guard(root)
    art=[artificial(guard,i)for i in range(32)]
    phy=[physical(row)for row in read(DATA/'DG32/subset.json').values()]
    save(root/'exact.json',dict(qp=art,transport=phy))
    print(sum(r['total']for r in art),sum(r['certified']for r in art),
          max(r['primal_error']for r in art),max(r['lower_error']for r in art),
          max(r['shortlist_excess']for r in art),max(phy))

