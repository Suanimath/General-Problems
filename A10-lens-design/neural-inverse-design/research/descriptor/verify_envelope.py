"""Independent checks for DG10, including all 6*106 singleton moves
and selected finite subsets solved with an independent BVLS implementation."""
from test_catalog import init
from envelope import *
from scipy.optimize import lsq_linear

def verify_small(C,g,j,guard):
    src=read(DATA/f'DG09/small_{j}.json')
    grids=np.asarray(src['grids'])
    S=Supported(C,.0004,src['tau'],grids,src['order'])
    scores=np.asarray(src['oracle'])
    results=[]
    rng=np.random.default_rng([261226,10,j])
    tab=np.array(list(product(*grids)))
    q=S.fit(g)
    p0,u0,info=S.relaxation()
    errors=[]
    for b,center in [(p0,u0),(np.zeros(S.n),u0),(q['b'],u0),(p0,rng.normal(size=18))]:
        exact=np.array([S.price(p,b) for p in tab])
        for cap in (6,40,1600):
            ids,val,meta=S.weighted(b,center,17,cap)
            nxt=np.array([x for x,p in zip(exact,tab) if not (ids==p).all(axis=1).any()])
            err=max(0.,max(exact-scores),meta['floor']-min(nxt),meta['relax_floor']-min(exact),
                    max(abs(np.array([S.price(q,b) for q in ids])-val)))
            if meta['complete']:err=max(err,max(abs(np.sort(exact)[:17]-val)))
            errors.append(err)
            guard.tick(0,1)
    ix=tuple(range(6))
    for mode in ('hull','recenter'):
        for cap in [6,3000]:
            rows,rep=S.propose({key(g)},k=5,rounds=3,maxgroups=cap,mode=mode)
            if not rows:continue
            err=max(0.,rep['lower']-scores[1:].min(),scores[1:].min()-rows[0]['cost'])
            errors.append(err)
            results.append(dict(mode=mode,cap=cap,err=err,score=rows[0]['cost'],gap=rep['gap']))
    require(max(errors)<1.e-11,'incorrect catalog lower bound')
    return dict(support=info,small=results,max_error=max(errors),errors=errors)

def verify_large(C,g,damp,tau,guard):
    """Use the same anchor multiplier for successively longer exact outer lists.
    Any omitted lower bound, as well as every screened-off lower bound, is
    carried into the result. Check the winning box fit in the raw ray space."""
    t=process_time()
    S=Supported(C,damp,tau)
    b,u,rel=S.relaxation()
    lower=0.;seen={key(g)};hist=[];rows=[]
    best=np.inf
    for k in [8,32,128,256]:
        ids,val,rep=S.weighted(b,u,k,150000)
        floor=rep['floor']
        for p,v in zip(ids,val):
            if v>=best:
                floor=min(floor,v);break
            if key(p) in seen:continue
            seen.add(key(p))
            row=S.fit(p);rows.append(row)
            if row['cost']<best:best=row['cost'];win=row
            if S.nqp%16==0:guard.tick(0,1)
        lower=max(lower,floor)
        hist.append(dict(report=rep,k=k,solved=len(rows)))
        if lower>=best-1.e-14:break
    lower=min(lower,min(a['cost']-a['qp_gap'] for a in rows))
    gap=max(0.,best-lower)
    t1=process_time()-t
    # Recreate unreduced model. No reuse of DG09 QR coordinates.
    p=C.P
    d=C.z[18]-parax(C.z)[1] if C.free else 0.
    _,M=focus(C.z,C.f,d,True,C.pivot)
    r,J,v=metric(C.z,C.e,True,C.margin,C.buff,C.beta,p.sign[C.pivot],pivot=C.pivot,cylinder=C.cylinder)
    m=catalog()[0][win['ids']]-optics(C.z)
    o=r+(J@M[:,19:])@m.T.ravel()
    A=(J@M[:,p.var])*p.units
    Q=np.vstack([A,damp*np.eye(len(p.var))])
    s=lsq_linear(Q,-np.r_[o,np.zeros(len(p.var))],bounds=(S.lo,S.hi),method='bvls',tol=1.e-13)
    expect=np.linalg.norm(A@s.x+o)**2+damp**2*(s.x@s.x)+tau**2*np.sum((m@TRANSFORM.T)**2)
    assert abs(expect-best)<1.e-12
    require(abs(S.price(win['ids'],win['b'])-best)<1.e-12,'KKT')
    return dict(damp=damp,tau=tau,solved=len(rows),hist=hist,support=rel,win=win,bvls=expect,lower=lower,
                gap=gap,cpu_search=t1,cpu_verify=process_time()-t-t1)

def run():
    root=DATA/'DG10';guard=Guard(root)
    for n,j in enumerate([0,6,12,35]):
        path=root/f'audit_{j}.json'
        if path.exists():continue
        s=process_time()
        C,g=init(j);small=verify_small(C,g,j,guard);batch=[]
        print('small',j,small['max_error'],flush=True)
        for damp,tau in [(4.e-4,0.),(4.e-4,.00015),(.00035,.00035),(.00015,.00025),(.0006,.00065)]:
            r=verify_large(C,g,damp,tau,guard)
            print('full',j,r['solved'],r['gap'],r['cpu_search'],flush=True)
            batch.append(r);guard.tick(n,4)
        save(path,dict(source=j,ref=g,small=small,full=batch,cpu=process_time()-s))
        guard.tick(n+1,4)
if __name__=='__main__':run()
