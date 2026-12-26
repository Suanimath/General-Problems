"""DG09. Finite catalog verification with direct BVLS and full 3^6 enumeration."""
from catalog_search import *
from scipy.optimize import lsq_linear
def init(j):
    x=read(DATA/f'DG06/trial_{j}.json')
    a=x['full_grid'];g=np.array(a['ids'])
    z=np.array(a['z'])
    return newchart(z,a['f'],a['free'],x['beta'],x['cylinder']),g
def smoke():
    root=DATA/'DG09';guard=Guard(root);out=[]
    for j in (0,6,12,35):
        C,g=init(j);seen={key(g)}
        for damp,tau in [(4.e-4,0.),(4.e-4,.00015),(.00035,.00035),(.00015,.00025),(.0006,.00065)]:
            u=process_time();S=Triangular(C,damp,tau)
            rows,x=S.top(seen,k=8,rounds=2)
            tm=process_time()-u
            row=rows[0] if rows else None
            print(j,damp,tau,'%6.2f'%(tm*1000),x['qp'],[r['nodes'] for r in x['rounds']],
                  None if not rows else ('%.3g'%(x['gap']/row['cost']),round(row['cost']*1.e6,3),int(sum(row['ids']!=g))),flush=True)
            out.append(dict(source=j,ref=g,damp=damp,tau=tau,cpu=tm,best=row,log=x))
            guard.tick(0,1)
        save(root/'smoke.json',out)
    guard.tick(1,1)

def brute(C,g,rng,guard,order,tau):
    grids=prefixes(C.z,3,keep=g)
    S=Triangular(C,.0004,tau,grids,order)
    rows,log=S.top({key(g)},keep=2,k=8,rounds=2)
    test=[np.zeros(S.n),S.fit()['b'],rows[0]['b'],rng.normal(0.,1.e-7,S.n)]
    costs=[];ids=[];bounds=[];qpgap=[];strong=[];keyerrors=[]
    A=C.B*S.units
    U=np.vstack([A,np.eye(S.n)*S.damp])
    counts=0
    for idx in product(*grids):
        m=np.asarray(idx);ds=catalog()[0][m]-optics(C.z)
        r=C.r+C.D@ds.T.ravel()
        sub=lsq_linear(U,-np.r_[r,np.zeros(S.n)],bounds=(S.lo,S.hi),method='bvls',tol=1.e-13)
        y=sub.x;t=r+A@y;term=t@t+S.damp**2*(y@y)+tau**2*np.sum((ds@TRANSFORM.T)**2)
        ids.append(m);costs.append(term)
        bounds.append([S.price(m,b) for b in test])
        if counts%17==0:
            u=S.fit(m);qpgap.append(u['cost']-term);strong.append(S.price(m,u['b'])-term)
            guard.tick(0,1)
        counts+=1
    costs=np.array(costs);ids=np.array(ids);bounds=np.array(bounds)
    for i,b in enumerate(test):
        for cap in [8,9000]:
            mm,prices,info=S.query(b,12,maxgroups=cap)
            truth=np.sort(bounds[:,i])
            actual=np.array([S.price(q,b) for q in mm])
            err=np.max(abs(prices-actual))
            if info['complete']:err=max(err,np.max(abs(truth[:12]-prices)))
            missing=np.array([x for x,q in zip(bounds[:,i],ids) if not (mm==q).all(axis=1).any()])
            keyerrors.append(max(0.,err,info['floor']-min(missing)))
        mm,val,log0=S.singles(b,g,8)
        expect=np.sort(bounds[(ids!=g).sum(axis=1)==1,i])[:8]
        keyerrors.append(np.max(abs(expect-val)))
    best=min(costs[1:])
    gap=max(0.,rows[0]['cost']-log['gap']-best,best-rows[0]['cost'])
    worst=max(max(abs(np.array(qpgap))),max(abs(np.array(strong))),max(keyerrors),np.max(bounds-costs[:,None]),gap)
    rep=dict(grids=grids,order=order,tau=tau,oracle=costs,prices=rows,log=log,worst=worst,
             qp_gap=qpgap,strong=strong,search_error=keyerrors,lower_violation=max(0.,np.max(bounds-costs[:,None])))
    print('max discrepancy',worst,'candidate gap',log['gap'],'true gap',rows[0]['cost']-best,flush=True)
    require(worst<5.e-12,'catalog bound')
    return rep
def verify():
    root=DATA/'DG09';guard=Guard(root)
    for i,j in enumerate([0,6,12,35]):
        p=root/f'small_{j}.json'
        if p.exists():continue
        t=process_time()
        rng=np.random.default_rng([261226,9,j])
        C,g=init(j)
        x=brute(C,g,rng,guard,rng.permutation(6),[.0004,0.,.00025,.0001][i])
        save(p,dict(**x,cpu=process_time()-t,ref=g,source=j))
        guard.tick(i+1,4)
if __name__=='__main__':smoke();verify()
