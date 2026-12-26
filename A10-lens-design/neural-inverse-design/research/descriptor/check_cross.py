"""Algebraic controls and a separate GPU check for the mixed screen."""
from base_dg import *
from cross_fit import *
from argparse import ArgumentParser
from collections import Counter
from gpu_runtime import digest

def algebra(acc=None):
    rng=np.random.default_rng(7289963)
    worst=Counter()
    def check(tag,x,y,tol=1.e-10):
        error=float(np.max(abs(x-y)/np.maximum(1.,np.maximum(abs(x),abs(y)))))
        worst[tag]=max(worst[tag],error)
        require(error<tol,tag+' '+str(error))
    cases=64
    pairs=0
    ranks=set()
    for t in range(cases):
        m,n,l,d,c=(8+t%4,9+t%5,45+t,5+t%7,15)
        a,b=1+t%4,1+t//4%4
        h=rng.normal(size=(m,a))
        k=rng.normal(size=(n,b))
        h[0]=0.;k[-1]=0.
        h[1]=h[2];k[-2]=k[-3]
        X,I=interpolation(h)
        Y,K=interpolation(k)
        ranks.add((len(I),len(K)))
        require(len(I)==a and len(K)==b,'basis dimension')
        check('interpolation',X@h[I],h)
        check('interpolation',Y@k[K],k)
        check('annihilation',X[0],np.zeros(a))
        aa=rng.normal(size=(a,b,l))
        W=np.einsum('ia,jb,abt->ijt',h[I],k[K],aa).reshape(-1,l)
        ub=rng.normal(size=(m,l));vb=rng.normal(size=(n,l))
        u,v=[rng.normal(size=(e,c))for e in (m,n)]
        J=rng.normal(size=(l,d));J[:,0]=J[:,1]+.2*J[:,0]
        y=rng.random(c);C=rng.normal(size=(c,d))
        if t%5==0:y*=0.
        mu=.15;rho=.7
        eps=np.ones(c);eps[:7]=0.
        pa=rng.random(m);pb=rng.random(n)
        model=Interaction(X,Y,W,{})
        R=np.einsum('ia,jb,abt->ijt',h,k,aa)
        check('tensor',model.correction(3,4),R[3,4])
        Z=ub[:,None,:]+vb[None,:,:]+R
        H=J.T@J+mu**2*np.eye(d)
        linear=Z@J-C.T@y
        eq=(np.sum(Z**2,axis=2)-np.sum(linear*np.linalg.solve(H,linear.reshape(-1,d).T).T.reshape(m,n,d),axis=2)
            -2.*((u@y)[:,None]+(v@y)[None,:])-(eps@y/rho)**2+pa[:,None]+pb[None,:])
        parts=arrays(model,ub,vb,J,mu,y,C,u,v,pa,pb,rho,eps)
        check('profile',dense_check(parts),eq)
        test=extras(m,n,[(i,j)for i in I for j in K])
        require(len(test)==len(set(test)) and all(p not in set((i,j)for i in I for j in K)for p in test),'independent indices')
        T=rng.normal(size=(8,l));U=rng.normal(size=(8,l))
        alpha,_=shrink(T,U)
        require(0.<=alpha<=1. and np.linalg.norm(T-alpha*U)<=np.linalg.norm(T)+1.e-12,'bounded fit')
        if acc is not None:
            val,_=metric(acc,parts)
            check('cuda',val,eq.ravel())
            require(np.array_equal(np.argsort(val),np.argsort(eq.ravel())),'mixed score ranks')
        pairs+=m*n
    require(len(ranks)==16,'rank coverage')
    return dict(cases=cases,pairs=pairs,ranks=len(ranks),errors=dict(worst))

def run_cuda(dest):
    from gpu_runtime import Receipt
    from gpu_score import Scalar
    from gpu_bundle import Accelerator,DeviceSearch
    from search_cost import Meter
    from half_pair import Plane
    from image_dg import point
    from gpu_joint import lock_host
    require(os.environ.get('DG_GUARDED')=='1','guard required')
    rc=Receipt(dest);acc=Accelerator(rc,graph=True);scalar=Scalar(rc)
    lock=lock_host()
    results=algebra(acc)
    meter=Meter(dict(calls=200000,gradients=100,wall_cap=1800,cpu_cap=1800))
    L=DeviceSearch(acc,meter)
    file=DATA/'DG32/subset.json'
    trials=[]
    for index,(name,v) in enumerate(list(read(file).items())[:4]):
        check=scalar(v)
        require(abs(check['delta'])<1.e-10,'fixture F')
        z,g=point(v)
        P=Plane(L,z)
        a=P.sides(False,'ray',28,7,index,'joint',.7,.35)
        b=P.sides(True,'full',28,7,index,'joint',.7,.35)
        model=measured(P,a,b,'mixed')
        require(model is not None,'mixed interaction control')
        pa=a.distance*P.tau**2;pb=b.distance*P.tau**2
        meter.algebra('pairs',len(a.ids)*len(b.ids))
        terms=arrays(model,a.residual,b.residual,P.J,P.mu,P.origin['y'],P.C,a.slack,b.slack,pa,pb,P.rho,P.slack)
        val,log=metric(acc,terms)
        delta=np.max(abs(val-dense_check(terms).ravel()))
        require(delta<1.e-10,'device assignment')
        gap=[]
        for u in np.argsort(val)[:40]:
            i,j=divmod(int(u),len(b.ids))
            r=a.residual[i]+b.residual[j]+model.correction(i,j)
            t=P.step(r,a.slack[i]+b.slack[j])
            gap.append(float(t['value']+pa[i]+pb[j]-val[u]))
        require(min(gap)>-5.e-10,'negative bound gap')
        trials.append(dict(source=name,pairs=len(val),difference=delta,checked=len(gap),min_gap=min(gap),
                      report=model.report,device=log))
    rc.sync()
    charge=meter.export()
    cuda=acc.export()
    require(cuda['rays']==charge['spent']['rays'] and cuda['derivative_rays']==charge['spent']['derivative_rays'],'ray count')
    record=dict(source=digest(file),algebra=results,controls=trials,cuda=cuda,cost=charge,paraxial=lock,
        script=digest(__file__),training=digest(ROOT/'cross_fit.py'),kernel=digest(ROOT/'gpu_cross.cu'))
    save(dest/'interaction.json',record)
    print('mixed control',results,[t['pairs']for t in trials])

def publish(path,dest):
    from gpu_post import compact
    rc=compact(path,dest)
    v=read(path/'interaction.json')
    require(v['source']==digest(DATA/'DG32/subset.json') and v['script']==digest(__file__) and
        v['training']==digest(ROOT/'cross_fit.py') and v['kernel']==digest(ROOT/'gpu_cross.cu'),'files')
    require(rc['uuid']==v['cuda']['device'] and len(v['controls'])==4 and v['algebra']['ranks']==16,'device')
    n=sum(t['pairs']for t in v['controls'])+v['algebra']['pairs']
    require(v['cuda']['counts']['mixed_pairs']['designs']==n,'material pair count')
    save(dest/'interaction.json',v)
    print(n,v['algebra']['errors'],max(t['difference']for t in v['controls']))

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--synthetic',action='store_true')
    p.add_argument('--publish',type=Path)
    q=p.parse_args()
    if q.synthetic:
        a=algebra()
        print(a)
        save(q.folder/'algebra.json',a)
    elif q.publish:publish(q.folder,q.publish)
    else:run_cuda(q.folder)

