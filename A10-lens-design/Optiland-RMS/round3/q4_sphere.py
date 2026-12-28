"""All four rear choices with fixed front, using lower bounds from two sphere multipliers."""
from q4_bound import *
import itertools

def bounds3(s,dl,idx,order,rm,rz,rms):
    if not len(idx):return idx
    X=np.column_stack([dl[i,idx[:,p]]for p,i in enumerate(order)])
    take=(X*X).sum(1)<=rm*rm+1.e-10
    idx=idx[take];X=np.c_[X[take],np.ones(sum(take))]
    for alpha,beta,Q in dual_packets(s,order,settings):
        val=((X@Q)*X).sum(1)-alpha*rm**2-beta*rz**2
        take=val<=rms**2+1.e-9
        if not take.all():idx=idx[take];X=X[take]
    return idx

def search(a,s,rm,rz,rms,cat=catalogue):
    I=a['i'];X=a['x'];dl=h[cat][None,:,:]-X[25:].reshape(6,1,3)
    dl[np.linalg.norm(dl,axis=2)<1e-10]=0.
    t=time.monotonic()
    n=len(cat);edges={};info={}
    for i,j in combinations(range(2,6),2):
        p,q,_=bounds2(s,dl,i,j,rm,rz,rms,settings)
        u=np.zeros((n,n),bool)
        u[p,q]=True;edges[i,j]=u;edges[j,i]=u.T
        info[str(i)+str(j)]=len(p)
    # Select the initial triple and its most economical edge.
    plans=[]
    for i,j,k,l in itertools.permutations(range(2,6)):
        if j<i:continue
        a1,b=np.where(edges[i,j])
        lower=np.minimum(edges[i,k].sum(1)[a1],edges[j,k].sum(1)[b])
        plans.append((int(lower.sum()),i,j,k,l))
    _,i,j,k,l=min(plans)
    p,q=np.where(edges[i,j]);nt,nb,nf=0,0,0
    vals=[];M=s['M'][:23]
    def consume(b):
        nonlocal nf
        nf+=len(b)
        key=np.asarray(b)[:,np.argsort([i,j,k,l])]
        Z=np.column_stack([dl[m,key[:,m-2]]for m in range(2,6)])
        Y=np.c_[np.zeros((len(Z),6)),Z,np.ones(len(Z))]
        p=((Y@s['Q'])*Y).sum(1)
        take=p<=rms*rms+1.e-9
        key,Y,p=key[take],Y[take],p[take]
        more=((Y[:,6:18]**2).sum(1)<=rm**2+1e-10)&(((Y@M.T)**2).sum(1)<=rz**2+1e-10)
        if np.any(more):vals.append((key[more],p[more]))
    for chunk in range(0,len(p),128):
        u=p[chunk:chunk+128];v=q[chunk:chunk+128]
        r,z=np.where(edges[i,k][u]&edges[j,k][v])
        temp=np.column_stack((u[r],v[r],z))
        nt+=len(temp)
        tri=bounds3(s,dl,temp,[i,j,k],rm,rz,rms)
        nb+=len(tri)
        for chunk2 in range(0,len(tri),96):
            tri0=tri[chunk2:chunk2+96]
            u1,u2,u3=tri0.T
            z,w=np.where(edges[i,l][u1]&edges[j,l][u2]&edges[k,l][u3])
            for start in range(0,len(z),20000):
                ix=slice(start,start+20000)
                consume(np.column_stack((tri0[z[ix]],w[ix])))
    if vals:
        keys,p=map(np.concatenate,zip(*vals))
        idx=p.argsort()
        keys,p=keys[idx],p[idx]
    else:keys=np.empty((0,4),int);p=np.empty(0)
    doc=dict(edges=info,order=[i,j,k,l],triples=nt,passed=nb,full=nf,leaves=len(keys),
             best=None if not len(p)else float(p[0]),seconds=time.monotonic()-t)
    return cat[keys],p,doc

def verify(a,s):
    I=a['i']
    near=[]
    for j in range(2,6):
        near.extend(catalogue[np.argsort(np.linalg.norm(h[catalogue]-h[I[j]],axis=1))[:5]])
    cat=np.unique(np.r_[near,I[2:]])
    K=np.array(list(itertools.product(cat,repeat=4)))
    Y=np.c_[np.zeros((len(K),6)),(h[K]-a['x'][31:].reshape(4,3)).reshape(-1,12),np.ones(len(K))]
    exact=((Y@s['Q'])*Y).sum(1)
    rm,rz,rms=.75,1.8,.1885
    mask=(exact<=rms**2+1e-9)&((Y[:,:18]**2).sum(1)<=rm**2+1.e-10)&(((Y@s['M'][:23].T)**2).sum(1)<=rz**2+1.e-10)
    K1,p,doc=search(a,s,rm,rz,rms,cat)
    assert set(map(tuple,K1))==set(map(tuple,K[mask]))
    assert np.allclose(p,np.sort(exact[mask]),rtol=1e-12,atol=1e-12)
    return [len(K),len(K1)]
def run(label='q4spheres',anchor='q4high',rm='1.25',rz='2.50',rms='.171',reg='0'):
    rm,rz,rms,reg=map(float,(rm,rz,rms,reg))
    a=dict(np.load('models/'+anchor+'.npz'))
    I=a['i'];x0=a['x'];results=[];docs=[]
    for n,extra in enumerate([(),(21,),(22,),(21,22)]):
        if any(j in a['act']for j in extra):continue
        s=setup(a,reg,extra)
        if s is None:continue
        check=verify(a,s)
        key,p,doc=search(a,s,rm,rz,rms)
        idx=np.tile(I,(len(key),1));idx[:,2:]=key
        delta=np.c_[np.zeros((len(key),6)),(h[key]-x0[31:].reshape(4,3)).reshape(-1,12),np.ones(len(key))]
        free_slack=(delta@s['slack'].T).min(1)
        positive=(delta@s['mu'].T).min(1)
        good=(free_slack>=-1.e-8)&(positive>=-1.e-8)
        X=np.tile(x0,(len(key),1))
        X[:,free]+=(delta@s['M'].T)/metric[free]
        X[:,25:]=h[idx].reshape(-1,18)
        drop=np.any(idx!=I,axis=1)
        best=np.flatnonzero(good&drop)
        rec=dict(extra=extra,check=check,survivors=len(best),gains=int(sum(p[best]<a['spot']@a['spot']-1e-9)),
                 candidate=(desc(idx[best[0]]) if len(best)else None),
                 candidate_value=(float(p[best[0]])if len(best)else None),**doc)
        print(n,rec)
        docs.append(rec)
        results.append((idx,X,p,free_slack,positive,np.full(len(X),n)))
    data={k:np.concatenate(v)for k,v in zip(('I','x','c','slack','mu','chart'),zip(*results))}
    doc=dict(anchor=anchor,source=sha('models/'+anchor+'.npz'),rm=rm,rz=rz,rms=rms,reg=reg,
             coordinate_labels=[2,3,4,5],reference=desc(I),multiplier_pairs=settings,results=docs)
    save('runs/'+label+'.json',doc)
    np.savez_compressed('models/'+label+'.npz',**data)
if __name__=='__main__':run(*sys.argv[1:])
