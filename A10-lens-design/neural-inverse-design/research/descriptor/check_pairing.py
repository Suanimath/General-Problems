"""LD01f. Exhaustive checks on finite Cartesian products and convex QPs."""
from pairing import *
from base_dg import *
import quadprog

def one(i):
    rng=np.random.default_rng([26122603,i])
    m,n,features,p,ineq=(int(x) for x in rng.integers([3,2,6,3,1],[14,15,65,12,9]))
    A,B=[rng.normal(size=(l,features))for l in (m,n)]
    if i%3==0:A[1]=A[2]
    if i%5==0:B[1]=B[0]
    J=rng.normal(size=(features,p));mu=.003 if i%2 else .2
    if i%5==1:J[:,0]=J[:,-1]
    C=rng.normal(size=(ineq,p));a,b=[rng.uniform(.04,.4,size=(l,ineq)) for l in (m,n)]
    q=rng.exponential(.15,size=ineq)
    U,V,pa,pb=profile(A,B,J,mu,q,C,a,b)
    D=np.sum((U[:,None]+V[None])**2,axis=-1)+pa[:,None]+pb[None]
    x,y=np.indices(D.shape)
    aa=U.shape[1];k=int(rng.integers(1,m*n+1))
    idx=np.lexsort((y.ravel(),x.ravel(),D.ravel()))[:k]
    near,u,v,counts=nearest(U,V,k,pa,pb,rank=2+i%6,block=2)
    err=np.max(abs(near-D.ravel()[idx]))
    require(err<1.e-10,'nearest versus exhaustive')
    same=bool(np.array_equal(u*n+v,idx))
    if not same:require(np.allclose(D[u,v],D.ravel()[idx],atol=1.e-10,rtol=0.),'tie identities')
    d=A[:,None]+B[None];H=J.T@J+mu**2*np.eye(p)
    bad=[];gap=[]
    for j,l in zip(x.ravel(),y.ravel()):
        h=a[j]+b[l];r=d[j,l];s=-J.T@r
        w=quadprog.solve_qp(H,s,C.T,-h)[0]
        truth=np.linalg.norm(r+J@w)**2+mu**2*(w@w)
        bad.append(D[j,l]-truth)
        z=np.linalg.lstsq(np.vstack([J,mu*np.eye(p)]),np.r_[-r,np.zeros(p)],rcond=None)[0]
        if j==0 and l==0:
            left,right,*_=profile(A[:1],B[:1],J,mu)
            gap.append(abs(np.sum((left[0]+right[0])**2)-(np.linalg.norm(r+J@z)**2+mu**2*(z@z))))
    require(max(bad)<1.e-8 and max(gap)<1.e-9,'projected QP')
    return dict(i=i,price_bound_excess=max(bad),unconstrained_error=max(gap),cost=counts,top_error=err,indices=same)
def main():
    root=DATA/'LD01f';guard=Guard(root)
    a=[]
    for i in range(64):
        a.append(one(i));guard.tick(i+1,64)
    print(sum(x['cost']['full'] for x in a),*[max(x[k] for x in a)for k in
             ['price_bound_excess','unconstrained_error','top_error']],sum(x['indices']for x in a))
    save(root/'exact.json',a)
if __name__=='__main__':main()

