"""A purely rational inverse for both rows F,C at the d Gaussian image.
No square roots, no root enumeration. The power guard is only for starts.
NOTATION u = outgoing momentum in air and x in lens 1, EFL = 1.
"""
from d5_ringscan import *
import d5_sixrow as six
def tables(L,target):
    # theta=(u,Y=(n-1)*c2*t, X=xY, d=(m-1)*c3*(m+z)*k)
    # line: d = c0+c1*u+c2*Y+c3*X
    N,M=L[:,0,::2],L[:,1,::2]
    n,m=L[:,0,1:2],L[:,1,1:2]
    O,I=np.broadcast_to(target,(len(L),3,2))[:,::2,:].transpose((2,0,1))
    alpha=(N-1.)/(n-1.)
    beta=(N-n)/(N*(n-1.))
    r=(M-1.)/(m-1.)
    g=(m-M)/(m-1.)
    a=1.+beta
    coeff=np.stack([g-O,(N-n)/(n-1.)+g+alpha*(I-1.),
        -a*O,alpha*I*beta],2)*(M/(g*r))[:,:,None]
    # H = (I-1) + ((1+beta)*I-1)*x*t - O*(n/N)*t
    height=np.stack([I-1.,(I-1.)+I*beta,-O*n/N],2)*(M/g)[:,:,None]
    return coeff,height,r,M
def solve_first(A,x,u):
    B=A[:,0]-A[:,1];P=B[:,0]+B[:,1]*u
    Q=B[:,2]+B[:,3]*x
    y=-P/Q
    xy=x*y
    th=np.column_stack([np.ones_like(u),u,y,xy])
    delta=np.sum(A[:,0]*th,1)
    return np.column_stack([u,y,xy,delta])
def pair_system(A,targets,b0,b1,cols):
    # Fix two coordinates or linear combinations. The remaining variables
    # are obtained by a 2 by 2 linear solve.
    J=np.concatenate([A[:,:,1:],-np.ones((len(A),2,1))],axis=2)
    given=np.stack([b0,b1],axis=-1)
    j,k=cols;a,b=sorted(set(range(4))-set(cols))
    right=-A[:,:,0]-J[:,:,j]*b0[:,None]-J[:,:,k]*b1[:,None]
    c,d=J[:,:,a],J[:,:,b]
    det=c[:,0]*d[:,1]-c[:,1]*d[:,0]
    rows=np.empty((len(A),4))
    rows[:,j]=b0;rows[:,k]=b1
    rows[:,a]=(right[:,0]*d[:,1]-right[:,1]*d[:,0])/det
    rows[:,b]=(c[:,0]*right[:,1]-c[:,1]*right[:,0])/det
    return rows
def complete(L,B,r,M,th):
    n,m=L[:,:,1].T
    u,y,w,delta=th.T
    x=w/y
    phi2=u-x-w
    t=y/phi2
    c1=-x/(n-1.);c2=phi2/(n-1.)
    H=B[:,:,0]+t[:,None]*(B[:,:,1]*x[:,None]+B[:,:,2])
    # H=[M*(1+u)-r*delta]*gap + ell, ell=(m+z)*k
    F=M*(1.+u[:,None])-r*delta[:,None]
    slope=(M[:,0]-M[:,1])*(1.+u-delta/(m-1.))
    gap=(H[:,0]-H[:,1])/slope
    ell=H[:,0]-F[:,0]*gap
    c=delta/ell
    B0=1.+t*x+gap*u
    z=u-c*B0;k=ell/(m+z)
    A=B0+z*k
    c3=c/(m-1.);c4=-(1.+z)/((m-1.)*A)
    return np.column_stack([t,gap,k,z,A,c1,c2,c3,c4,B0])
def physical(x,L):
    z=np.atleast_2d(x);f=z[:,8]+100.
    n,m=L[:,:,1].T
    t=z[:,3]*10./(f*n);k=z[:,5]*10./(f*m)
    c1,c2,c3=(z[:,:3]*(.01*f)[:,None]).T
    p=-(n-1.)*c1
    y=(n-1.)*c2*t
    data=spectral_matrices(x,L)[0];u,q=data[:,:2].T
    d=(m-1.)*c3*(m+q)*k
    return np.column_stack([p,u,y,p*y,d])
def verification(tag='d5_linearRows',num='16000'):
    x,I=archived(int(num));L=G[I]
    truth=physical(x,L);f=x[:,8]+100.
    source=spectral_matrices(x,L)[1];target=source.copy();target[:,1]=[0.,1.]
    A,H,r,M=tables(L,target)
    p,u,y,w,d=truth.T;th=truth[:,1:]
    err=(A@np.column_stack([np.ones_like(u),u,y,w])[:,:,None])[:,:,0]-d[:,None]
    err=np.max(abs(err),1)/(1.+abs(d))
    print('d identities',np.quantile(err,[.5,.99,1.]),'base',truth[0],flush=True)
    assert np.quantile(err,.99)<1.e-7 and err[0]<1.e-8
    best=np.full(len(L),np.inf);rows=[]
    qtl=[.5,.9,.99,.999,1.]
    for j,k in [(-1,0),(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]:
        with np.errstate(all='ignore'):
            t=solve_first(A,p,u) if j==-1 else pair_system(A,target,th[:,j],th[:,k],(j,k))
            Y=complete(L,H,r,M,t)
            X=recover(Y,I,f)
            res=np.max(abs(spectral_matrices(X,L)[1]-target),axis=(1,2))
            e=np.max(abs(X[:,:6]-x[:,:6])/(1.+abs(x[:,:6])),axis=1)
            e=np.nan_to_num(e,nan=1.e20,posinf=1.e20)
        best=np.minimum(best,e)
        print(j,k,np.quantile(e,qtl),np.quantile(res,.99),e[0],flush=True)
        rows.append(dict(fixed=[j,k],errors=np.quantile(e,qtl).tolist(),across=int(sum(e<1.e-6)),
                      ref=float(e[0]),response99=float(np.quantile(res,.99))))
        assert e[0]<1.e-6
    print('union',np.quantile(best,qtl),sum(best<1.e-6),flush=True)
    assert np.quantile(best,.99)<1.e-5
    desc=dict(n=len(L),seed=338751,anchor=truth[0].tolist(),methods=rows,union=int(sum(best<1.e-6)),
       errors=np.quantile(best,qtl).tolist(),identity=np.quantile(err,qtl).tolist())
    Path('runs/'+tag+'.json').write_text(json.dumps(desc,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
