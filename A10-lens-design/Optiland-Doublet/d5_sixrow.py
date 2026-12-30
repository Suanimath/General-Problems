"""Reconstruct an air-spaced lens at prescribed air shape (c3/c2, g*c2)
and *all six* elements of the F,d,C paraxial sensor row. The only nonlinear
closure is h*c1=J. Two 3-by-3 linear systems give a scalar quadratic.

The chart is a proposal mechanism. Singular systems and near-multiple
roots require a different chart, not a conclusion about feasibility.
"""
from d5_airbend import *
def shape0(x):
    x=np.atleast_2d(x)
    f=x[:,8]+100.
    return np.column_stack([x[:,2]/x[:,1],x[:,4]*x[:,1]*.1])
def measures(x,L):
    T,R,W=spectral_matrices(x,L)
    R[:,1]=[0.,1.]
    return R
def invcols(A,B):
    # Cramer's rule with row subtraction of d from F and C. B is N,3,2.
    i,j,k=A.transpose(1,0,2)
    a=np.cross(j,k);b=np.cross(k,i);c=np.cross(i,j)
    den=(a*i).sum(1)
    vec=np.stack((a,b,c),axis=2)
    scale=np.sqrt(np.sum(A*A,2).prod(1))
    return vec@B/den[:,None,None],den/scale
def linear(nom,L,ratio):
    # Unknowns z, B*c2, (m+z)*k*c2; c2, h=t1*c2, J=h*c1.
    N,M=L[:,0,:],L[:,1,:];m=M[:,1:2]
    xi=N-1.;q=(M-1.)/(m-1.);dt=(M-m)/((m-1.)*M)
    la,Gc=ratio.T[:,:,None]
    a=1.+Gc*xi;d=1.-(M-1.)*la*Gc;e=xi-(M-1.)*la*a
    O,I=nom[:,:,0],nom[:,:,1]
    A=np.stack((-q*a,e,-dt*e),2)
    B=np.stack((O+a*(M-m)/(m-1.),xi*I),2)
    # Differencing changes conditioning only.
    A[:,::2]-=A[:,1:2];B[:,::2]-=B[:,1:2]
    Z,det1=invcols(A,B)
    V=(-Gc*q)[:,:,None]*Z[:,0:1]+d[:,:,None]*(Z[:,1:2]-dt[:,:,None]*Z[:,2:3])
    V[:,:,0]-=Gc*(M-m)/(m-1.)
    # I C - O*h/N - (N-1)*I*J/N = S. S is affine in c1.
    BB=np.stack((I,-O/N,-xi*I/N),axis=2)
    BB[:,::2]-=BB[:,1:2];V[:,::2]-=V[:,1:2]
    X,det2=invcols(BB,V)
    return np.concatenate((Z,X),axis=1),det1,det2
def quadratic(A,B,C):
    disc=B*B-4.*A*C
    d=-.5*(B+np.copysign(np.sqrt(np.maximum(0.,disc)),B))
    x1=d/A;x2=C/d
    check=np.isfinite(disc)&(disc>=0.)
    rr=np.column_stack([x1,x2])
    i,j=np.where(check[:,None]&np.isfinite(rr))
    return i,rr[i,j],j,disc
def inverse6(nom,L,ratio):
    nom=np.broadcast_to(nom,(len(L),3,2))
    assert nom.shape==(len(L),3,2) and ratio.shape==(len(L),2)
    with np.errstate(all='ignore'):
        W,d1,d2=linear(nom,L,ratio)
        h,j=W[:,4],W[:,5]
        i,c,which,disc=quadratic(h[:,1],h[:,0]-j[:,1],-j[:,0])
        z,b,t,C,H,J=(W[i,:,0]+c[:,None]*W[i,:,1]).T
        la,Gc=ratio[i].T
        n,m=L[i,:,1].T
        g=Gc/C;r=H/(C*n);k=t/((m+z)*C)
        A=b/C+k*z;c4=-(1.+z)/(A*(m-1.))
        X=np.column_stack([r,g,k,z,A,c,C,la*C,c4,J-H*c])
        ok=np.isfinite(X).all(1)&np.isfinite(c)
    return i[ok],X[ok],which[ok],np.column_stack([d1,d2,disc])
def test(tag='d5_sixrow',n='22000',seed='3126'):
    st=time.monotonic()
    x,I,_,_=pools()
    j=np.flatnonzero((abs(x[:,1])>.12)&(abs(x[:,2])>.12))
    j=np.random.default_rng(int(seed)).choice(j,min(int(n),len(j)),replace=False)
    src,idx,s=load('d5_bestApex')
    X=np.vstack([src,x[j]]);I=np.vstack([idx,I[j]])
    L=G[I];ratio=shape0(X);nom=measures(X,L)
    rows,y,br,diag=inverse6(nom,L,ratio)
    f=X[:,8]+100.
    A=recover(y,I[rows],f[rows])
    err=np.max(abs(A[:,:6]-X[rows,:6])/(1.+abs(X[rows,:6])),1)
    best=np.full(len(X),np.inf);np.minimum.at(best,rows,err)
    good=viable(y,I[rows],f[rows])
    mat=measures(A[good],L[rows[good]])
    resid=np.max(abs(mat-nom[rows[good]]),axis=(1,2))
    alt=good&(err>1.e-4)
    y0=y[rows==0]
    v0=err[rows==0]
    print('anchor',nom[0],ratio[0],diag[0],y0,v0,flush=True)
    z=[0.,.5,.95,.99,.999,1.]
    print('seeds',len(X),'rows',len(A),'valid',sum(good),'alt',sum(alt),'lost',sum(~np.isfinite(best)),flush=True)
    print('inverse',np.quantile(best[np.isfinite(best)],z),'physical replay',np.quantile(resid,z),flush=True)
    assert np.min(v0)<1.e-6 and np.quantile(best,.99)<1.e-6
    rec=dict(size=len(X),seed=int(seed),roots=len(A),viable=int(sum(good)),other=int(sum(alt)),
           ref=dict(nominal=nom[0].tolist(),air=ratio[0].tolist(),det=diag[0].tolist(),
                    answers=y0.tolist(),error=v0.tolist()),
           diagnostics=['scaled determinant R','scaled determinant S','discriminant'],
           unseen=int(sum(~np.isfinite(best))),fractions=z,stalled=int(sum(best>1.e-7)),
           inverse=np.quantile(best[np.isfinite(best)],z).tolist(),replay=np.quantile(resid,z).tolist(),
           elapsed=time.monotonic()-st)
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
    # Retain only physically reasonable siblings with small residuals, and
    # their reference partners, for an equal-cost real-ray comparison.
    ok=good.copy();ok[good]=resid<2.e-8
    it=ok&alt&(best[rows]<1.e-6)
    np.savez_compressed('runs/'+tag+'.npz',z=A[it],ref=X[rows[it]],I=I[rows[it]],
                        row=rows[it],source=np.r_[-1,j][rows[it]],root=br[it],true_err=err[it])
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
