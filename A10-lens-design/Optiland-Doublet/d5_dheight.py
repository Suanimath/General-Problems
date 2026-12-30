"""Switch to physical rear height when |z| is not small. The
singular coefficient (1+z)^2(m^2+z) is evaluated in factored form.
Retain k for small |z|. Conversion is used only with A>0.
"""
from d5_fulld import *
def altprofile(L,geom,C,f,goal):
    M=core0(L,geom);m=L[:,1,1];B,b,Z,v,S,Q,D,E=M
    z=Z*C;x=(m+z)*(m*m+z)/(m*m*(m-1.)**2)
    J=(m+z)*x;K=m*(1.+z)*x
    R=(1.+z)**2*(m*m+z)/(m-1.)**2
    s0=S*C**3-B*z**3/m**2;c0=Q*C**2-K/z-B*z*z*v/m**2
    R0=R/z**2
    R1=-2.*v*K/z**2-B*z*v*v/m**2
    R2=v*v*J/z**2
    F,U,_,_=plane(L,geom);U[:,:,1]-=1.
    eps=colors@F;lat=colors@U
    u=C*(m+z)/z;e=eps[:,:,2]*u[:,None];l=lat[:,:,2]*(f*u/C)[:,None]
    z0=np.zeros(len(B))
    a0=np.column_stack([z0,z0,-R0-.5*(1.+z)/m,-R0,z0,z0,z0,z0])*coef
    a1=np.column_stack([-s0/(2.*f*f),-c0/(2.*f),-.5*C*(D+E)-R1,-C*E-R1,
          eps[:,:,0]+eps[:,:,1]*C[:,None]-e*B[:,None],
          (lat[:,:,0]+lat[:,:,1]*C[:,None])*(f/C)[:,None]-l*B[:,None]])*coef-goal
    a2=np.column_stack([-J/(2.*f*f),-v*J/(2.*f*z),-R2,-R2,e,l])*coef
    return np.stack([a0,a1,a2],axis=2)
def switch(L,geom,C,f,goal,cut=.28):
    Y,B,z=profile(L,geom,C,f,goal)
    use=abs(z)>=cut
    target=np.broadcast_to(goal,(len(L),8))
    Y[use]=altprofile(L[use],geom[use],C[use],f,target[use])
    return Y,B,z,use,np.where(use,0.,B),np.where(use,1.,z)
def stationary(L,g,C,f,goal,low=.45,high=4.,kmax=9.,restrict=True,allroots=False):
    U,B,z,use,base,vel=switch(L,g,C,f,goal)
    pol,_=polyco(U,base,vel)
    l,h=bounds(L,g,C,f,B,z,low,high,kmax,restrict)
    good=np.flatnonzero(l<h)
    if not len(good):return good,np.array([]),np.array([]),np.array([]),np.array([])
    ix,j,p=proots(pol[good],0.,max(kmax,high))
    ix=good[ix]
    k=np.where(use[ix],(p-B[ix])/np.where(use[ix],z[ix],1.),p)
    take=(k>l[ix])&(k<h[ix])
    key=np.r_[ix[take],good,good];ks=np.r_[k[take],l[good],h[good]]
    typ=np.r_[np.zeros(sum(take),int),np.ones(len(good),int),np.full(len(good),2)]
    x=np.where(use[key],B[key]+z[key]*ks,ks)
    val=np.sum(objective(U[key],base[key],vel[key],x)**2,axis=1)
    order=np.lexsort((val,key))
    keep=order if allroots else order[np.r_[True,np.diff(key[order])!=0]]
    return key[keep],ks[keep],val[keep],typ[keep],np.bincount(ix[take],minlength=len(L))[key[keep]]
def comparison(L,g,C,k,f,goal):
    U,B,z,use,base,vel=switch(L,g,C,f,goal)
    coord=np.where(use,B+k*z,k)
    deriv=np.where(use,z,1.)
    p,_=polyco(U,base,vel)
    der=pve(p,coord)*deriv/(base+vel*coord)**3
    gg=np.sum(objective(U,base,vel,coord+1.e-22j*deriv)**2,1).imag/1.e-22
    v=objective(U,base,vel,coord)
    return der,gg,v,use

