"""Tangent-space test of a diagnostic stop displacement for a thick doublet.

Only the front plane tangent at the first vertex and the actual spherical
surface are legal endpoints of the front interpolant. This module creates
no submission. Distances in mm, transverse momentum n*sin(theta).
"""
from r2_extended import extend
extend()
from base import G,names,unique,load,V
from pathlib import Path
from audit import System,pupil,score
import numpy as np,json,sys,time
from scipy.optimize import minimize,nnls
from scipy.spatial import ConvexHull
from functools import lru_cache

angles=np.array([0.,1.5,3.])
P=Path('runs')
C=np.array([[0.,-8.,0.],[80.,0.,-80.],[675.,-2250.,1575.]])
inv=np.linalg.inv(C)
SLOTS=('c1','c2','c3','t1','gap','t2','f','n1_d','delta1','partial1','n2_d','delta2','partial2','d0','sphere')
def para(z,L):
    """Power and first column up to but excluding the rear refraction."""
    a,c=1.,0.
    n,m=L[:,1];f=100.+z[6]
    for k,(ni,no) in enumerate(((1.,n),(n,1.),(1.,m))):
        c=c-(no-ni)*.01*z[k]*a
        a=a+10.*z[k+3]*c/no
    rear=(c+1./f)/((1.-m)*a)
    return a,c,rear,a*f
def setup(key):
    z,idx,mode=load(key)
    assert mode in (10,0)
    return np.r_[z[:6],z[8],np.zeros(7),float(mode==0)],G[idx].copy(),z[6]*.1,idx

def vdot(x,y):return np.sum(x*y,axis=-1)
def multiply(t,x):return t[...,None]*x
def sag(c,r2):return c*r2/(1.+np.sqrt(1.-c*c*r2))
def grid(n,m):
    p,w=pupil(n,m)
    return p.T[None,None]*6.25,w/w.sum()
def lens(z,G0):
    L=G0+z[7:13].reshape(2,3)@inv.T
    a,u,c,b=para(z,L)
    return L,np.r_[z[:3]*.01,c],np.r_[10.*z[3:6],b]


def flatten(Y,w):
    # One common centroid for the three equally weighted colours at each field.
    mean=np.einsum('fkni,n->fi',Y,w)/3.
    raw=Y-mean[:,None,None,:]
    return (raw*np.sqrt(w)[None,None,:,None]/.060).ravel(),mean
def residual(z,G0,n=16,m=64,defocus=None,extra=False):
    L,cv,t=lens(z,G0)
    q,w=grid(n,m);ang=np.deg2rad(angles)
    p=np.stack([np.zeros(3),np.sin(ang)],-1)[:,None,None,:]
    H=z[13]-z[14]*sag(cv[0],vdot(q,q))
    X=q+multiply(H,np.stack([np.zeros(3),np.tan(ang)],-1)[:,None,None,:])
    idx=[1.,L[0,None,:,None],1.,L[1,None,:,None],1.]
    rad=[];air=[];prev=0.
    for k,c in enumerate(cv):
        u,v=idx[k:k+2]
        W=np.sqrt(u*u-vdot(p,p))
        h=W-c*vdot(X,p);rho=vdot(X,X)
        gamma=np.sqrt(h*h-c*c*rho*u*u)
        chi=(v*v-u*u)/(gamma+np.sqrt(gamma*gamma+v*v-u*u))
        l=c*rho/(h+gamma);Z=l*W
        X=X+multiply(l,p)
        p=p-multiply(c*chi,X)
        slope=p/(W+chi*(1.-c*Z))[...,None]
        if extra:
            rad.append(float(np.sqrt(vdot(X,X).real.max())))
            if k:air.append(float((prev+Z).real.min()))
        prev=t[k]-Z
        X=X+multiply(prev,slope)
    A,Y=flatten(X,w);B,U=flatten(slope,w)
    if defocus is None:defocus=-(A@B)/(B@B)
    R=A+defocus*B
    if not extra:return R
    Y+=U*defocus
    image=X+defocus*slope
    return R,image,Y,defocus,rad,air
def partial(z,G0,n,m):
    y=np.eye(len(z))
    return np.array([residual(z+1.e-22j*w,G0,n,m).imag*1.e22 for w in y]).T


def observed(key,n,m,d):
    rec=json.loads(Path('models/'+key+'.report.json').read_bytes())
    q=rec['prescription'];assert q['surfaces'][0]['radius_mm'] is None and q['stop_surface']==0
    q['surfaces'][0]['thickness_after_mm']=d
    s=System(rec)
    out=[s.field(a,n,m)for a in angles]
    return score(out),out

def compare(key='r3limit',dst='d4exterior'):
    z0,L,df,i=setup(key)
    observations=[]
    for n,m in ((16,64),(32,128)):
        for d in (0.,.001,.01,.1,1.):
            z=z0.copy();z[13]=d
            R,Y,X,df0,rad,gap=residual(z,L,n,m,df,True)
            U,_,_,df1,_,_=residual(z,L,n,m,None,True)
            value,rows=observed(key,n,m,d)
            assert abs(value-R@R)<2.e-12
            print(n,m,d,'S',value,'retuned',U@U,'error',value-R@R,flush=True)
            observations.append(dict(n=n,m=m,d0=d,fixed=float(R@R),common=float(U@U),xyz_grid=float(value),
                    center_mm=X.tolist(),radii=rad,min_z=gap,df=float(df1),rows=rows))
    y=z0.copy();y[-1]=1.
    r_s= residual(y,L,16,64,df)
    ro= residual(y,L,16,64)
    j=np.eye(len(y))[-2]
    r0=residual(z0,L)
    value=2.*r0@(residual(z0+1.e-22j*j,L).imag*1.e22)
    dr0=residual(z0+1.e-22j*j,L,defocus=df).imag*1.e22
    fixed=2.*residual(z0,L,defocus=df)@dr0
    report=dict(key=key,note='The virtual displacements are diagnostic only and must not be exported.',
        fixed_derivative=float(fixed),common_derivative=float(value),sphere_fixed=float(r_s@r_s),
        sphere_common=float(ro@ro),cases=observations)
    print('slope',fixed,value,'sphere',r_s@r_s,ro@ro,flush=True)
    P.joinpath(dst+'.json').write_text(json.dumps(report,indent=1)+'\n')


def tangent(J,v,L,free=6,mobile=()):
    # Free shape directions, a *decrease* of focal length at the upper
    # boundary and the conic hull of vertex differences for each glass.
    H=ConvexHull(G[unique]@C.T)
    vertices=G[unique[H.vertices]]
    span=np.eye(13)
    rays=[-span[6]]
    origin=L@C.T
    for k in mobile:
        q=np.zeros((len(vertices),13))
        q[:,7+3*k:10+3*k]=vertices@C.T-origin[k]
        rays.extend(q)
    D=np.asarray(rays).T
    # Orthonormal compression including the target avoids normal equations.
    T=np.linalg.qr(np.column_stack([J,v]),mode='r')
    X,b=T[:,:13],T[:,-1]
    U=X[:,:free]
    Z=np.eye(len(T))-U@np.linalg.pinv(U)
    W=Z@X@D
    scale=np.linalg.norm(W,axis=0);keep=np.flatnonzero(scale>1.e-14)
    y,e=nnls(W[:,keep]/scale[keep],Z@b,maxiter=3000)
    d=D[:,keep]@(y/scale[keep])
    d[:free]=np.linalg.lstsq(U,b-X@d,rcond=None)[0]
    err=b-X@d
    slopes=H.equations[:,:3]
    bounds=-(origin@slopes.T+H.equations[:,3])
    drift=d[7:].reshape(2,3)@slopes.T
    front=drift>2.e-12
    reach=1000. if not front.any() else float(max(0.,np.min(bounds[front]/drift[front])))
    cert=dict(dual=float(max(0.,(W.T@err).max())),free=float(np.linalg.norm(U.T@err,np.inf)),
              orthogonality=float(abs((X@d)@err)),ray_count=int((y>0).sum()),
              tangent_max=float(drift[bounds<1.e-10].max(initial=0.)),hull_step=min(reach,1000.))
    return d,cert

def project(key='r3limit',dst='d4project'):
    z,L,df,ids=setup(key)
    R,X,b,focus,_,_=residual(z,L,extra=True)
    J=partial(z,L,16,64);v=J[:,13]
    ev=np.eye(len(z))[-2]
    _,u,cent,_,_,_=residual(z+1.e-22j*ev,L,extra=True)
    ux=u.imag*1.e22;uc=cent.imag*1.e22
    q,w=grid(16,64)

    shift=np.einsum('fkni,n->fki',ux,w)
    centroid=uc[:,None,None,:]
    inter=shift[:,:,None,:]-centroid
    intra=ux-shift[:,:,None,:]
    def magnitude(x):return np.sum((x*x*w[None,None,:,None]).sum((1,2,3))/.060**2)
    energy=dict(mean=float(np.sum(uc**2)*3/.060**2),lateral=float(np.sum(inter**2)/.060**2),
        aberration=float(magnitude(intra)),total=float(magnitude(ux)))
    assert abs(sum(list(energy.values())[:-1])-energy['total'])<1.e-10
    B=R.reshape(3,3,-1,2);scale=np.sqrt(w)[None,None,:,None]/.060
    field=2.*(B*(v.reshape(B.shape))).sum(axis=(1,2,3))
    loss={"lateral":float(2.*np.sum(B*inter*scale)),"intracolor":float(2.*np.sum(B*intra*scale))}
    slope=float(2.*R@v)
    assert abs(sum(loss.values())-slope)<1.e-12
    data=dict(reference=key,mode='common sensor eliminated',score=float(R@R),focus_shift=focus,
          velocity2=energy,score_d_per_mm=slope,field_d_per_mm=field.tolist(),mode_d_per_mm=loss,
          centre_d_per_mm=uc.tolist(),chief_d_per_mm=ux[:,1,0].tolist(),grad=(2.*R@J).tolist(),
          source=['fixed real glass','catalogue hull continuation has no qualification standing'],responses={})
    y=z.copy()
    print('derivative',slope,'per field',field,'component',loss,flush=True)
    labels=('shape','first','second','both')
    for name,which in zip(labels,[(),(0,),(1,),(0,1)]):
        dx,check=tangent(J[:,:13],v,L,mobile=which)
        w0=J[:,:13]@dx
        lossrate=2.*R@w0
        y=np.r_[dx,0.,0.]
        prediction=[]
        for t in [1.e-4,.001,.01,.1]:
            u=z+t*y;Y=residual(u,L)
            prediction.append(dict(step=t,score=float(Y@Y),change=float((Y-R)@(Y+R)),mismatch=float(np.linalg.norm(Y-R-v*t))))
        err=np.linalg.norm(v-w0)/np.linalg.norm(v)
        print('tangent',name,1.-err*err,lossrate,check['hull_step'],check['dual'],flush=True)

        data['responses'][name]=dict(velocity=dx.tolist(),quality=check,energy_ratio=float(1.-err**2),
              score_rate=float(lossrate),rate_ratio=float(lossrate/slope),prediction=prediction)
    print('spectrum',np.round(2.*R@J,10),'energy',energy,flush=True)
    np.savez(P/(dst+'.npz'),J=J,R=R,z=z,ids=ids,L=L)
    P.joinpath(dst+'.json').write_text(json.dumps(data,indent=1)+'\n')

