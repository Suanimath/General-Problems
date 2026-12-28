"""Fermat variation of the finite-aperture image for a fixed entrance plane.

Differentiate four phase-space coordinates, never the design, to compute every
shape and spectrum derivative. A separate direct derivative is used as a check.
The generators are scalars on incident lines and have physical length units
after multiplication by the corresponding perturbation.
"""
from pathlib import Path
import numpy as np,json,sys
from r3_pencil import data,para,report
from r3_skew import dot,scale,cross,pz
from r3_glass import pupil,load,G,unique,names
from audit import System

# Full physical dimensions used in the calculus, no automatic last-face change.
COLUMNS=['c0','c1','c2','c3','t','gap','u','B','n_F','n_d','n_C','m_F','m_d','m_C']


def inputs(angles=(0.,1.5,3.),rho=6.25):
    nodes=pupil()[0]
    q=nodes[:,:2]*rho
    a=np.deg2rad(np.array(angles))
    p=np.stack((a*0.,np.sin(a)),axis=-1)
    # Keep all azimuths and all wavelengths, even for the axial field.
    return q[None,None,:,:],p[:,None,None,:],nodes[:,2]


def action(c,t,g,q,p,extra=False):
    x=q
    n=[1.,g[0,None,:,None],1.,g[1,None,:,None],1.]
    powers=[];lengths=[];dist=[];surface=[]
    prev=0.
    ds=0.
    for j in range(4):
        u,v=n[j:j+2]
        w=pz(p,u)
        h=w-c[j]*dot(x,p)
        L=dot(x,x)
        gam=np.sqrt(h*h-c[j]*c[j]*L*u*u)
        K=(v*v-u*u)/(gam+np.sqrt(gam*gam+v*v-u*u))
        b=L/(h+gam)
        Y=x+scale(c[j]*b,p)
        sag=c[j]*b*w
        Nz=1.-c[j]*sag
        # Curvature generator: (w_in - w_out)*(d sag/d c)_fixed_hit_xy.
        # b*w = sag/c includes the regular planar limit.
        powers.append(-K*b*w)
        if j in (1,3):dist.append(u*(prev+sag)/w)
        ds=ds+(prev+sag)*u*u/w
        if extra:
            r2=dot(Y,Y)
            surface.extend([-K*Nz*(r2/100.)**k for k in (2,3,4)])
        p=p-scale(c[j]*K,Y)
        W=w+K*Nz
        lengths.append(W)
        prev=t[j]-sag
        x=Y+scale(prev/W,p)
    ds=ds+prev/W
    specs=[s*np.eye(3)[k,None,:,None]for s in dist for k in range(3)]
    return x,p,np.stack(np.broadcast_arrays(*powers,*lengths,*specs,*surface),axis=-1),ds


def wave(c,t,g,q,p,extra=False):
    # Complex directional steps on incident ray coordinates only.
    eps=1.e-22
    X,P,F,S=action(c,t,g,q,p,extra)
    dx=[];dp=[];df=[];ds=[]
    for a in np.eye(4):
        x,h,l,r=action(c,t,g,q+1j*eps*a[:2],p+1j*eps*a[2:],extra)
        dx.append(x.imag/eps);dp.append(h.imag/eps);df.append(l.imag/eps);ds.append(r.imag/eps)
    dx,dp,df,ds=[np.stack(z,axis=-1)for z in (dx,dp,df,ds)]
    jac=np.concatenate((dx,dp),axis=-2)
    omega=np.zeros((4,4));omega[:2,2:]=np.eye(2);omega[2:,:2]=-np.eye(2)
    # Variation at fixed incoming coordinates: J (-Psi_p,Psi_q).
    response=jac@(-omega)@df.swapaxes(-1,-2)
    return X,P,F,S,jac,response,ds,omega


def center(x,w):
    return x-np.einsum('r,akri...->ai...',w/w.sum()/3.,x)[:,None,None,...]


def weighted(x,w):
    return (x*np.sqrt(w/w.sum()/(x.shape[0]*3.))[(None,None,slice(None))+(None,)*(x.ndim-3)]).reshape((-1,)+x.shape[4:])


def D_f(c,t,g):
    def focal(z):
        y,v=1.,0.
        n=[1.,z[9],1.,z[12],1.]
        for j in range(4):
            v=v-(n[j+1]-n[j])*z[j]*y
            if j<3:y=y+z[j+4]*v/n[j+1]
        return -1./v
    z=np.r_[c,t,g.ravel()]
    return focal(z),np.array([focal(z+1.e-23j*e).imag*1.e23 for e in np.eye(14)])


def kernel(a):
    # Preserve focal length to first order by uniquely changing c3.
    assert abs(a[3])>1.e-8
    basis=np.delete(np.eye(14),3,axis=1)
    basis[3]=-a@basis/a[3]
    assert np.max(abs(a@basis))<1.e-9
    return basis


def direct(c,t,g,q,p):
    # Diagnostic, forbidden in estimating shape/material responses in wave().
    z=np.r_[c,t,g.ravel()]
    columns=[];eik=[]
    for e in np.eye(14):
        h=z+1.e-21j*e
        a,b,_,s=action(h[:4],h[4:8],h[8:].reshape(2,3),q,p)
        columns.append(np.concatenate((a.imag,b.imag),axis=-1)*1.e21)
        eik.append(s.imag*1.e21)
    return np.stack(columns,axis=-1),np.stack(eik,axis=-1)


def span(R,U):
    # Unit norm scaling + SVD, no normal equation inversion.
    s=np.sqrt(np.sum(U*U,axis=0))
    y=U/s
    H,v,V=np.linalg.svd(y,full_matrices=False)
    a=(v/v[0]>1.e-11)
    val=R-H[:,a]@(H[:,a].T@R)
    corr=-(V[a].T@((H[:,a].T@R)/v[a]))/s
    assert np.linalg.norm(val-R-U@corr)<1.e-8
    return dict(rms_um=float(np.linalg.norm(val)),rank=int(a.sum()),
        variance_fraction=float((val@val)/(R@R)),correction=corr.tolist(),
        singular=v.tolist())


def check(key):
    c,t,g=data(key)
    z=np.r_[c,t,g.ravel()]
    q,p,w=inputs()
    X,P,F,S,J,D,ds,omega=wave(c,t,g,q,p,True)
    d,os=direct(c,t,g,q,p)
    A=J[...,:2,:2]
    ex=np.array([*list(-c),*list(t),*([0.]*6)])
    def mag(a):return float(np.max(abs(a)))
    defect=mag(J.swapaxes(-1,-2)@omega@J-omega)
    direct_err=mag(d-D[...,:14]);relative=mag((d-D[...,:14])/(1.+abs(d)))
    boundary=mag(os-np.einsum('...j,...jk->...k',P,d[...,:2,:])-F[...,:14])
    scale_error=mag(F[...,:14]@ex-S-dot(p,q)+dot(P,X))
    motion=mag(D[...,:2,:14]@ex+(A@q[...,None])[...,0]-X)
    pq=np.concatenate((p,0.*p),axis=-1)
    action_error=mag(ds-np.einsum('...i,...ij->...j',P,J[...,:2,:])+pq)
    assert max(defect,boundary,scale_error,motion,action_error)<1.e-9
    assert direct_err<1.e-7 and relative<1.e-8
    # Independent Cartesian geometry check on a representative transmitted fan.
    ref=System(report(key))
    alt=np.array([[ref.trace(a,k,q[0,0].T/6.25)[0].T for k in range(3)]for a in (0.,1.5,3.)])
    err=mag(X-alt)
    assert err<1.e-9
    R=weighted(center(X,w),w)*1000.
    U=weighted(center(D[...,:2,:],w),w)*1000.
    f,l=D_f(c,t,g)
    K=kernel(l)
    Y=U[:,:14]@K
    score=float(R@R/400.)
    assert abs(score-report(key)['score'])<1.e-10
    # $r^4,r^6,r^8$ sag terms are diagnostic directions only. They are
    # deliberately absent from every spherical design and every submission.
    result={}
    shape=Y[:,:7]
    for label,H in [('shape',shape),('spectra',Y),('fixed_d_variations',Y[:,[0,1,2,3,4,5,6,7,9,10,12]]),
                  ('r4',np.c_[shape,U[:,14::3]]),('r468',np.c_[shape,U[:,14:]]),
                  ('relaxed',np.c_[Y,U[:,14:]])]:
        result[label]=span(R,H)
    for j in range(4):
        result['surface'+str(j)]=span(R,np.c_[shape,U[:,14+3*j:17+3*j]])
    # Profiled first-order projection for a physical variation in the stop plane.
    UZ=-(A@(p/pz(p,1.)[...,None])[...,None])[...,0]
    VZ=1000.*weighted(center(UZ,w),w)
    result['plane_motion']=span(R,np.c_[shape,VZ])
    print(key,'RMS',np.linalg.norm(R),'shapes and indices',result['spectra']['rms_um'],
        'dominant surface',[round(result['surface'+str(j)]['rms_um'],5)for j in range(4)])
    return dict(key=key,crosschecks=dict(symplectic=defect,phase=boundary,scale=scale_error,
        image_motion=motion,OPL=action_error,absolute_derivative=direct_err,relative_derivative=relative,
        independent_mm=err),score=score,efl=f,spectral_data=g.tolist(),tangent_models=result,
        plane_motion_score_gradient_mm=float(2.*R@VZ/400.),
        derivatives_fixed_efl=(2.*(R@Y)/400.).tolist(),shape_material_gram=(Y.T@Y).tolist(),
        rms_um=float(np.linalg.norm(R)),caution='Linearized virtual directions only. No computed RMS in tangent_models is an eligible score.')


def run():
    keys=['r3focus','r3split0','r3split1','r2pair01','r2fit180','r2finite','r3_cubic_collimated']
    rows=[check(key)for key in keys]
    Path('runs/r3action.json').write_text(json.dumps(dict(columns=COLUMNS,tests=rows),indent=2)+'\n')


if __name__=='__main__':run()
