"""Secondary, post-selection audits. Scalar nonuniform Fourier PSF on a fixed
detector and true circular mechanical stop check with equal incident irradiance.
No integration is renormalized to hide uncollected light.
"""
from wave_dg import *
from functools import lru_cache
import hashlib
WAVE.aim_disk.argtypes=[nd,ct.c_int,nd,ct.c_double,nd]
WAVE.aim_disk.restype=ct.c_int
LAM=np.asarray(metadata()['wavelengths'])*1.e-6
def true_stop(z):
    xy=np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
    p=scan(driver(z,0.,0,0.),xy)
    require(np.ptp(p[:,5])<1.e-9 and min(p[:,5])>0.,'axial rotational symmetry')
    return np.sqrt(p[0,5])

def aimed(a,xy,rs=0.):
    xy=np.ascontiguousarray(xy,dtype=float)
    require(len(a)==38 and xy.shape==(len(xy),2),'aim shape')
    out=np.empty((len(xy),25))
    code=WAVE.aim_disk(a,len(xy),xy,float(rs),out)
    if code:raise ArithmeticError(f'aim error {code}')
    require(np.isfinite(out).all() and np.max(out[:,18])<1.e-10,'mechanical aiming residual')
    if rs:
        require(np.min(out[:,17])>0.,'fold at stop')
    return out

def diagnostics(a,r):
    U=r[:,6:10].reshape(-1,2,2)
    e=r[:,10:12]+np.einsum('iab,ia->ib',U,r[:,:2]-np.array([0.,a[4]]))
    require(np.max(abs(e))<1.e-8 and max(r[:,14])<1.e-10,'eikonal')
    m=r[:,6]+r[:,9]
    return dict(fwd=r[:,13].min(),aim_error=r[:,18].max(),unit_error=r[:,14].max(),
            eikonal_error=np.max(abs(e)),min_stop_det=r[:,17].min(),min_exit_det=r[:,12].min(),
            stop_positive_sym=r[:,19].min(),exit_positive_sym=r[:,20].min(),
            stop_one_sign=bool(r[:,24].min()*r[:,24].max()>0.),exit_one_sign=bool(m.min()*m.max()>0.),
            max_entrance_radius=np.max(np.linalg.norm(r[:,15:17],axis=1)),
            max_stop_radius=np.sqrt(r[:,5].max()),partial_traces=int(np.sum(r[:,21]))+1,
            full_traces=len(r))

def packet(z,h,rs,nr,nt,rim=0,guard=None):
    p,w=disk(nr,nt)
    if rim:
        t=2.*np.pi*np.arange(rim)/rim
        p=np.vstack([p,[0.,0.],np.c_[np.sin(t),np.cos(t)]])
    user=[];Y=[];T=[];D=[]
    for k in range(3):
        a=driver(z,h,k,0.)
        r=aimed(a,p,rs);D.append(diagnostics(a,r))
        Y.append(r[:len(w),:2])
        T.append(w*rs**2/r[:len(w),17] if rs else w)
        user.append(r)
        if guard:guard.tick(0,1)
    T,Y=np.asarray(T),np.asarray(Y)
    center=(T[...,None]*Y).sum(axis=(0,1))/T.sum()
    rms=1.e3*np.sqrt((T[...,None]*(Y-center)**2).sum()/T.sum())
    info=dict(h=h,area=T.sum(axis=1),area_mean=T.sum()/3.,rms_um=rms,center=center,checks=D)
    return info,user,T

def real_check(z,angles,nr=14,nt=48,rim=112,buff=.006,guard=None):
    # Independent of the original merit. Assume enough glass to pass the
    # inverted pupil, then verify whether those caps can coexist.
    r0=true_stop(z);heights=[];entries=[]
    for h in angles:
        item,ray,T=packet(z,h,r0,nr,nt,rim,guard)
        for k,r in enumerate(ray):
            X,meta=trace(z,rows([h],r[:,15:17]),k,False)
            err=np.max(abs(X[:,:,0]-r[:,:2]))
            require(err<2.e-8,'aimed ray mismatch')
            item['checks'][k]['delta_xy']=err
            heights.append(meta[106::26].copy())
        entries.append(item)
    Q=np.max(heights,axis=0)[:,None]
    g,_,semi=clearance(z,Q,False,buff)
    try:
        common,_,_=common_clearance(z,Q,False,buff)
        gmin=min(common)
    except ArithmeticError:gmin=None
    geom=[x for v in entries for x in v['checks']]
    area=np.array([r['area_mean'] for r in entries])
    # Projected input irradiance times accepted pupil area, relative to axis.
    # This is relative captured power per incident solid angle, NOT image
    # irradiance per unit sensor area.
    projected=area*np.cos(np.deg2rad(angles))/area[0]
    return dict(radius=r0,paraxial_radius=stopradius(z),angles=angles,nr=nr,nt=nt,rim=rim,buf=buff,
           physical=entries,max_rms=max(x['rms_um']for x in entries),projected_flux=projected,
           min_projected_flux=min(projected),heights=Q.ravel(),common_gap=gmin,gaps=g,min_gap=min(g),
           min_forward=min(v['fwd']for v in geom),max_aim_error=max(v['aim_error']for v in geom),
           max_radius=max(v['max_entrance_radius']for v in geom),max_delta_xy=max(v['delta_xy']for v in geom),
           min_sym=[min(v[k]for v in geom)for k in ['stop_positive_sym','exit_positive_sym']],
           consistent=all(v['stop_one_sign']and v['exit_one_sign']for v in geom))

@lru_cache(maxsize=8)
def grid(n,dx):
    x=(np.arange(n)-n//2)*dx
    return x,np.hypot(x[:,None],x[None,:])

def spectral_psf(S,path,weights,det,lam,n,dx,eps=1.e-10):
    """S dimensionless, path and lam in mm, dx in mm. Output pixel power."""
    import finufft
    step=2.*np.pi*dx/lam
    u=step*(S-.5*(S.min(axis=0)+S.max(axis=0)))
    require(np.max(abs(u))<np.pi/2.,'intensity Nyquist')
    c=(np.sqrt(det)*weights)*np.exp((2j*np.pi/lam)*(path-path[0]))
    G=finufft.nufft2d1(*np.ascontiguousarray(u.T),c,(n,n),eps=eps,isign=1,nthreads=1)
    return np.pi*(dx/lam)**2*abs(G)**2

def moments_psf(image,dx,flux,fr=(50.,100.),radii_um=(2.,5.,10.,20.,30.)):
    """Normalize by analytic infinite-plane flux, not by the retained patch."""
    n=len(image);x,r=grid(n,dx)
    energy=image/flux
    ee=np.array([energy[r<=q*1.e-3+1.e-12].sum()for q in radii_um])
    phase=np.exp(-2j*np.pi*np.outer(fr,x))
    spec=np.array([phase@energy.sum(axis=k) for k in (1,0)])
    return dict(energy=energy.sum(),ee=ee,radii_um=radii_um,peak_per_um2=energy.max()/(1.e3*dx)**2,
            freq=fr,real=spec.real,imag=spec.imag,mtf=abs(spec))

def image_at(z,h,rs=0.,nr=104,nt=352,n=200,dx=.0005,guard=None):
    info,p,T=packet(z,h,rs,nr,nt,guard=guard)
    images=[];line=[]
    for k,r in enumerate(p):
        # r[:4] is X and s. OPD in column 4 is initially referred to (0,0).
        # Change that reference once to the common, fixed-plane geometric centroid.
        s=r[:,2:4];path=r[:,4]+s@info['center']
        q=spectral_psf(s,path,T[k],r[:,12],LAM[k],n,dx)
        images.append(q);line.append(moments_psf(q,dx,T[k].sum()))
        if guard:guard.tick(0,1)
    v=moments_psf(np.sum(images,axis=0),dx,T.sum())
    return dict(**info,rs=rs,nr=nr,nt=nt,n=n,dx=dx,mono=line,poly=v),np.array(images)

