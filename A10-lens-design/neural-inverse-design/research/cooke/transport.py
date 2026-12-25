"""C19. Moving-domain flux gradients and a positive quadratic spot model."""
import ctypes as ct
from dataclasses import asdict
from time import perf_counter
import numpy as np
from model import Spec,Model,ptr
from common import BASE,read,save,Guard
from shape import Profile,minimum,make
from joint import joint,separate
from asymmetric import grid
from frontier import track
from intervals import grad
from audit import fd
from cubic_bound import must

lib=ct.CDLL(str(BASE/'libtransport.so'))
lib.transport.argtypes=[ptr]*5+[ct.c_double,ptr,ct.c_int,ptr,ct.c_int,ptr,ct.c_void_p,ct.c_void_p]
lib.transport.restype=ct.c_int

def sweep(p,fields,rule,jac=True,raw=False):
    """fields are fractions of the half angle.  Exact means the high density
    numerical target; derivatives come from first-order transport, not d det."""
    h=np.ascontiguousarray(np.deg2rad(p.spec.field*np.asarray(fields)))
    a=p.a
    s=p.system
    c=np.array([t.c for t in s.surfaces],float)
    gap=np.array([t.thickness for t in s.surfaces],float)
    uv=np.ascontiguousarray(rule[:,:2])
    dims=(len(p.waves),len(h),len(rule))
    y=np.zeros(dims+(26,))
    if jac:
        d=np.empty(dims+(4,6))
        meta=np.empty((len(p.waves),4,6))
    for i,sw in enumerate(p.waves):
        code=lib.transport(p.x,p.params,c,gap,np.ascontiguousarray(sw.n,dtype=float),a,
            h,len(h),uv,len(rule),y[i],d[i].ctypes.data if jac else None,meta[i].ctypes.data if jac else None)
        if code:raise ArithmeticError(f'aim {code}')
    must(np.isfinite(y).all() and y[:,:,:,5].max()<1.e-9,'aim accuracy')
    invd=np.pi*np.cos(h)[None,:,None]/(len(p.waves)*y[:,:,:,3])
    w=a*a*invd*rule[:,2]
    F=w.sum(axis=(0,2))
    z=y[:,:,:,1:3].copy()
    mu=np.einsum('lfr,lfr->f',w,z[:,:,:,1])/F
    z[:,:,:,1]-=mu[None,:,None]
    f=np.einsum('lfri,lfri->lfr',z,z)
    V=np.einsum('lfr,lfr->f',w,f)/F
    v=np.c_[1000*np.sqrt(V),F,mu]
    if not jac:
        return v,dict(radii=y[:,:,:,9:16].max(axis=(0,1,2)),
                      min_det=y[:,:,:,3].min(),min_forward=y[:,:,:,4].min(),aim=y[:,:,:,5].max())
    must(np.isfinite(d).all() and np.isfinite(meta).all(),'derivatives finite')
    err=max(abs(d[:,:,:,:2,0]-y[:,:,:,1:3]).max(),abs(d[:,:,:,2:,0]-y[:,:,:,16:18]).max(),
            abs(meta[:,0,0]-a).max(),abs(meta[:,2,0]-gap[-1]).max(),abs(meta[:,3,0]-c[-1]).max())
    must(err<1.e-8,'independent dual trace')
    dr=d[:,:,:,:2,1:]
    missing=uv[None,None,:,:,None]*meta[:,None,None,None,0,1:]-d[:,:,:,2:,1:]
    edge=np.einsum('ri,lfrik->lfrk',uv,missing)
    interior=w[:,:,:,None]*meta[:,None,None,1,1:]
    dw=interior+(2*a*invd*rule[:,3])[:,:,:,None]*edge
    def derivatives(u):
        dF=u.sum(axis=(0,2))
        dV=(2*np.einsum('lfr,lfri,lfrik->fk',w,z,dr)+
            np.einsum('lfr,lfrk->fk',f-V[None,:,None],u))/F[:,None]
        dmu=(np.einsum('lfr,lfrk->fk',w,dr[:,:,:,1])+np.einsum('lfr,lfrk->fk',z[:,:,:,1],u))/F[:,None]
        return np.stack([500*dV/np.sqrt(V[:,None]),dF,dmu],axis=1)
    g=derivatives(dw)
    omit=derivatives(interior)
    # Implicit differentiation dX=A^{-1}(a' u - S') at fixed normalized stop.
    p0,q0,r0,s0=[y[:,:,:,i,None] for i in range(18,22)]
    mx,my=missing[:,:,:,0,:],missing[:,:,:,1,:]
    dx=np.stack([s0*mx-q0*my,-r0*mx+p0*my],axis=3)/y[:,:,:,3,None,None]
    dr_fixed=dr+np.einsum('lfrij,lfrjk->lfrik',y[:,:,:,22:].reshape(dims+(2,2)),dx)
    if raw:return y,dr_fixed
    # The x centroid and its derivative vanish by symmetry.
    dr_fixed[:,:,:,1,:]-=g[None,:,None,2,:]
    gram=np.einsum('lfr,lfrij,lfrik->fjk',w,dr_fixed,dr_fixed)/F[:,None,None]
    return v,g,gram,omit

def metric(x,spec,m=None):
    if m is None:m=Model(spec)
    x=np.array(x)
    r,j=m.evaluate(x,True)
    if r is None or max(abs(x))>=.0999999:raise ArithmeticError('boundary')
    H=fd(lambda z:grad(m,z),x,1.e-7)
    H=(H+H.T)/2
    F=2*j.T@j
    J=r@r
    def trans(h):return np.linalg.inv(np.linalg.cholesky(h).T)*np.sqrt(.002*J)
    return J,H,trans(H),trans(F)

def check_kernel(spec,x):
    p=Profile(x,spec)
    f=np.linspace(0,1,9)
    z=grid(7,5)
    a,b=p.sweep(f,z,True,True)
    v,g,G,omit=sweep(p,f,z)
    must(np.max(abs(a-v))<1.e-9 and np.max(abs(b-g))<1.e-7,'single-field check')
    def reference(y):
        return sweep(Profile(y,spec),f,z,raw=True)[0][:,:,:,1:3].ravel()
    y,D=sweep(p,f,z,raw=True)
    diff=fd(reference,x,5.e-7).reshape(D.shape)
    err=np.linalg.norm(diff-D)/np.linalg.norm(D)
    high=separate(11,20,20)
    a,g,G,_=sweep(p,f,high)
    def eval_profile(z):return sweep(Profile(z,spec),f,high,False)[0].ravel()
    dd=fd(eval_profile,x,1.e-6).reshape(g.shape)
    dif=np.linalg.norm(dd-g,axis=-1)/np.maximum(1.,np.linalg.norm(dd,axis=-1))
    must(err<1.e-7 and dif.max()<1.e-6,'gradient cross-check')
    return dict(aim_derivative=err,maximum=dif.max(),per_channel=dif.max(axis=0),
                gram_min=np.linalg.eigvalsh(G).min())
if __name__=='__main__':
    out=BASE/'data/C19'
    cases=read(BASE/'data/C09/tasks.json')
    guard=Guard(out)
    rows=[]
    for i in [-1,0,4,19,28,50,87]:
        s,x=(Spec(),minimum()) if i==-1 else (Spec(**cases[i]['spec']),np.array(cases[i]['ref']['x']))
        try:r=check_kernel(s,x)
        except ArithmeticError as e:
            if not str(e).startswith('aim ') and str(e)!='invalid real-stop ray':raise
            r=dict(issue=str(e))
        rows.append(dict(i=i,result=r));print(i,r)
        guard.tick(len(rows),7)
    save(out/'kernel.json',rows)
