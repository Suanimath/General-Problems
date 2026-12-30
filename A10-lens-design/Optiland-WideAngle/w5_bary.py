"""Signed Chebyshev sampling of ray optical path differences and log amplitude.
Only the design stage uses this model. Re-evaluate all saved prescriptions
through the original independent, uncompressed full pupil and release CLI.
"""
import os,numpy as np,w5_optical as reverse
from optimize import D,du_nodes,raw,convert,cat,grid,wl
import optimize,x4contact,x4corner
from functools import lru_cache
from contextlib import contextmanager
from discrete import weights
def axis(n):
    t=np.pi*(np.arange(n)+.5)/n
    return np.cos(t),np.sin(t)*(-1.)**np.arange(n)
def cardinal(t,n):
    x,b=axis(n);d=t[...,None]-x
    p=np.abs(d)<1.e-14
    h=b/np.where(p,1.,d)
    h=np.where(p.any(axis=-1,keepdims=True),p,h)
    return h/h.sum(-1,keepdims=True)
@lru_cache(None)
def points(r,m,beta):
    w=axis(2*r)[0][:r]/(1.+np.sqrt(1-beta**2))
    x=2*w/(1.+beta**2*w*w)
    g=axis(m)[0]
    return np.column_stack(((x[:,None]*np.sqrt(1.-g*g)).ravel(),(x[:,None]*g).ravel()))
def matrix(u,v,r,m,beta):
    rho=np.sqrt(u*u+v*v)
    t=rho*(1.+np.sqrt(1-beta**2))/(1.+np.sqrt(1-beta**2*rho**2))
    a=cardinal(t,2*r)
    b=cardinal(np.divide(v,rho,out=np.zeros_like(v),where=(rho>0.)),m)
    P=a[...,:r,None]*b[...,None,:]+a[...,-1:r-1:-1,None]*b[...,None,::-1]
    mat=P.reshape(u.shape+(r*m,))
    if np.max(abs(mat.sum(-1)-1.))>1.e-10:raise ArithmeticError('cardinal')
    return mat
@lru_cache(320)
def panel(N,lag,d,n,m,r,s,beta):
    u,v,w=weights(N,lag,d,n,m)
    P=matrix(u,v,r,s,beta)
    return np.ascontiguousarray(P[0]-P[1]),np.ascontiguousarray(P[0]+P[1]),w


def ray(a,slot,idx,absorb,rays,fields,p,engine):
    if engine=='legacy':
        data=np.array([[raw(a.v,slot,idx[k],absorb[k],t,p,6)for k in range(3)] for t in fields])
        h=convert(data,a)
        ref=rays[:,:,None,:]
        X=h[...,0]-ref[...,0];Y=h[...,1]-ref[...,1]
        dot=X*h[...,2]+Y*h[...,3]
        R=(a[39]*a[39]+ref[...,1]*ref[...,1]).sqrt()
        rad=(X*X+Y*Y-dot*dot)/R
        return h[...,4]-ref[...,4]-dot+rad/(1.+(1.-rad/R).sqrt()),h[...,5]
    M=a.j.shape[1]
    ang=np.deg2rad(fields)
    args=(a.v,idx,absorb,rays.v,np.column_stack((np.sin(ang),np.cos(ang))),np.broadcast_to(p,(4,3)+p.shape))
    arr=reverse.native(args,engine=='gpu')
    z=np.zeros((4,3,55,M));z[:,:,:34]=a.j[:34]
    if len(a.v)>40:z[:,:,36:36+(len(a.v)-40)//3]=a.j[40:].reshape(-1,3,M).transpose(1,0,2)
    z[:,:,52:54]=rays.j[:,:,:2];z[:,:,54]=a.j[39]
    # The additive OPD chief derivative is independent of pupil and
    # is subtracted from both ends. Subtract one arbitrary node now
    # to enforce this cancellation even at finite interpolation precision.
    jac=(arr[...,1:].reshape(4,3,-1,55)@z).reshape(arr.shape[:-1]+(M,))
    h=D(arr[...,0],jac)
    return h[...,0]-h[:,:,:1,0],h[...,1]

class Fields:
    def __init__(self,r=7,s=9,beta=.80,engine='legacy',damping=False):
        self.r=r;self.s=s;self.beta=beta;self.engine=engine
        self.damping=damping;self.evals=0;self.pupil=0;self.baseline=0
        self.p=points(self.r,self.s,self.beta)
    def __call__(self,a,slot,indices,absorb,pr,fields,n,m,freq=20.,energy_weights=None):
        N=int(os.getenv('WIDE_DISCRETE','0'))
        if not N:
            base=optimize.otf if self.engine=='legacy' else reverse.otf
            return base(a,slot,indices,absorb,pr,fields,n,m,freq,energy_weights)
        assert slot==13 and a.v[21]==0.
        self.evals+=1;self.pupil+=12*len(self.p);self.baseline+=12*16*n*m
        rays=pr[:,:,0,:6]
        opd,log=ray(a,slot,indices,absorb,rays,fields,self.p,self.engine)
        sign=np.array([0.,1.])[:,None];coeff=1.-sign
        mt=pr[:,:,2,3]-pr[:,:,1,3];ms=pr[:,:,4,2]-pr[:,:,3,2]
        du=mt[:,:,None,None]*coeff+ms[:,:,None,None]*sign
        f=(freq*wl[None,:,None,None])/du
        h=f*(N-1)
        idx=h.v[...,0].astype(int);K=4*n*m;M=a.j.shape[1]
        shape=(4,3,2,K)
        ph=np.empty(shape);tau=np.empty(shape);wt=np.empty(shape);dw=wt.copy()
        jp=np.empty(shape+(M,));jt=np.empty_like(jp)


        for g in np.ndindex(idx.shape):
            a0,b0,d=g
            k=g[:2];frac=h.v[g+(0,)]-idx[g]
            for j in [0,1]:
                q=g+(slice(K*j//2,K*(j+1)//2),)
                P,Q,w=panel(N,idx[g]+j,d,n,m,self.r,self.s,self.beta)
                ph[q]=P@opd.v[k];jp[q]=P@opd.j[k]
                tau[q]=Q@log.v[k];jt[q]=Q@log.j[k]
                wt[q]=w*(frac if j else 1.-frac);dw[q]=w*(1. if j else -1.)
        w=D(wt,dw[...,None]*h.j)
        p=D(ph,jp)*(2.*np.pi/wl[None,:,None,None])
        p=p-(rays[:,:,1]-rays[:,1:2,1])[:,:,None,None]*coeff*(2.*np.pi*freq)
        den=pr[:,:,5:,5]
        weights0=grid(1)[1:-3,2] if energy_weights is None else energy_weights
        energy=((den*2.).exp()*weights0).sum(2)[:,:,None,None]
        W=w*D(tau,jt).exp()/energy/3.
        def reduce(v):return v.sum(3).sum(1)
        re=reduce(W*p.cos());im=reduce(W*p.sin());mag=(re*re+im*im).sqrt()
        phi=D(np.arctan2(im.v,re.v),(re.v[...,None]*im.j-im.v[...,None]*re.j)/(mag.v**2)[...,None])
        loss=1.-mag;area=1.-reduce(W)
        s=(W*2.*(loss+area)[:,None,:,None]).sqrt()*((p-phi[:,None,:,None])*.5).sin()
        if self.damping and np.all(wt>0):
            # Remove only the tangential part of the derivative from
            # sqrt of the interpolation weight. Retain every first
            # derivative of the scalar loss, including lag and registration.
            U=(.5*s.v*dw/wt)[...,None]*h.j
            b=(s.v[...,None]*U).sum(axis=(1,3))/(loss.v**2)[...,None]
            area.j+=area.v[...,None]*b
            s.j+=s.v[...,None]*b[:,None,:,None,:]-U
        return cat([area,s]),mag
@contextmanager
def sweep(r=7,s=9,beta=.80,engine='legacy',damping=False):
    assert engine in ('gpu','legacy','cpu')
    if engine=='gpu':
        assert os.environ['DEVICE_RMS']=='gpu'
    old=x4contact.geom,x4corner.geom,x4contact.otf,os.environ.get('W5_RAYS')
    os.environ['W5_RAYS']=engine
    op=Fields(r,s,beta,engine,damping)
    if engine!='legacy':x4contact.geom=x4corner.geom=reverse.geom
    x4contact.otf=op
    try:yield op
    finally:
        x4contact.geom,x4corner.geom,x4contact.otf,env=old
        if env is None:os.environ.pop('W5_RAYS',None)
        else:os.environ['W5_RAYS']=env

