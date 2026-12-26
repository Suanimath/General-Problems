"""Third-order direction-cosine ray expansion in physical vertex planes.

Lengths mm, nondimensional input pupil and field tangent. A map has two
first-degree and six cubic coefficients per line, before chief subtraction.
"""
import numpy as np
from half_map import half,matrix,translation,product
from base_dg import EPD,FOV,FIXED,require
# Independent probes for the isotropic vector polynomial.
PROBES=np.array([[1.,0.,0.],[0.,0.,1.],[1.,0.,1.],[0.,1.,1.],[0.,-1.,1.]])
TMAX=np.tan(np.deg2rad(FOV))

def basis(x,y,t):
    """p=(x,y), h=(0,t). Return columns for p,h,p p²,p ph,p h²,h p²,h ph,h h²."""
    x,y,t=np.broadcast_arrays(x,y,t)
    r=x*x+y*y
    P=np.stack([x,y],axis=-1);H=np.stack([np.zeros_like(t),t],axis=-1)
    return np.stack([P,H,P*r[...,None],P*(y*t)[...,None],P*(t*t)[...,None],
             H*r[...,None],H*(y*t)[...,None],H*(t*t)[...,None]],axis=-1)

def sq(x):return np.sum(x*x,axis=-1,keepdims=True)

def ray_jet(z,line,ep=None,epd=EPD):
    """Propagate degree 1 and 3 terms, with tan(field angle) scaled by epsilon.
    Supports start batches of any leading shape. No tracing or optimization.
    """
    z=np.asarray(z)
    if ep is None:
        G=product(translation(FIXED[0]),matrix(half(z)))
        ep=G[...,1]/G[...,0]
    ep=np.asarray(ep)[...,None,None]
    P=PROBES[:,:2]*epd*.5
    Q1=np.stack([np.zeros(len(P)),PROBES[:,2]*TMAX],axis=-1)
    Q3=-.5*sq(Q1)*Q1
    X1=P-ep*Q1;X3=0.
    k=19+6*line
    n=1.
    for j,(ci,ni,di) in enumerate(zip([0,1,2,3,4,None,5,6,7,8,9],
                       [0,None,1,2,None,None,3,4,None,5,None],
                       [10,11,12,13,None,None,14,15,16,17,18],strict=True)):
        m=z[...,k+ni,None,None] if ni is not None else 1.
        c=z[...,ci,None,None]*.01 if ci is not None else 0.
        d=z[...,di,None,None] if di is not None else FIXED[j-4]
        sag2=.5*c*sq(X1)
        Y3=X3+(sag2/n)*Q1
        tau2=.5*(1./n-1./m)*sq(Q1+n*c*X1)
        Q3=Q3-c*((m-n)*Y3+tau2*X1)
        Q1=Q1-c*(m-n)*X1
        X3=Y3+(d*Q3+(.5*d*sq(Q1)/(m*m)-sag2)*Q1)/m
        X1=X1+(d/m)*Q1
        n=m
    return X1,X3

def coefficients(z,line=0,ep=None):
    X,V=ray_jet(z,line,ep)
    a=V[...,0,0];f=V[...,1,1]
    c=V[...,2,0]-a;d=V[...,2,1]-f
    u,v=V[...,3,1],V[...,4,1]
    b=(u+v)*.5-d-f;e=(u-v)*.5-a-c
    return np.stack([X[...,0,0],X[...,1,1],a,b,c,d,e,f],axis=-1)

def predict(c,xy,h,eps=1.):
    """One field per group of pupil points, input angles h are unscaled."""
    xy=np.asarray(xy);t=np.tan(np.deg2rad(h))/TMAX
    s=basis(eps*xy[:,0],eps*xy[:,1],eps*t[...,None])
    return np.einsum('...a,jkua->...jku',c,s)

