"""Positive quadratures for the discrete 412 measure and for comparator rules.

All data-dependent inputs here are nodes/weights of the public benchmark, never
the geometry or any fitted solution.  s=px**2+py**2 and t=py**2.
"""
import numpy as np
from scipy.linalg import eigh
from model import chi,public_nodes,axis_nodes,make_rule

def gaussian(z,w,n=2):
    """n-node rule for a real discrete measure via the moment pencil."""
    z,w=np.asarray(z),np.asarray(w)
    if n>=len(z):return z.copy(),w.copy()
    powers=z[None,:]**np.arange(n)[:,None]
    mass=(powers*w)@powers.T
    moment=(powers*(z*w))@powers.T
    nodes,v=eigh(moment,mass)
    return nodes,(mass[0]@v)**2

def polar_data():
    s=axis_nodes()[:,0]**2
    w=axis_nodes()[:,2]
    p=public_nodes()
    ring=np.repeat(np.arange(4),w.astype(int))
    t=p[:,1]**2
    mean=np.bincount(ring,t)/w
    second=np.bincount(ring,t**2)/w
    return s,w,mean,second

def split(s,v,w):
    if v<0 or v>s+1.e-12 or w<0:raise ArithmeticError('infeasible angular atom')
    if w==0:return []
    x=np.sqrt(max(s-v,0.))
    if v==0:return [(x,0.,w)]
    return [(x,sign*np.sqrt(v),.5*w) for sign in (-1,1)]

def invariant(degree):
    s,w,m,q=polar_data()
    n={1:1,2:2,3:2,4:3,5:4,6:4}[degree]
    u,p=gaussian(s,w,n)
    if degree==1:return [(np.sqrt(u[0]),0.,p[0])],split(u[0],(w@m)/p[0],p[0])
    moments=np.array([(w*m)@(s**k) for k in range(n)])
    v=np.linalg.solve(u**np.arange(n)[:,None],moments)/p
    if np.any(v<0) or np.any(v>u): raise ArithmeticError('conditional second moment')
    axis=list(zip(np.sqrt(u),np.zeros(n),p))
    var=np.zeros(n)
    if degree==4:
        # Allocate aggregate fourth-moment slack using the fewest radial rings.
        left=w@q-p@(v*v)
        for i in np.argsort(-p*v*(u-v)):
            amount=min(left,p[i]*v[i]*(u[i]-v[i]))
            var[i]=amount/p[i]
            left-=amount
        if abs(left)>1.e-11: raise ArithmeticError('fourth moment')
    if degree==5:
        # Keep each ring, exact angular 2nd and 4th moments.
        var=q-m*m
    if degree==6: return axis,list(map(tuple,public_nodes()))
    off=[]
    for a,b,c,d in zip(u,v,p,var):
        atom=b+d/b
        fraction=b/atom
        if d>0:off+=split(a,0.,c*(1-fraction))
        off+=split(a,atom,c*fraction)
    return axis,off

def alternative(mode):
    s,w,m,q=polar_data()
    if mode=='uniform': # area-uniform unit disk, radial Legendre x two azimuths on the half pupil
        u=.5+np.array([-1.,1.])/np.sqrt(12.)
        p=np.full(2,w.sum()/2.)
        v=u/2
    else:
        u,p=gaussian(s,w)
        if mode=='isotropic':v=u/2
        elif mode=='fixed-angle':v=u*((w@m)/(w@s))
        else:raise KeyError(mode)
    return list(zip(np.sqrt(u),np.zeros(2),p)),sum([split(a,b,c) for a,b,c in zip(u,v,p)],[])

def rule(degree=3,spec_nodes=2,fields=3,disp_scale=1.):
    axis,off=(alternative(degree) if isinstance(degree,str) else invariant(degree))
    coeff,waves=gaussian(chi,np.ones(3),spec_nodes)
    h,weight=gaussian(np.array([0.,.7,1.])**2,np.ones(3),fields)
    return [(a*disp_scale,np.sqrt(b),x,y,c*d*w) for a,c in zip(coeff,waves) for b,d in zip(h,weight)
          for x,y,w in (axis if b==0. else off)]

def moments(rows,degree=3,order_wave=3):
    z,f,x,y,w=np.array(rows).T
    s=x*x+y*y; a=y*f; b=f*f
    return np.array([w@(s**i*a**j*b**k*z**l) for i in range(degree+1) for j in range(degree+1-i)
                        for k in range(degree+1-i-j) for l in range(order_wave+1)]) / w.sum()
