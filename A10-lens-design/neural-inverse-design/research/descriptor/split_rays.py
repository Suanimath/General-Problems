"""Ray sections at the aperture: height and transverse optical momentum.
Differentiate only the right system's phase-space input, not the prescription.
No branch may be dropped silently. All coordinates are in mm or dimensionless.
"""
import numpy as np
from base_dg import EPD,FIXED,require,full_indices,thickness,CURVED
from kernel import parax

def initial(z,beam,diameter=EPD):
    xy=.5*diameter*beam[:,:2].copy()
    xy[:,1]-=parax(z)[2]*beam[:,4]
    return np.column_stack([xy,np.zeros(len(xy)),beam[:,2]])

def dot(x,y):return np.einsum('ni,ni->n',x,y)
def inner(x,A):return np.einsum('ni,nij->nj',x,A)
def outer(x,y):return x[:,:,None]*y[:,None,:]
def section(z,states,line,first,last,grad=False):
    """Vertices [first,last). The 5/6 split is at the stop, surface #5
    zero based. The stop has zero power, but its translation belongs on the right.
    """
    v=np.asarray(states)
    require(v.ndim==2 and v.shape[1]==4,'states')
    c=np.zeros(11)
    c[CURVED]=z[:10]*.01
    d=thickness(z)
    n=np.r_[1.,full_indices(z)[line]]
    x=v[:,:2];q=v[:,2:]
    if grad:
        I=np.broadcast_to(np.eye(4),(len(v),4,4))
        dx=I[:,:2];dq=I[:,2:]
    def longitudinal(t,k):
        a=k*k-dot(t,t)
        require(a.min()>0.,'grazing ray')
        return np.sqrt(a)
    for idx in range(first,last):
        t=d[idx];cur=c[idx]
        a,b=n[idx:idx+2]
        l=longitudinal(q,a)
        s=q/l[:,None]
        v0=1.-cur*dot(x,s)
        w=cur*dot(x,x)
        k=cur*(1.+dot(s,s))
        disc=v0*v0-k*w
        require(disc.min()>0.,'missing cap')
        h=w/(v0+np.sqrt(disc))
        y=x+h[:,None]*s
        # Unit normal is (-cur*y, 1-cur*h) on the vertex branch.
        m=1.-cur*h
        u=m*l-cur*dot(y,q)
        refr=u*u+b*b-a*a
        require(min(np.min(m),np.min(u),np.min(refr))>0.,'reflection or wrong branch')
        zeta=np.sqrt(refr)
        jump=zeta-u
        out=q-cur*jump[:,None]*y
        l2=longitudinal(out,b)
        require(np.min(l+jump*m)>0.,'backward ray')
        s2=out/l2[:,None]
        if grad:
            dl=-inner(q,dq)/l[:,None]
            ds=(dq-outer(s,dl))/l[:,None,None]
            vel=dx+h[:,None,None]*ds
            dh=(cur*l/u)[:,None]*inner(y,vel)
            dy=vel+outer(s,dh)
            du=m[:,None]*dl-cur*(l[:,None]*dh+inner(y,dq)+inner(q,dy))
            dT=(u/zeta-1.)[:,None]*du
            dq=dq-cur*(outer(y,dT)+jump[:,None,None]*dy)
            dl2=-inner(out,dq)/l2[:,None]
            ds2=(dq-outer(s2,dl2))/l2[:,None,None]
            dx=dy+(t-h)[:,None,None]*ds2-outer(s2,dh)
        x=y+(t-h)[:,None]*s2
        q=out
    y=np.column_stack([x,q])
    return y,np.concatenate([dx,dq],axis=1) if grad else None

def left(z,beam,line,diameter=EPD):
    y=initial(z,beam,diameter)
    return section(z,y,line,0,5)[0]
def right(z,stop,line,grad=False):
    return section(z,stop,line,5,11,grad)
def symplectic(J):
    O=np.eye(4)[[2,3,0,1]]
    O[2:]*=-1.
    return np.max(abs(J.swapaxes(-1,-2)@O@J-O))
def correction(delta,G):
    return np.einsum('...ij,...j->...i',G,delta)

