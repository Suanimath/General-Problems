"""Independent small-array validation of the one-layer method using SciPy."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"symmetry"))
from phase_grid import unit, align, complete, grid, resize, ft, inv


def ring(w):
    n=len(w)
    m=3*n//2
    theta,taper=align(w)
    a=resize(w*unit(n,theta).conj(),m)
    z,_=complete(a,n,1+2/n,1.5,1/16,1.5*taper)
    return z*unit(m,theta)


def quadratic(w,z,pad):
    x,y,_,iq=grid(pad)[:4]
    u=resize(w,pad)+resize(z,pad)
    a,b,c,d=inv(np.array([1j*x*iq*u,1j*y*iq*u,1j*x*u,1j*y*u]))
    out=resize(ft(a*d-b*c),len(w))
    out[0,0]=0
    return out


def balanced(w,z,nu,tail):
    n=len(w)
    K=n//2
    x,y,q,iq=grid(n)[:4]
    p=quadratic(w,z,2*n)  # higher quadrature than CUDA, including all corners
    damp=(q/(K*K))**3
    edge=np.maximum(x,abs(y))>=.875*K
    def inner(v,a):
        return 2*np.vdot(v,a).real-np.vdot(v[:,0],a[:,0]).real
    m,u=inner(w,w),inner(w*iq,w)
    if not u:
        return p
    e,r=inner(w*iq,p),inner(w,p)
    a,b=inner(w*iq,damp*w),inner(w,damp*w)
    S=np.sqrt(m)
    dz=max(0.,-r)+tail*S*inner(w,w*edge)
    de=dz/(K*(K+np.sqrt(S/(np.pi*nu))))
    fac=0.
    if u*b-m*a>1.e-12*u*b:
        fac=np.linalg.solve([[a,-u],[b,-m]],[e+de,r+dz])[0]
    lam=np.clip(fac,0.,2*S)
    gam=min((lam*a-e-de)/u,(lam*b-r-dz)/m,2*S)
    y=p+(gam-lam*damp)*w
    assert inner(w,y)<=-dz+1.e-10 and inner(w*iq,y)<=-de+1.e-10
    return y


def predict(x,steps,dt,cells=2.,nu=.001,axis=1,tail=.5):
    n=len(x)
    g=np.exp(-(cells*2*np.pi/n)**2*grid(n)[2]/24)
    w=x/g
    a=[0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.]
    b=[0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257]
    c=[.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681]
    f=np.zeros_like(w)
    if axis==1:
        f[4,0]=f[-4,0]=-2.
    else:
        f[0,4]=-2.
    field=np.array([x.copy()]*(steps+1))
    for i in range(steps):
        z=ring(w)
        assert np.max(abs(quadratic(w,z,2*n)-quadratic(w,z,3*n//2)))<1.e-11
        h=0.
        for j in range(5):
            y=balanced(w,z,nu,tail)
            if i==j==0:
                rhs=g*y
            h=b[j]*h+y+f
            t=.5*dt*(a[j+1]-a[j])*(nu*grid(n)[2]+.1)
            w=((1-t)*w+c[j]*dt*h)/(1+t)
        # Smooth validation examples do not activate the envelope.
        field[i+1]=g*w
    return rhs,field
