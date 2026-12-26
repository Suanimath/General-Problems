"""Truncated Fourier velocity, one new advection after three Lawson RK4 steps.

Axes (x,y) follow Mosaic, not the array convention of the KF256 experiments.
No benchmark states are imported here. Reference routines are for synthetic inputs only.
"""
from dataclasses import dataclass
import numpy as np

GRIDS=(32,64,128,256)
MEASURE=64
DT=.01
END=4
SEEDS=(5,6,7)
A=np.array([9/8,0.,-25/32,21/32])
B=np.array([583.,-707.,517.,-33.])/256.
C=-np.cumsum(A[:0:-1])[::-1]
VISC=.002
DRAG=.1


@dataclass(frozen=True)
class Method:
    label:str
    stepper:str="if4"
    factor:int=6       # evaluation grid divided by N/4
    cap:float=.28     # dt |k| times the squared multiplier is at most 'cap'
    loss:float=1.     # amplitude of unresolved-edge relaxation, dimension 1/time
    compensation:bool=True

    def __post_init__(self):
        if (self.stepper not in ("if4","rk4","etd2") or self.factor not in (4,5,6)
                or self.cap<0 or self.loss<0 or not self.label.isidentifier()):
            raise ValueError("invalid method specification")

    def layout(self,n):
        if n not in GRIDS:
            raise ValueError("unexpected mesh")
        m=self.factor*n//4
        # Strict 3*maximum_frequency < m protects every retained product.
        k=(m-1)//3
        return m,k

    def rhs(self,steps):
        if self.stepper=="if4":
            return steps+3*min(steps,3)
        return steps*(4 if self.stepper=="rk4" else 2)


def step_size(n):
    return DT*MEASURE/n


def geometry(n,method,dt,viscosity=VISC):
    """Index maps and constant coefficients. Last axis carries a half-spectrum."""
    m,k=method.layout(n)
    x=np.rint(n*np.fft.fftfreq(n)).astype(int)[:,None]
    y=np.arange(n//2+1)[None,:]
    normal=np.maximum(np.abs(x),y)
    q=x*x+y*y
    active=(normal>0)&(normal<=k)
    inv=np.divide(1.,q,out=np.zeros_like(q,float),where=active)
    # Vertex/face indexing here is purely spectral. The physical origin stays
    # the centre of cell (0,0) on the state grid, also for padded transforms.
    idx=np.where(active,(x%m)*(m//2+1)+y,-1).astype(np.int32)
    smooth=np.ones_like(inv)
    if method.cap:
        smooth=(1.+(q*(dt/method.cap)**2)**8)**(-1./32.)
    # Truncated edge fit: r is the first absent wave number minus the current one.
    r=(k+1)-normal
    rate=method.loss*((k+1)/32.)**1.5 * (2./(1.+3.**((r-1)*(32./(k+1))**.2)))
    lam=DRAG+viscosity*q+np.where(active,rate,0.)
    force=np.zeros_like(q,np.complex128)
    force[0,4]=-2.*np.exp(4j*np.pi/n)
    return x,y,q,inv,active,idx,smooth,lam,force


def lawson(w,h,N,D,F):
    """Exact affine propagation and classical four-node RK for conjugated advection."""
    def propagate(v,t):
        return np.exp(-t*D)*v-np.expm1(-t*D)*F/D
    e=np.exp(-.5*h*D)
    a=N(w)
    b=N(propagate(w,h/2)+(.5*h*e)*a)
    c=N(propagate(w,h/2)+(.5*h)*b)
    d=N(propagate(w,h)+(h*e)*c)
    return propagate(w,h)+h/6*(e*e*a+2.*e*(b+c)+d),a


def reference(v,method,steps,every,dt=None):
    """Full-complex CPU check using the original four histories, no transposed taps."""
    n=v.shape[0]
    if (v.shape!=(n,n,1,2) or steps%every or not np.isfinite(v).all()
            or v.dtype not in (np.float32,np.float64)):
        raise ValueError("canonical finite velocity and complete snapshots required")
    h=step_size(n) if dt is None else dt
    m,k=method.layout(n)
    x=np.rint(n*np.fft.fftfreq(n)).astype(int)[:,None]
    y=x.T
    q=x*x+y*y
    coarse=(np.maximum(abs(x),abs(y))<=k)&(q>0)
    inv=np.divide(1.,q,out=np.zeros_like(q,float),where=coarse)
    def reflect(t):
        return np.concatenate([t,t[:,-2:0:-1].conj()],axis=-1)
    *_,filter_,D,F=geometry(n,method,h)
    T,D,F=map(reflect,(filter_,D,F))
    e=np.exp(-D*h)
    expand=np.expm1(-D*h)
    aff=-expand*F/D
    u0,u1=np.fft.fft2(v[:,:,0].astype(float),axes=(0,1),norm="forward").transpose(2,0,1)
    mean=np.array([u0[0,0],u1[0,0]]).real
    w=1j*(x*u1-y*u0)*coarse
    idx=np.flatnonzero(coarse)
    dst=((x%m)*m+y%m).ravel()[idx]

    def advection(w,t):
        z=1j*T*w
        factors=np.stack([y*inv,-x*inv,x+0*y,y+0*x])
        padded=np.zeros((4,m,m),complex)
        padded.reshape(4,-1)[:,dst]=(z*factors).reshape(4,-1)[:,idx]
        padded[:2,0,0]=np.exp(-DRAG*t)*mean
        ux,uy,dx,dy=np.fft.ifft2(padded,norm="forward").real
        nz=-np.fft.fft2(ux*dx+uy*dy,norm="forward")
        out=np.zeros_like(w)
        out.ravel()[idx]=nz.ravel()[dst]
        return T*out

    w_hist=[]
    n_hist=[]
    snapshots=[]
    for s in range(steps):
        if method.stepper=="etd2":
            a=advection(w,s*h)
            phi=-expand/D
            # Exponential trapezoid with the affine part written exactly.
            trial=e*w+aff+phi*a
            b=advection(trial,(s+1)*h)
            next_w=trial+(h-phi)/(h*D)*(b-a)
        elif method.stepper=="rk4" or s<3:
            offsets=iter((0.,.5,.5,1.))
            next_w,a=lawson(w,h,lambda u:advection(u,h*(s+next(offsets))),D,F)
        else:
            a=advection(w,s*h)
            # Affine form: avoid explicitly subtracting the (large) equilibrium.
            next_w=sum(A[j]*(np.exp(-h*(j+1)*D)*v-np.expm1(-h*(j+1)*D)*F/D)
                       +h*B[j]*np.exp(-h*(j+1)*D)*b
                       for j,(v,b) in enumerate(zip([w]+w_hist,[a]+n_hist,strict=True)))
        n_hist=[a]+n_hist[:2]
        w_hist=[w]+w_hist[:2]
        w=next_w
        if (s+1)%every==0:
            u=1j*inv*w
            vv=np.stack([y*u,-x*u],axis=-1)
            vv[0,0]=np.exp(-DRAG*h*(s+1))*mean
            snapshots.append(np.fft.ifft2(vv,axes=(0,1),norm="forward").real[:,:,None,:])
    return np.stack(snapshots)


def synthetic(n,seed=29401):
    """Smooth resolved velocity with deliberately populated small scales and nonzero means."""
    rng=np.random.default_rng(seed)
    x=np.rint(n*np.fft.fftfreq(n))[:,None]
    q=x*x+x.T*x.T
    win=(np.maximum(abs(x),abs(x.T))<n//2)
    psi=np.fft.fft2(rng.normal(size=(n,n)))*win/(1.+q/16.)**1.7
    z=np.stack((1j*x.T*psi,-1j*x*psi),axis=-1)
    v=np.fft.ifft2(z,axes=(0,1)).real
    v*=1.4/np.linalg.norm(v,axis=-1).max()
    v+=np.array((.01,-.02))
    return np.ascontiguousarray(v[:,:,None,:],np.float32)
