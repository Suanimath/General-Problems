"""Independent CPU validation of the local LES_w_TR port.

Evolve both Cartesian velocity components with a Leray projection, plus
Rxx=-Ryy and Rxy. This uses full Fourier arrays, unlike the CUDA vorticity
path. The velocity advection is evaluated in advective form as upstream.
"""
import numpy as np
from scipy import fft


def ft(a):
    return fft.fft2(a, norm="forward", workers=1)


def physical(a):
    return fft.ifft2(a, norm="forward", workers=1).real


def crop(z, n):
    k = n//2
    a = np.zeros((*z.shape[:-2],n,k+1), complex)
    a[..., :k,:k] = z[..., :k,:k]
    a[..., 1-k:,:k] = z[..., 1-k:,:k]
    return a


def lift(w):
    n = len(w)
    m, k = 3*n//2, n//2
    z = np.zeros((m,m), complex)
    z[:k,:k] = w[:k,:k]
    z[1-k:,:k] = w[1-k:,:k]
    z[:,1-k:] = z[(-np.arange(m))%m,k-1:0:-1].conj()
    z[0,0] = 0.
    return z


class Reference:
    def __init__(self, n, cells=2., nu=.001, axis=1):
        self.n = n
        self.m = m = 3*n//2
        self.delta = cells*2*np.pi/n
        self.nu = nu
        k = np.fft.ifftshift(np.arange(-m//2,m//2))
        x,y = np.meshgrid(k,k)
        self.freq = np.array([x,y])
        self.deriv = 1j*self.freq
        self.q = q = x*x+y*y
        self.inv = np.divide(1.,q,out=np.zeros_like(q,float),where=q>0)
        self.mask = np.maximum(abs(x),abs(y)) < n//2
        self.g = np.exp(-q*(1.5*self.delta)**2/24)
        f = -2.*np.exp(-q*self.delta**2/24)*(
            ((x==0) & (abs(y)==4)) if axis==1 else ((y==0) & (abs(x)==4)))
        self.force = np.zeros((4,m,m),complex)
        self.force[:2] = self.velocity(f)

    def velocity(self,w):
        dx,dy = self.deriv
        psi = w*self.inv
        return np.array([dy*psi,-dx*psi])

    def initial(self,w):
        state = np.zeros_like(self.force)
        state[:2] = self.velocity(lift(w))
        return state

    def compact(self,z):
        dx,dy = self.deriv
        omega = dx*z[1]-dy*z[0]
        return crop(omega,self.n),crop(z[2:],self.n)

    def explicit(self,z):
        """Compute the velocity-pressure and stress equations as separate terms."""
        vel, rst = z[:2],z[2:]
        u, r = physical(vel), physical(rst)
        grad = self.deriv
        du = physical(vel[:,None]*grad[None,:])
        d2u = physical(vel[:,None,None]*grad[None,:,None]*grad[None,None,:])
        # Full SGS stress tensor. The Leray projector removes its isotropic part.
        sigma = self.delta**2/12
        tau = sigma*np.einsum("ijyx,kjyx->ikyx",du,du)
        tau += sigma**2/2*np.einsum("ijlyx,kjlyx->ikyx",d2u,d2u)
        R = np.array([[r[0],r[1]],[r[1],-r[0]]])
        div_tau = (grad[None,:]*ft(tau+R)).sum(axis=1)
        adv = -(du*u[None,:]).sum(axis=1)
        mom = ft(adv)-div_tau
        mom -= self.freq*(self.freq*mom).sum(axis=0)*self.inv
        mom[:,0,0] = 0.

        # Matrix production with explicit traceless projection.
        S = .5*(du+du.swapaxes(0,1))
        A = np.einsum("ijyx,jkyx->ikyx",du,R)
        prod = A+A.swapaxes(0,1)
        trace_half = .5*(prod[0,0]+prod[1,1])
        prod[0,0] -= trace_half
        prod[1,1] -= trace_half
        lap_grad = physical(-self.q*grad[None,:]*vel[:,None])
        k = self.delta**6/6912 * (lap_grad**2).sum(axis=(0,1))
        # Keep the two filtered terms separate, as in the author's code.
        gen = physical(self.g*ft(prod[0])) + physical(self.g*ft(k*S[0]))
        adv_r = -(physical(grad[None,:]*rst[:,None])*u[None,:]).sum(axis=1)
        I = np.sqrt(2.*(du**2).sum(axis=(0,1)))
        stress = ft(adv_r+gen-.15*I*r)
        explicit = np.concatenate([mom,stress])*self.mask
        eta_u = (sigma**3/(4*self.delta))*np.mean((R**2).sum(axis=(0,1))**.25)
        eta_r = sigma**3*np.mean(I)
        return explicit, np.array([eta_u,eta_r])

    def probe(self,z):
        rhs, coeff = self.explicit(z)
        w, r = self.compact(rhs)
        return w, r, coeff

    def predict(self,w,steps,dt):
        z = self.initial(w)
        alpha = [0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.]
        beta = [0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257]
        gamma = [.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681]
        snapshots = []
        for t in range(steps):
            h = 0.
            for j in range(5):
                F,eta = self.explicit(z)
                h = F+self.force+beta[j]*h
                # Same stage-dependent operator on both sides of CN.
                G = -self.nu*self.q - np.repeat(eta,2)[:,None,None]*self.q**3
                G[:2] -= .1
                mu = .5*dt*(alpha[j+1]-alpha[j])
                z = (z+dt*gamma[j]*h+mu*G*z)/(1.-mu*G)
            snapshots.append(self.compact(z))
        return snapshots, self.probe(z)


def analytic_check():
    """Check source, coupling, sixth-order scales and the zero-mode convention."""
    ref = Reference(32)
    z = np.zeros_like(ref.force)
    w,stress,c = ref.probe(z)
    assert not w.any() and not stress.any() and not c.any()

    # A single shear wave w=cos(p*y) has zero advective curl. The k*Sxy
    # source is -sigma^6 p^4 cos^3(p*y)/8 before Gaussian smoothing.
    p = 3
    a = np.zeros((32,17),complex)
    a[p,0] = a[-p,0] = .5
    w,r,c = ref.probe(ref.initial(a))
    assert abs(w).max()<2.e-14 and abs(r[0]).max()<2.e-14
    base = -(ref.delta**2/12)**3*p**4/64
    assert abs(r[1,p,0]-3*base*ref.g[p,0])<1.e-18
    assert abs(r[1,3*p,0]-base*ref.g[3*p,0])<1.e-18
    mean = np.sqrt(2.)*np.mean(abs(np.cos(2*np.pi*p*np.arange(ref.m)/ref.m)))
    assert c[0]==0. and abs(c[1]-(ref.delta**2/12)**3*mean)<1.e-18

    # A spatially constant traceless stress can have nonzero entries even
    # though the trace vanishes. Neither advection nor drag acts when u=0.
    z[2,0,0], z[3,0,0] = 3.,4.
    w,r,c = ref.probe(z)
    assert abs(w).max()<1.e-12 and not r.any() and c[1]==0.
    assert abs(c[0]-ref.delta**5*50**.25/6912)<1.e-18
    # Curl of minus the divergence of a single stress mode.
    z[2,3,2], z[2,-3,-2] = .4,.4
    z[3,3,2], z[3,-3,-2] = .1j,-.1j
    w,r,c = ref.probe(z)
    assert abs(w[3,2]-(-12*.4-5*.1j))<1.e-13
    assert not r.any()


if __name__ == "__main__":
    analytic_check()
    print("passed zero field, shear source, stress feedback and damping checks")
