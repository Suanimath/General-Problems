"""CPU audit only. Full complex Fourier grid and direct physical fluxes.

Independent of CuPy, the host batch solver, and its harmonic NGM factorization.
A field has spatial axes (y,x); its stored rFFT omits the negative x modes.
"""
import numpy as np
from scipy import fft


def transform(v):
    return fft.fft2(v, norm="forward", workers=1)


def physical(z):
    return fft.ifft2(z, norm="forward", workers=1).real


def lift(w):
    """Restore Hermitian partners and zero-pad, retaining |k_i| < N/2."""
    n = len(w)
    m, k = 3*n//2, n//2
    z = np.zeros((m, m), dtype=np.complex128)
    z[:k, :k] = w[:k, :k]
    z[1-k:, :k] = w[1-k:, :k]
    z[:, 1-k:] = z[(-np.arange(m)) % m, k-1:0:-1].conj()
    z[0, 0] = 0.
    return z


def restrict(z, n):
    k = n//2
    w = np.zeros((n, k+1), dtype=np.complex128)
    w[:k, :k] = z[:k, :k]
    w[1-k:, :k] = z[1-k:, :k]
    w[0, 0] = 0.
    return w


class Reference:
    def __init__(self, n, model, cells=2., nu=.001, axis=1, scale_invariant=True):
        if model not in ("dynamic", "sdmm2"):
            raise ValueError(model)
        self.mixed = model == "sdmm2"
        self.n = n
        self.m = m = 3*n//2
        self.d = 2*np.pi*cells/n
        self.scale_invariant = scale_invariant
        freq = np.arange(-m//2, m//2)
        k = np.fft.ifftshift(freq)
        x, y = np.meshgrid(k, k)
        self.grad = 1j*np.array([x,y])
        q = x*x+y*y
        self.inv = np.divide(1., q, out=np.zeros_like(q, float), where=q>0)
        self.visible = (np.maximum(abs(x), abs(y)) < n//2) & (q>0)
        self.test = (q <= (n//2)**2) * np.exp(-(2*self.d)**2*q/24)
        self.decay = nu*q+.1
        self.force = -2.*np.exp(-self.d**2*q/24)*(
            ((x == 0) & (abs(y) == 4)) if axis == 1
            else ((y == 0) & (abs(x) == 4)))

    def level(self, z, d):
        """Positive left-hand advection J, Leith divergence F, NGM4 SGS P."""
        d1 = self.grad
        # The paper uses laplacian(psi)=omega, u=(-psi_y, psi_x).
        psi = -self.inv*z
        u = np.array([-d1[1]*psi, d1[0]*psi])
        grad_w = physical(d1*z)
        adv = (physical(u)*grad_w).sum(axis=0)
        visc = grad_w * np.linalg.norm(grad_w, axis=0)
        J = transform(adv)
        F = (d1*transform(visc)).sum(axis=0)
        P = np.zeros_like(J)
        if self.mixed:
            # Evaluate the two tensor contractions in eq. (15) before
            # differentiation. All four Cartesian Hessian entries are used.
            d2 = d1[:, None]*d1[None, :]
            du = physical(u[:,None]*d1[None,:])
            ddu = physical(u[:,None,None]*d2[None,:,:])
            ddw = physical(z*d2)
            flux = -(d*d/12)*(du*grad_w).sum(axis=1)
            flux -= (d**4/288)*(ddu*ddw).sum(axis=(1,2))
            P = (d1*transform(flux)).sum(axis=0)
        return np.asarray([J,F,P])*self.visible

    def nonlinear(self, z):
        J,F,P = self.level(z, self.d)
        Jt,Ft,Pt = self.level(z*self.test, 2*self.d)
        # Use physical-space means independently of the GPU rFFT dot products.
        L = physical(Jt - self.test*J)
        # Fit C_l^3 to the two dimensional fluxes, then convert back to
        # b=(C_l*d)^3. This evaluates the scale ratio independently of CUDA.
        dim = self.d**3 if self.scale_invariant else 1.
        wide = (2*self.d)**3 if self.scale_invariant else 1.
        M = physical(wide*Ft - self.test*(dim*F))
        H = physical(Pt - self.test*P)
        mm = np.mean(M*M)
        hh = np.mean(H*H)
        coeff = np.mean(L*M)/mm if mm else 0.
        b = coeff*dim
        a = np.mean((L-coeff*M)*H)/hh if hh else 0.
        return -J + b*F + a*P, np.array([b,a])

    def predict(self, w, steps, dt):
        """Return first nonlinear RHS, initial coefficients and final rFFT."""
        z = lift(w)
        alpha = [0., .1496590219993, .3704009573644, .6222557631345,
                 .9582821306748, 1.]
        beta = [0., -.4178904745, -1.192151694643, -1.697784692471, -1.514183444257]
        gamma = [.1496590219993, .3792103129999, .8229550293869,
                 .6994504559488, .1530572479681]
        for step in range(steps):
            accum = 0.
            for j in range(5):
                rhs, coeff = self.nonlinear(z)
                if step == 0 and j == 0:
                    initial = restrict(rhs, self.n), coeff
                accum = rhs + self.force + beta[j]*accum
                lin = (alpha[j+1]-alpha[j])*(dt/2)*self.decay
                z = ((1.-lin)*z+gamma[j]*dt*accum)/(1.+lin)
        return *initial, restrict(z,self.n)


def analytic_check():
    """Check signs and factors on one non-collinear Fourier pair."""
    n = 32
    ref = Reference(n, "sdmm2")
    p = np.array([2,3])
    q = np.array([4,-1])
    k = p+q
    w = np.zeros((n, n//2+1), complex)
    w[p[1],p[0]] = .5
    w[q[1],q[0]] = -.5j
    z = lift(w)
    J,F,P = ref.level(z,ref.d)
    cross = p[0]*q[1]-p[1]*q[0]
    advection = cross*(1./(q@q)-1./(p@p))*(-.25j)
    h = -ref.d**2*(p@q)/12.
    sgs = advection*(h+.5*h*h)
    assert abs(-J[k[1],k[0]]-advection)<1.e-14
    assert abs(P[k[1],k[0]]-sgs)<1.e-14
    grad_norm = np.linalg.norm(physical(ref.grad*z),axis=0)
    assert abs(np.vdot(z,F).real + np.mean(grad_norm**3))<2.e-12
    # Equal absolute wavenumbers, adjacent modes just inside/outside the disk.
    assert ref.test[0,16] > 0 and ref.test[1,16] == 0
    assert ref.test[11,11] > 0 and ref.test[12,11] == 0
    assert ref.visible[12,11] and not ref.visible[0,16]
    assert abs(ref.test[4,3] - np.exp(-25*(2*ref.d)**2/24)) < 1.e-15
    result, coeff = ref.nonlinear(np.zeros_like(z))
    assert not result.any() and not coeff.any()


if __name__ == "__main__":
    analytic_check()
    print("passed analytic triad, gradient work, cutoff and zero-state checks")
