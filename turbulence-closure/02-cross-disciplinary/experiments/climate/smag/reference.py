"""Independent full-spectrum, Cartesian CPU reference for static Smagorinsky.

No imports from the solver, CuPy, or its frequency tables. The state in this
file is Cartesian velocity with a Leray projection; smag.py evolves vorticity.
"""
import numpy as np
from scipy import fft


def fft2(a):
    return fft.fft2(a, norm="forward", workers=1)


def real(a):
    return fft.ifft2(a, norm="forward", workers=1).real


def compact(z,n):
    k = n//2
    a = np.zeros((n,k+1), complex)
    a[:k,:k] = z[:k,:k]
    a[1-k:,:k] = z[1-k:,:k]
    a[0,0] = 0.
    return a


class Cartesian:
    def __init__(self, n, model="smag", cells=2., nu=.001, axis=1):
        if model not in ("smag","smag21"):
            raise ValueError(model)
        self.discrete = model=="smag"
        self.n, self.m, self.nu = n, 3*n//2, nu
        self.cs = {32:.23,64:.22,128:.18}[n]
        self.h = 2*np.pi/n
        f = np.fft.ifftshift(np.arange(-self.m//2,self.m//2))
        x,y = np.meshgrid(f,f)
        self.k = np.stack((x,y))
        self.d = 1j*self.k
        self.q = q = x*x+y*y
        self.iv = np.divide(1.,q,out=np.zeros_like(q,float),where=q>0)
        self.band = (np.maximum(abs(x),abs(y)) < n//2) & (q>0)
        drive = ((x==0)&(abs(y)==4)) if axis==1 else ((y==0)&(abs(x)==4))
        self.force = self.to_uv(-2.*drive*np.exp(-(self.h*cells)**2*q/24.))

    def to_uv(self,w):
        return np.stack((self.d[1],-self.d[0]))*(w*self.iv)

    def initial(self,w):
        m, k = self.m, self.n//2
        z = np.zeros((m,m),complex)
        z[:k,:k] = w[:k,:k]
        z[1-k:,:k] = w[1-k:,:k]
        z[:,1-k:] = z[(-np.arange(m))%m,k-1:0:-1].conj()
        return self.to_uv(z)

    def curl(self,v):
        return compact(self.d[0]*v[1]-self.d[1]*v[0],self.n)

    def explicit(self,v):
        # Assemble all four symmetric strain entries, even though tr S = 0.
        derivative = v[:,None]*self.d[None,:]
        strain = .5*(derivative+derivative.swapaxes(0,1))
        S = real(strain)
        rate = np.sqrt(2.*np.einsum("ijyx,jiyx->yx",S,S))
        visc = (self.cs*self.h)**2*rate
        if self.discrete:  # Eq. (23): nu_t times div(S), in that order.
            closure = fft2(visc*real((self.d[None,:]*strain).sum(axis=1)))
        else:              # Eqs. (21)-(22): div(nu_t S).
            closure = (self.d[None,:]*fft2(visc*S)).sum(axis=1)
        advection = -(real(derivative)*real(v)[None,:]).sum(axis=1)
        rhs = fft2(advection)+closure
        projected = rhs-self.k*(self.k*rhs).sum(axis=0)*self.iv
        return projected*self.band

    def predict(self,w,steps,dt):
        v = self.initial(w)
        alpha = [0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.]
        beta = [0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257]
        gamma = [.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681]
        output = []
        for step in range(steps):
            h = 0.
            for j in range(5):
                rhs = self.explicit(v)
                if step==j==0:
                    first = self.curl(rhs)
                h = rhs+self.force+beta[j]*h
                mu = .5*dt*(alpha[j+1]-alpha[j])
                diffusion = self.nu*self.q+.1
                v = (v+dt*gamma[j]*h-mu*diffusion*v)/(1.+mu*diffusion)
            output.append(self.curl(v))
        return first,output


def shear_check():
    # u=sin(p y)/p, w=-cos(p y). Only the eddy viscosity can affect w.
    # For eq. (23) the curl is .5*d_y(nu_t*d_y w); for eq. (21) it
    # is .5*d_yy(nu_t*w). Evaluate each Fourier coefficient by quadrature.
    n,p = 32,3
    w = np.zeros((n,n//2+1),complex)
    w[p,0] = w[-p,0] = -.5
    outputs = []
    for model in ("smag","smag21"):
        ref = Cartesian(n,model)
        y = 2*np.pi*np.arange(ref.m)/ref.m
        nu_t = (.23*2*np.pi/n)**2*abs(np.cos(p*y))
        z = ref.initial(w)
        actual = ref.curl(ref.explicit(z))
        check = np.zeros_like(w)
        for j in range(1-n//2,n//2):
            phase = np.exp(-1j*j*y)
            if model=="smag":
                check[j,0] = .5j*j*p*np.mean(phase*nu_t*np.sin(p*y))
            else:
                check[j,0] = .5*j**2*np.mean(phase*nu_t*np.cos(p*y))
        np.testing.assert_allclose(actual,check,atol=3.e-16,rtol=2.e-13)
        assert actual[p,0].real>0.
        assert not np.any(ref.explicit(0*z))
        outputs.append(actual[p,0].real)
    assert outputs[1]>1.5*outputs[0]
    return outputs


if __name__=="__main__":
    print("single shear eq. (23) and eq. (21)",shear_check())
