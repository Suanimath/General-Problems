"""Offline synthetic certification. The reference is a direct noncyclic integer-index sum."""
import numpy as np

from slot import euler


class Counts:
    def __init__(self,k,batch):
        self.g = 3*k
        self.b = batch
        self.passes = []

    def __getattr__(self,key):
        def call(x,*,axis,**kw):
            g = self.g
            complex_line = key in {"fft","ifft"}
            assert x.shape[-2:] == (g,g if key=="rfft" else g//2+1)
            assert axis == (-2 if complex_line else -1)
            lines = int(np.prod(x.shape[:-2]))*x.shape[-1 if complex_line else -2]
            assert lines==2*self.b*(g//2+1 if complex_line else g)
            self.passes.append((key,lines))
            return getattr(np.fft,key)(x,axis=axis,**kw)
        return call

    def total(self):
        assert [key for key,_ in self.passes]==["ifft","irfft","rfft","fft"]
        return dict(self.passes)


def complete(a):
    return np.concatenate((a[...,::-1,:0:-1].conj(),a),axis=-1)


def direct(a):
    psi = complete(a)
    k = len(psi)//2
    i = np.arange(-k,k+1)
    x,y = i[None,:],i[:,None]
    q2 = x*x+y*y
    # Direct -u.grad(omega), independent of the stress identity.
    om = q2*psi
    X,Y = 1j*x*psi,1j*y*psi
    r,A,B = np.zeros((3,*psi.shape),complex)
    def clip(p):
        return slice(max(p,0),2*k+1+min(p,0))
    for iy,ix in np.argwhere(psi!=0):
        px,py = int(ix-k),int(iy-k)
        dst = clip(py),clip(px)
        src = clip(-py),clip(-px)
        r[dst] += psi[iy,ix]*(py*x[:,src[1]]-px*y[src[0],:])*om[src]
        A[dst] += X[iy,ix]*X[src]-Y[iy,ix]*Y[src]
        B[dst] += X[iy,ix]*Y[src]
    return r[:,k:],np.stack((A[:,k:],B[:,k:]))


def field(k,rng):
    a = rng.normal(size=(2,2*k+1,k+1))
    z = (a[0]+1j*a[1])/(2*k+1)
    z[:k,0] = z[:k:-1,0].conj()
    z[k,0] = 0.
    return z


def impulse(k,*items):
    a = np.zeros((2*k+1,k+1),complex)
    for x,y,val in items:
        if x<0:
            x,y,val = -x,-y,np.conj(val)
        a[y+k,x] = val
        if not x:
            a[k-y,x] = np.conj(val)
    return a


def boundary(k):
    c,d = 1+.75j,-.4+1.25j
    return [impulse(k,(k,1,c)),impulse(k,(1,k,d)),impulse(k,(k,k,c)),
            impulse(k,(k,-k,d)),impulse(k,(k,0,c),(0,k,d),(k,k,1j)),
            impulse(k,(k,1,c),(k,k-1,d),(1,k,c),(k-1,k,d)),
            impulse(k,(-k,1,c),(-2,-k,d),(k,0,d),(0,k,c))]


def invariants(a,r):
    k = a.shape[-1]-1
    x = np.arange(-k,k+1)**2
    psi,R = complete(a),complete(r)
    om = np.add.outer(x,x)*psi
    return [float(abs(np.vdot(u,R).real)/(np.linalg.norm(u)*np.linalg.norm(R))) for u in (psi,om)]


def test(k):
    rng = np.random.default_rng(285000+k)
    a = field(k,rng)
    x,y = np.arange(k+1)[None,:],np.arange(-k,k+1)[:,None]
    shifted = a*np.exp(1j*(x*.43-y*.227))
    trials = np.stack([a,shifted,*boundary(k)])
    expected = [direct(z) for z in trials]
    r = np.stack([t[0] for t in expected])
    ab = np.stack([t[1] for t in expected],axis=1)
    uncorrected = euler(trials,corrected=False)[0]
    # The uncorrected interior already agrees, but each one-mode witness aliases.
    np.testing.assert_allclose(uncorrected[:,1:-1,:-1],r[:,1:-1,:-1],atol=3.e-12*k**4,rtol=1.e-11)
    alias = abs(uncorrected-r)
    assert alias[2].max()>0.1 and alias[3].max()>0.1
    assert np.max(abs(r[2:6]))<1.e-9
    levels = []
    for raw in (False,True):
        count = Counts(k,len(trials))
        actual,values = euler(trials,raw=raw,fft=count)
        bill = count.total()
        assert np.isfinite(actual).all() and np.isfinite(values).all()
        err = np.max(abs(actual-r),axis=(-2,-1))
        err_ab = np.max(abs(values-ab),axis=(0,2,3))
        # Isolated exact-zero RHS can involve components of size O(K^4).
        scale = k*k*np.max(abs(ab),axis=(0,2,3))
        scale = np.maximum(scale,np.max(abs(r),axis=(1,2)))
        assert np.all(err<4.e-12*np.maximum(scale,1.)), (k,raw,err,scale)
        assert np.all(err_ab<4.e-12*np.maximum(1.,scale/k**2)), (k,raw,err_ab)
        residual = invariants(a,actual[0])
        assert max(residual)<1.e-12
        levels.append((max(err[:2]),max(err_ab),max(residual)))
    u,v,m = np.max(levels,axis=0)
    per = {tag:n//len(trials) for tag,n in bill.items()}
    print(f"K={k:2d} cases={len(trials)} max|R|={abs(r[0]).max():.8g} "
          f"bare={alias[:2].max():.4g} fixed={u:.4g} "
          f"stress_all={v:.4g} relative_EZ={m:.4g} lines={per}")


if __name__=="__main__":
    for size in (3,5,8,16,32):
        test(size)
    print("OK")
