"""Cross-check exterior impedance and both fluxes without reference to a DNS trajectory."""
from fractions import Fraction
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.special import kv
from line_model import Shells,geometry,build,estimate,dual


def chain(s,n,ground=False):
    i=np.arange(s.K,n+1,dtype=float)
    # Assemble the actual tridiagonal chain, with a prescribed potential at K-1.
    matrix=np.zeros((3,len(i)))
    matrix[0,1:]=-s.g(i[:-1])
    matrix[2,:-1]=-s.g(i[:-1])
    matrix[1]=s.load(i)+s.g(i-1)+s.g(i)
    if not ground:
        matrix[1,-1]-=s.g(n)
    drive=s.g(s.K-1)*(i==s.K)
    v=solve_banded((1,1),matrix,drive)
    return i,v,(1.-v[0])*s.g(s.K-1)


@pytest.mark.parametrize("n,nu",[(32,.001),(64,.001),(128,.00005),(64,.005)])
def test_conservation_and_enclosure(n,nu):
    s=Shells(.145,1.21,nu,n//2)
    center,theta,l,u,end=s.exact()
    assert 0.<theta<=1./(s.c*s.K**2)
    lo0=0.;hi0=s.g(s.K-1)
    for j in (s.K,s.K+1,2*s.K,end):
        lo,hi=s.bracket(j)
        assert lo0<=lo*(1+2e-14) and lo<=center*(1.+1e-13)
        assert hi0>=hi*(1-2e-14) and hi>=center*(1.-1e-13)
        lo0,hi0=lo,hi
        for ground in (True,False):
            i,v,Y=chain(s,j,ground)
            assert np.isclose(Y,hi if ground else lo,rtol=3.e-12)
            assert np.all((v>0)&(v<1))
            active=s.load(i)*v
            leak=s.g(j)*v[-1] if ground else 0.
            assert np.isclose(active.sum()+leak,Y,rtol=3.e-12)
            # The open truncation has a nonzero end potential. Do not drop it.
            heat=(active/i**2).sum()+leak/(j+1)**2
            assert np.isclose(heat,Y/(s.K-1)**2-2.*s.D*(1-(0. if ground else v[-1])),rtol=2.e-11)
    assert abs(hi-lo)/center<=2.e-14
    i,v,Y=chain(s,end)
    assert np.isclose(theta,np.sum(v*s.load(i)/(s.c*i*i))/Y,rtol=3.e-11)


def test_telescope_algebra():
    h=11
    D=Fraction(7,50)
    U=[Fraction(1,j+1) for j in range(12)]+[0]
    G=[2*D/(Fraction(1,j*j)-Fraction(1,(j+1)**2)) for j in range(h,h+len(U)-1)]
    F=[g*(a-b) for g,a,b in zip(G,U[:-1],U[1:],strict=True)]+[0]
    flux=sum((F[i]-F[i+1])/((h+i+1)**2) for i in range(len(G)))
    assert flux==F[0]/(h*h)-2*D*U[0]


def test_continuum_direct():
    for s in (Shells(.175,1.26,.00005,64),Shells(.12,1.1,.001,16)):
        h=s.K-.5
        A,t=s.continuum(h)
        p=np.sqrt(1.+s.drag/s.D)
        mu=np.sqrt(s.c*s.nu/s.D)
        def integral(r):
            density=lambda k:(s.drag+s.c*s.nu*k*k)*kv(p,mu*k)/(s.c*k*k)**r
            return quad(density,h,np.inf,epsabs=1.e-12)[0]/(h*kv(p,mu*h))
        assert np.isclose(integral(0),A,rtol=1.e-10)
        assert np.isclose(integral(1),A*t,rtol=2.e-10,atol=1.e-15)


def test_visible_only_fit():
    K=32
    a,b,iq=geometry(K)
    w=((a>=b)&(a>0))/(1.+a*a+b*b)**1.6
    # Internal transfer chosen so every interface gives the same D.
    ref=Shells(.2,1.3,.001,K)
    y=w.sum(axis=1)[1:]/np.arange(1,K)
    f=-ref.g(np.arange(1,K-1))*np.diff(y)
    v=np.r_[0,-np.diff(np.r_[0,f,0])]
    fit,d,z=build(w,v,ref.nu)
    assert np.isclose(fit.shells.D,ref.D)
    assert np.isclose(fit.weights.sum(),1.)
    assert (fit.weights[:3*K//4]==0).all()
    assert not np.any(d["outward"]<0)
    U=d["paired"][:,None]*w
    assert np.isclose(U.sum(),np.sum(d["outward"][:,None]*w))
    assert np.isclose((U*iq).sum(),z["theta"]*U.sum())
    assert d["paired"].min()>=-.05 and d["paired"][0]==0.
    with pytest.raises(ArithmeticError):
        estimate(w,-v,.001)
    with pytest.raises(ValueError):
        dual(w,d["outward"],1./K)
    with pytest.raises(ValueError):
        ref.bracket(31)
    with pytest.raises(ValueError):
        Shells(-1.,1.,1.,K)


def test_active_harmonics():
    # Left invariants of the infinite conservative interior generator.
    s=Shells(.2,1.2,.0001,32)
    for j in range(2,65):
        a=np.arange(j-1,j+2,dtype=float)
        flow=np.array([s.g(j-1),-s.g(j-1)-s.g(j),s.g(j)])/j
        assert abs(flow.sum())<1.e-11
        assert abs(flow@(1./a**2))<1.e-15
