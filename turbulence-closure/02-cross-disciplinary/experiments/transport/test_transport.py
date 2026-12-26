"""No field data needed. Uses fitted scalars under fit/ and ring_fit/."""
import numpy as np
import pytest
from law import DT,NU,SOURCES,SIZES,METHODS,MULTISTEP,Model,split,scalar,grid
from profile_fit import coefficients,check
from direct import fixture,diagnostic
from transfer import jacobian


@pytest.mark.parametrize("scheme",MULTISTEP)
def test_polynomial(scheme):
    a,b=MULTISTEP[scheme]
    assert np.sum(a)==1
    idx=-np.arange(4)
    for i in range(1,5):
        assert a@idx**i+i*b@idx**(i-1)==1
    assert np.max(abs(np.roots(np.polydiv(np.r_[1,-a],[1,-1])[0])))<.96
    for z in np.linspace(.001,.67,51):
        assert np.max(abs(np.roots(np.r_[1,-a-1j*z*b])))<=1.+1.e-13


@pytest.mark.parametrize("scheme",MULTISTEP)
def test_history_with_projection(scheme):
    """A radial correction must propagate to the history of the next three updates."""
    a,b=MULTISTEP[scheme]
    c=-np.cumsum(a[:0:-1])[::-1]
    rng=np.random.default_rng(5)
    V=np.zeros((3,32),complex)
    E=np.exp(-.03*rng.uniform(size=32))
    w=rng.normal(size=32)+1j*rng.normal(size=32)
    eq=rng.uniform(size=32)
    hist=[]
    for t in range(80):
        Y=.015*(rng.normal(size=32)+1j*rng.normal(size=32))
        hist=[(w,Y),*hist[:3]]
        d=E*(b[0]*Y+V[0]) if t>=3 else E*Y
        new=eq+E*(w-eq)+d
        if t>=3:
            expected=eq+sum(E**(j+1)*(a[j]*(x-eq)+b[j]*y)
                            for j,(x,y) in enumerate(hist))
            np.testing.assert_allclose(new,expected,atol=1.e-14,rtol=1.e-14)
        r=.814 if t%9==5 else 1.
        d+=(r-1.)*new
        V=c[:,None]*d+E*(b[1:,None]*Y+np.vstack([V[1:],np.zeros(32)]))
        w=r*new


def test_directional_fit():
    rng=np.random.default_rng(52)
    w=rng.normal(size=(19,7))
    j=rng.normal(size=w.shape)+.7*w
    x=rng.uniform(.5,1.,size=w.shape[1])
    d=rng.uniform(-.03,3.,size=w.shape[1])
    other=(x-1)*j-d*w
    data=np.array([w*w,w*w,-w*other,-w*other,other*other,j*j,j*other,j*w,w*w]).sum(axis=1)
    g,a=coefficients(data,"joint")
    np.testing.assert_allclose(g,x,atol=2e-14)
    np.testing.assert_allclose(a,d,atol=2e-14)
    assert abs(check(data,g,a)["residual"])<1e-12
    zero=np.zeros_like(data)
    g,a=coefficients(zero,"joint")
    assert np.all(g==1.) and np.all(a==0.)
    data[6]=1000.
    g,a=coefficients(data,"joint")
    assert np.all(g==1.) and np.min(a)>=-.05


@pytest.mark.parametrize("src",SOURCES)
@pytest.mark.parametrize("n",SIZES)
def test_parameters(src,n):
    q=grid(n)[2]
    for m in METHODS:
        p=Model(m,120)
        g,d=split(src,n,p)
        assert np.all((.5<=g)&(g<=1.))
        assert np.all(d>=-.05) and np.max(g)==1.
        b=scalar(src,n,p)
        assert np.all((b.clock>0.)&(b.clock<=1.))
        assert np.max(b.clock*(DT[src]/p.k)*np.sqrt(q))<=p.cap+1.e-13
        assert np.min(b.decay)>0
        assert np.all(b.decay>=b.clock*.05)
        assert np.count_nonzero(b.force)==1+int(src=="kf")
        if m in ("line","ring","joint"):
            gain,extra=split(src,n,Model(m,120,angular=True))
            assert np.min(extra)>=-.05 and np.max(abs(extra-d))>.01
            np.testing.assert_array_equal(g,gain)
        if m=="jh":
            power=abs(fixture(n,8)/grid(n)[-1])**2*(1+(grid(n)[0]>0))
            K=n//2
            lam=np.sqrt((power*q*q).sum())/(K**6*(1.-.95/np.log(K)))
            mu=.95*(power*q).sum()/power.sum()
            net=-b.decay+b.clock*(d+lam*q*(mu-q))
            np.testing.assert_allclose(net,-b.clock*(.1+NU[src]*q+lam*q*(q-mu)),atol=1e-14)


@pytest.mark.parametrize("mapping",["clock","advection","symmetric"])
@pytest.mark.parametrize("src",SOURCES)
def test_modified_conservation(mapping,src):
    n=64
    x,y,q,iq,_,g=grid(n)
    p=Model("joint",48,cap=.08,mapping=mapping)
    op=scalar(src,n,p)
    w=fixture(n,917)/g
    B=op.gain*jacobian(op.sigma*w,n)
    z=(1.+(x>0))*op.guard*(B*w.conj()).real
    assert abs(z.sum())<1.e-13 and abs(np.sum(z*iq))<1.e-13


def test_transform_accounting():
    base=Model("joint",128)
    assert base.fft_count(64,0)==0
    assert base.fft_count(64,60)==5*(128*60+9)
    assert Model("line",128,every=4).fft_count(64,1)==5*137+4*(13+31)
    assert Model("line",128).fft_count(64,1)==9*137
    assert Model("line",128,scheme="rk4").fft_count(64,1)==9*4*128
    assert Model("ngm6",128).fft_count(64,1)==19*137
    assert Model("ring",128,every=4).fft_count(128,1)>5*137+4*(13+31)
    with pytest.raises(ValueError):
        Model("joint",127)
    with pytest.raises(ValueError):
        Model("flux",64,every=4)


@pytest.mark.parametrize("scheme",[*MULTISTEP,"rk4"])
@pytest.mark.parametrize("src",SOURCES)
def test_exact_shear(src,scheme):
    n=32
    p=Model("joint",32,scheme=scheme)
    x=np.zeros((n,n//2+1),complex)
    op=scalar(src,n,p)
    g=grid(n)[-1]
    wave=op.force!=0.
    x[wave]=-.25
    end,rescaled=diagnostic(src,p,x,p.k)
    e=np.exp(-DT[src]*op.decay)
    target=e*x+g*(1.-e)*op.force/op.decay
    assert not rescaled
    np.testing.assert_allclose(end[-1],target,atol=2e-13,rtol=1e-13)


@pytest.mark.parametrize("scheme",MULTISTEP)
def test_time_order(scheme):
    x=fixture(32,391)
    def run(k):
        y,n=diagnostic("case1",Model("joint",k,cap=0.,guard=False,scheme=scheme),x,k)
        return y[-1]
    a,b,c,d=(run(k) for k in (32,64,128,256))
    e=np.array([np.linalg.norm(r-d) for r in (a,b,c)])
    assert np.min(e[:-1]/e[1:])>11.

def test_angular_two_budgets():
    from angular import fit,evaluate
    rng=np.random.default_rng(173)
    k=16
    i,j=np.indices((k,k))
    iq=1./np.maximum(1,i*i+j*j)
    mask=(j<=i)&(i>0)
    w=rng.uniform(1.,2.,(50,k,k))*mask
    v=rng.normal(size=w.shape)*mask
    m=-.25*v-(.4+.05*i*i*iq)*w
    a=np.stack((w*w,w*w,-w*m,-w*m*iq,m*m,v*v,m*v,v*w,w*w)).mean(axis=1)
    par=fit(a)
    orig=evaluate(a,par,False)
    new=evaluate(a,par,True)
    assert orig["max_layer_E"]>1.e-5
    assert new["max_layer_E"]<2.e-14 and new["changed"]==0
    assert new["max_layer_Z"]<2.e-14 and new["error2"]<orig["error2"]


def test_pre_projection_and_observation_limits():
    p=Model("visible",4,cap=0.,guard=True)
    with pytest.raises(ArithmeticError,match="before projection"):
        diagnostic("kf",p,10.*fixture(32,300),1)
    with pytest.raises(ArithmeticError,match="100 times"):
        diagnostic("kf",p,.01*fixture(32,300),4)
