"""Does not access test, validation or simulation archives."""
import numpy as np
import pytest
from reference import Grid,quadratic,predict,weights


def field(n=64):
    g=Grid(n)
    y=np.fft.rfft2(np.random.default_rng(n).normal(size=(n,n)),norm="forward")
    y[0,0]=0.
    y[0,3]=-.73+1.2j
    y[1,0]=y[-1,0]=1.05
    return g.project(y)


def test_probabilistic_weights():
    # Deterministic Gauss-Hermite quadrature of the constrained least-squares problem.
    samples,w=np.polynomial.hermite.hermgauss(40)
    for var in (.0001,.015,.1,1.,4.):
        x=np.sqrt(2.*var)*samples
        grid=np.array([1.])
        a=3.1
        M,alpha=weights(grid,2*var,1.,a,"gaussian")
        opt=np.dot(w,x*np.sin(x))/np.dot(w,x*x)
        assert M[0]**2==pytest.approx(min(opt,np.sqrt(.85/var)/a),abs=1.e-13)
        assert (a*np.sqrt(var)*M[0]**2)**2<=.85*(2*alpha[0]-1)/alpha[0]**2+1.e-13


def matrix(d,c,x,alpha):
    x0,w=np.eye(2)
    y=((1-d)*x0+2j*x*w)/(1+d)
    gap=(x0-2*w+y)*c/2
    return np.stack([w+alpha*gap,y+(alpha-1)*gap])


def test_schur():
    for d in (0.,1.e-4,.2,2.,400.,1.e6):
        for c in (.001,.01,.05):
            for a in np.linspace(.5,1.,11):
                q=np.sqrt(.85*(2*a-1))/a
                for x in (0.,q*.25,-q*.8,q):
                    assert max(abs(np.linalg.eigvals(matrix(d,c,x,a))))<=1.+1.e-13
    assert max(abs(np.linalg.eigvals(matrix(0.,.025,1.5,1.))))>1.1


def test_symmetric_bracket():
    g=Grid(64)
    w=field()/g.g
    M,_=weights(g.q,g.dot(w,w*g.iq),.031,4.,"gaussian")
    p=M*quadratic(w*M,np.zeros_like(w),128)
    assert np.ptp(M)>.3
    assert abs(g.dot(p,w))<1.e-12
    assert abs(g.dot(p,w*g.iq))<1.e-12
    y=M*M*quadratic(w,np.zeros_like(w),128)
    assert abs(g.dot(y,w))>1.e-6


@pytest.mark.parametrize("model",["fast","line","balance","visible","jh","ngm6","ngm4","leith"])
def test_reference(model):
    v=field()
    g=Grid(len(v))
    dt=1./96
    initial,seq,f=predict(v,8,dt,model)
    assert np.isfinite(initial).all() and np.isfinite(seq).all()
    assert np.array_equal(seq[0],v)
    for a,b in ((1.,1.),(g.iq,.25)):
        q=[np.sqrt(g.dot(x/g.g,x/g.g*a)) for x in seq]
        fade=np.exp(-dt*(.1+.001))
        grow=(1.-fade)*np.sqrt(8.)/.101
        assert np.all(q[1:]<=fade*np.array(q[:-1])+b*grow+1.e-12)
    assert f.min()>0.
