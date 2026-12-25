from trial import *
from metric import differential,residual
from verify import field,pupil
def validate():
    a=chart(np.zeros(8),1,1,gap=.03)
    Q=Chart(a,'C').jac
    R=differential(a,ref,Q)
    expected=0.
    for h in (0,7,14,21):
        r=field(a,h,pupil(ref)[1],8,8,.5)
        expected+=(r['area']*1000/(4*5000*51.01)+1)*(r['rms_um']/1000)**2
        if h: expected+=.01/(6*51.01)*(np.dot(r['center'],r['center'])-h*h)**2
    z=residual(a,ref)
    np.testing.assert_allclose(z@z,expected,atol=1e-12,rtol=0)
    for i,q in enumerate(Q.T):
        d=np.outer(q,[1e-8,0,0,0])
        est=(residual(a+d,ref)-residual(a-d,ref)).real/2e-4
        np.testing.assert_allclose(est,R[:,i],atol=1e-8,rtol=1e-6)
if __name__=='__main__':
    validate()
    experiment(Path('T03'),'ACDE',range(411,416))
