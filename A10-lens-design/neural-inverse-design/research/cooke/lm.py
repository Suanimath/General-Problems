"""Small bounded nonlinear least squares. No derivatives from the scoring package."""
import numpy as np

def bounded(x,H,g,u):
    """Reduced active sets after each violation, Marquardt diagonal."""
    diag=np.diag(H)
    D=np.maximum(diag,1e-9*max(diag.max(),1.e-30)+1.e-30)
    A=H+np.diag(u*D)
    feasible=((x<=-.1)&(g>0))|((x>=.1)&(g<0))
    d=np.zeros(5)
    for _ in range(6):
        free=~feasible
        if not free.any():break
        if free.all():
            d=np.linalg.solve(A,-g)
        else:
            d[free]=np.linalg.solve(A[np.ix_(free,free)],(-g-H@d)[free])
        bad=free&(abs(x+d)>.1)
        if not bad.any(): break
        feasible|=bad
        d[bad]=np.sign((x+d)[bad])*.1-x[bad]
        d[~feasible]=0.
    return np.clip(x+d,-.1,.1)-x

def optimize(m,x,steps=100,mu=.01,rtol=1.e-12,base=None):
    """Lazy reevaluation of the derivative after an accepted value trial."""
    x=np.array(x,dtype=float)
    trials=0
    prev=np.inf
    status='limit'
    for i in range(steps):
        r,J=base if i==0 and base is not None else m.evaluate(x,True)
        if r is None:
            return dict(x=x,merit=None,nj=i+1,nr=trials,status='domain')
        value=r@r
        H,g=J.T@J,J.T@r
        nu=2.
        for _ in range(24):
            d=bounded(x,H,g,mu)
            if np.max(abs(d))<2.e-14:break
            y=np.clip(x+d,-.1,.1)
            val=m.phi(y); trials+=1
            if val<value:
                pred=-d@(2*g+H@d)
                rho=(value-val)/pred if pred>0 else .5
                mu=max(1.e-14,mu*max(1./3,1.-(2*rho-1.)**3))
                x=y
                break
            mu*=nu
            nu*=2.
        else:
            status='rejected'
            break
        if np.max(abs(d))<2.e-14:
            status='stalled'
            break
        prev,value=value,val
        if prev-value<=rtol*prev:
            status='small'
            break
    return dict(x=x,merit=value,nj=i+1,nr=trials,status=status)
