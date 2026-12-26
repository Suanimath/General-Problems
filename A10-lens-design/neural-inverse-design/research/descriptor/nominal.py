"""No-clipping optical residuals on the *original* lattice.
Six edge auxiliaries, absolute image distance and focal penalty are included.
Reject ray events. No selection on a subset of surviving rays.
"""
from dgopt import *
from fast_dg import BUNDLE,_I,_P
BUNDLE.dg_edges.argtypes=[_I,_P,_P]
BUNDLE.dg_edges.restype=_I
RULE=rule(0,False,0)
COST=RULE.packet+6
def edges(z,grad):
    z=np.ascontiguousarray(z,dtype=float)
    require(z.shape==(37,),'state')
    E=np.empty((6,11,38 if grad else 1))
    err=BUNDLE.dg_edges(int(grad),z.ctypes.data,E.ctypes.data)
    if err:raise ArithmeticError(f'auxiliary {err}')
    return E

def model(z,grad=True,target=CODE_F,e=RULE,free=True,weight=0.,lat=0.):
    """Return residual and signed slacks with Jacobian as trailing columns."""
    Y,cap,info=e.real(z,grad)
    V=edges(z,grad)
    g=V[np.argmin(V[:,:,0],axis=0),np.arange(11)]
    u=e.channels(Y)[0]
    if weight>0.:
        u=np.vstack([u,np.sqrt(weight)*e.polychromatic(Y)[0]])
    if lat>0.:
        # Only the meridional centroid can be nonzero by reflection.
        Z=Y[:,3:,1,:]
        m=np.stack([np.einsum('i,wij->wj',e.weights[e.idx==j],Z[:,e.idx==j]) for j in (1,2)])
        u=np.vstack([u,(m-m.mean(axis=1,keepdims=True)).reshape(6,-1)*np.sqrt(lat/9.)])
    c=np.zeros((10 if free else 9,g.shape[1]))
    c[0,0]=z[18]-3.
    c[1:,0]=z[10:19 if free else 18]-.1
    f=np.zeros(g.shape[1]);f[0]=info['efl']-target
    if grad:
        c[0,19]=1.
        c[1:,1:]=EYE[10:19 if free else 18]
        f[1:26]=info['dF']
    h=np.vstack((g,c))
    h[:11,0]-=.25
    cost=np.dot(u[:,0],u[:,0])+f[0]**2+np.sum(np.minimum(h[:,0],0.)**2)
    return dict(u=u,h=h,f=f,value=cost,efl=info['efl'],bfl=info['bfl'],dB=info['dB'],
           clearance=cap,min_forward=info['min_forward'])

def full(x):
    return np.vstack([x['u'],x['f'],x['h']*(x['h'][:,0:1]<0.)])

