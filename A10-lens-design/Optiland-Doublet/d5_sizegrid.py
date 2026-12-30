"""Numerical study of the two-coordinate linear inverse. Compare
preserving target spectral differences, not isolated focal lengths.
"""
from d5_homog import *
import d5_sixsearch as sis
def geometry(d,L,method,ids):
    shape=normalized(d['x'])[0]
    rho,h,la,w=shape
    n,m=L[:,:,1].T;n0,m0=d['L'][:,1]
    medium=1.+(1.-d['stage'])*(d['L'][d['side'],1]-1.)
    v=np.ones_like(n)
    if method=='fixed':return np.tile(shape,(len(L),1))
    if method=='power':
        scale2=(n0-medium)/(n-1.)
        scale1=(n0-1.)/(n-1.)
        scale3=(m0-medium)/(m-1.)
        return np.column_stack((rho*scale1/scale2,h*scale2*n/n0,la*scale3/scale2,w*scale2/medium))
    if method=='reduced':
        # Preserve the four reduced d-line powers and first two reduced lengths
        # up to a common scale, resolving glass-air embeddings explicitly.
        scale2=(n0-medium)/(n-1.)
        scale1=(n0-1.)/(n-1.)
        scale3=(m0-medium)/(m-1.)
        return np.column_stack((rho*scale1/scale2,h*n/n0,la*scale3/scale2,v*w/medium))
    if method=='rear':
        scale2=(n0-medium)/(n-1.);scale3=(m0-medium)/(m-1.)
        return np.column_stack((rho*v,h*v,la*scale3/scale2,v*w/medium))
    if method=='lens':
        ratio=((n0-1.)/n0)/((n-1.)/n)
        return np.column_stack((v*rho,h*ratio,v*la,v*w))
    if method.startswith('jump'):
        # smooth exploratory offsets in the dimensionless shape
        seed=int(method[4:])
        # use deterministic trig-free affine features for small blocks
        z=np.random.default_rng(int(seed)+int(ids[0])).normal(size=(len(L),4))
        return np.column_stack((rho+.06*z[:,0],h*np.exp(.18*z[:,1]),la+.035*z[:,2],w*np.exp(.28*z[:,3])))
    a=new_shape(d,L,method)
    return np.column_stack([v*rho,v*h,a])
def grid(d,I,ids,method,group,cap,slot=-1):
    material=G[I]
    kind,*method=method.split('|')
    spec=method[0]if len(method) else 'fc'
    g=geometry(d,material,kind,ids)
    nom=d['mat'].copy()
    if spec=='zero':nom[:]=[0.,1.];spec='fc'
    Y,det=hominv(material,g,nom,spec)
    with np.errstate(all='ignore'):
        ok=viable(Y,I,d['f'])&np.isfinite(Y).all(1)&(abs(det)>1.e-14)
    sel=np.flatnonzero(ok)
    X=recover(Y[sel],I[sel],d['f'])
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32) if slot<0 else np.full(len(sel),slot,np.int32)
    val=measures(X,material[sel])
    req=val-nom
    if spec in ('ax','lat'):err=np.max(abs(req[:,:,int(spec=='lat')]),axis=1)
    else:
        u,v=spec.split('+')if '+' in spec else(spec,spec)
        w=dict(fc=[1.,0.,-1.],blue=[1.,-1.,0.],red=[0.,1.,-1.],second=[1.,-2.,1.])
        err=np.maximum(abs(req[:,:,0]@w[u]),abs(req[:,:,1]@w[v]))
    review=np.isfinite(err)&(err<2.e-7)
    X=X[review];slotv=slotv[review];ix=sel[review]
    R=assess0(X,I[ix],slotv,2,4)
    alive=R[:,0]<1.e8
    stat=np.array([len(I),np.isfinite(Y).all(1).sum(),len(sel),0,len(X),alive.sum(),
         sum(alive&(R[:,2]>-1.e-7)),sum(R[:,0]<.005),sum(alive&(R[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],g[ix,2:],det[ix],err[review],g[ix,:2],Y[ix,9]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),R,meta),cap),stat
def search(tag='d5_sizeA',keys='d5_bestApex,mix2',sample='24576',cap='56',seed='61278',
           modes='fixed,fixed|zero,fixed|red,fixed|blue,air,power,lens,small,edge,edge:1:1,slope',slot='-1',exclude='1',order='0'):
    old=sis.grid
    try:
        sis.grid=grid
        sis.run(tag,keys,sample,cap,seed,modes,slot,exclude,order)
    finally:sis.grid=old
if __name__=='__main__':search(*sys.argv[1:])
