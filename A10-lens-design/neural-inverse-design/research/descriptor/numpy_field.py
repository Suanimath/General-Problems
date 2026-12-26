"""Independent field-by-field acceptance, not based on the training kernels.
Uses actual vertex caps and a different angular indexing from the C++ engine.
Checks every sampled rim point separately without adding it to RMS.
"""
import numpy as np
from numpy_dg import data,propagate
from base_dg import require,DATA,read,save,Guard

def separation(c,d,rad,same=False):
    r=rad.copy()
    if same:
        for i,j in ((0,2),(2,5),(6,9),(9,11)):r[i:j]=np.max(r[i:j])
        r[5]=max(r[4],r[6],r[5])
    if np.max(abs(c)*r)>=1.:raise ArithmeticError('sphere too small')
    def sag(v,g):
        return v*g**2/(1.+np.sqrt((1.-v*g)*(1.+v*g)))
    minima=[]
    for i in range(10):
        u,w=r[i:i+2]
        # Points 0, min-radius and (only for shoulders) max-radius suffice
        # because c/sqrt(1-c²r²) is increasing in c at a fixed radius.
        x=[0.,min(u,w)] if same else [0.,u,w]
        v=[d[i]+sag(c[i+1],min(h,w))-sag(c[i],min(h,u))for h in x]
        minima.append(min(v))
    return np.array(minima)

def grid(v,nh=41,nr=18,nt=72,buff=.006,guard=None):
    c,d,n,f,b,ep=data(v)
    a=np.unique(np.r_[np.around(14.*np.arange(nh)/(nh-1),12),9.8])
    r,w=np.polynomial.legendre.leggauss(nr)
    t=np.arange(nt)*(2.*np.pi/nt)
    theta,rad=np.meshgrid(t,np.sqrt((1.+r)*.5),indexing='ij')
    xy=np.stack([rad*np.cos(theta),rad*np.sin(theta)],axis=0).reshape(2,-1)
    boundary=np.arange(nt+1)*(np.pi/nt)
    rim=np.stack([np.sin(boundary),np.cos(boundary)])
    pupil=np.column_stack([xy,np.zeros(2),rim])*(.5*33.33)
    rays=pupil.shape[1];weights=np.tile(w/(nt*2.),nt)
    require(abs(weights.sum()-1.)<1.e-13,'quadrature')
    heights=np.zeros(11);traced=0;small=1.e6;parts=[]
    for i in range(0,len(a),4):
        fields=np.deg2rad(a[i:i+4])
        k=np.tile(np.repeat(np.arange(3),rays),len(fields))
        h=np.repeat(fields,3*rays)
        x=np.tile(pupil,(1,3*len(fields)))
        hit,steps,sizes,_=propagate(c,d,n,ep,x,h,k)
        small=min(small,float(steps.min()))
        heights=np.maximum(heights,sizes)
        parts.append(hit.reshape(len(fields),3,rays,2))
        if guard:guard.tick(0,1)
        traced+=len(h)
    X=np.concatenate(parts)
    chief=X[:,:,nr*nt,:]
    X=X[:,:,:nr*nt,:]
    mu=np.einsum('fcrd,r->fcd',X,weights)
    m=mu.mean(axis=1)
    e=X-m[:,None,None,:]
    poly=1.e3*np.sqrt(np.einsum('fcrd,fcrd,r->f',e,e,weights)/3.)
    lateral=np.ptp(mu[:,:,1],axis=1)*1.e3
    target=v['f']*np.tan(np.deg2rad(a[1:]))
    dist=np.r_[0.,100.*(chief[1:,0,1]/target-1.)]
    g=separation(c,d,heights*(1.+buff))
    try:common=separation(c,d,heights*(1.+buff),True)
    except ArithmeticError:common=None
    return dict(efl=f,bfl=b,epl=ep,angles=a,poly_um=poly,max_poly_um=max(poly),
           avg_poly_um=np.sqrt(np.mean(poly**2)),lateral_um=lateral,max_lateral_um=max(lateral),
           distortion=dist,max_distortion=max(abs(dist)),sensor=d[-1],min_forward=small,
           gaps=g,common=common,min_gap=min(g),common_gap=min(common)if common is not None else None,
           h_max=heights,ntrace=traced)

def compare(x,y):
    delta={}
    for k in x:
        if k not in y:continue
        if x[k]is None or y[k]is None:
            require(x[k]is None and y[k]is None,'coverage differs')
        else:
            diff=np.max(abs(np.asarray(x[k])-y[k]))
            delta[k]=float(diff)
    require(max(delta.values())<1.e-7,'independent field calculation disagrees')
    return delta
def check():
    root=DATA/'LD01n';guard=Guard(root)
    q=DATA/'LD03a';out={}
    for name,v in read(q/'candidates.json').items():
        if name not in ('job19','job39'):continue
        for f,n,t in ((41,18,72),(81,24,96)):
            ref=read(q/'audit'/name/f'grid{f}.json')['result']
            x=grid(v,f,n,t,guard=guard)
            err=compare(x,ref)
            out[f'{name}_{f}']=dict(ntrace=x['ntrace'],error=err)
            print(name,f,x['ntrace'],max(err.values()),err['max_poly_um'],flush=True)
    save(root/'check.json',out)
if __name__=='__main__':check()

