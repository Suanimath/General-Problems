"""J06. A three-line pupil with exact derivatives in all 18 glass entries.

Order of variables is (8 curvatures, 11 spacings, n_d[6], n_F[6], n_C[6]).
All wavelengths share the d entrance pupil. No autofocus or clipping.
The auxiliary color criterion never changes the published d-only score.
"""
from quality import *

def spectrum(x,g):
    n=indices(g,table())
    return np.r_[x[:19],n[1],n[0],n[2]]
def spectral_indices(z):
    return z[19:].reshape(3,6)[[1,0,2]]
def unpack_spectral(y,info,k):
    """Map a ray (or clear semi-diameter) differential to physical variables."""
    z=np.zeros((*y.shape[:-1],38))
    z[...,:20]=y[...,:20]
    start=(20,26,32)[k]
    z[...,start:start+6]=y[...,20:26]
    if k:
        z[...,20:26]=y[...,26:27]*info[20:26]+y[...,27:28]*info[46:52]
    return z

class ColorRule:
    def __init__(self,spec=BASE_SPEC,nr=3,nt=8,rim=9,official_d=True,radial_grid=None):
        require(nt%4==0,'x-reflection symmetry')
        self.spec=spec;self.primary=Rule(spec)
        r,w=np.polynomial.legendre.leggauss(nr)
        if radial_grid is None:
            r=np.sqrt(.5+.5*r)
            w=w/2.
        else:
            r,w=radial_grid
            nr=len(r)
        self.n0=nr
        self.ax=np.column_stack((r,np.zeros(nr)))
        t=-np.pi/2.+2.*np.pi*(np.arange(nt//2)+.5)/nt
        half=np.column_stack((np.cos(t),np.sin(t)))
        b=(r[:,None,None]*half[None,:,:]).reshape(-1,2)
        self.k=len(b)
        self.wa=10.*np.sqrt(w/3.)
        self.w=np.repeat(w/(nt//2),nt//2)
        self.wo=10.*np.sqrt(2.*self.w/3.)
        self.colors=np.vstack([rows([0.],self.ax),rows(angles(spec)[3:],b)])
        aux=basis(tuple(spec))[1][self.primary.trace_size:] if rim==9 else steering(tuple(spec),rim)[1][self.primary.trace_size:]
        self.ncolor=len(self.colors)
        self.extra=np.vstack((self.colors,aux))
        self.nbase=self.primary.trace_size if official_d else 2
        self.main=np.vstack([self.primary.bundle[:self.nbase],self.extra])
        self.full_d=official_d
        self.cost=len(self.main)+2*len(self.extra)
        self.size=(self.primary.residuals if official_d else 2)+3*self.n0+12*self.k+10

    def color_terms(self,ys):
        """All lines contribute equally around a common centroid per field."""
        value=ys[:,:self.n0,0,:]*self.wa[None,:,None]
        v=ys[:,self.n0:].reshape(3,2,self.k,2,ys.shape[-1]).copy()
        center=(v[:,:,:,1,:]*self.w[None,None,:,None]).sum(axis=2).mean(axis=0)
        v[:,:,:,1,:]-=center[None,:,None,:]
        v*=self.wo[None,None,:,None,None]
        return np.vstack([value.reshape(-1,ys.shape[-1]),v.reshape(-1,ys.shape[-1])])

    def color_norms(self,C):
        a=C[:3*self.n0].reshape(3,self.n0)
        b=C[3*self.n0:].reshape(3,2,-1)
        return 100.*np.sqrt(np.r_[np.sum(a*a),np.sum(b*b,axis=(0,2))*.5])

    def assemble(self,main,ys,beta):
        if self.full_d:
            R=self.primary.residual(main)
            metrics=self.primary.channels(R[:,0])
        else:
            R=main[:2,1,:]*np.sqrt(2.)
            R[:,0]-=self.primary.targets*np.sqrt(2.)
            metrics=dict(chief_mm=R[:,0]/np.sqrt(2.),chief_square=R[:,0]@R[:,0])
        C=self.color_terms(ys)
        metrics.update(color_J=C[:,0]@C[:,0],poly_um=self.color_norms(C[:,0]))
        return np.vstack([R,np.sqrt(beta)*C]),metrics

    def evaluate(self,z,jac=True,beta=1.,margin=.35,buff=.01,w=1.,probe=None):
        require(len(z)==37,'glass spectrum vector')
        x=z[:25]
        ys=[];rads=[];steps=[];cos=[]
        for k in range(3):
            yy,info=trace(x,self.main if k==0 else self.extra,self.spec[1],jac,
                     None if k==0 else z[19+6*k:25+6*k])
            steps.append(info[104]);cos.append(info[105])
            rad=info[106:].reshape(11,-1)
            if jac:
                yy=unpack_spectral(yy,info,k)
                rad=unpack_spectral(rad,info,k)
            if probe is not None:probe.capture(k,yy)
            if k==0:main,yy=yy[:self.nbase],yy[self.nbase:]
            ys.append(yy[:self.ncolor]);rads.append(rad)
        RS,metrics=self.assemble(main,np.array(ys),beta)
        rads=np.array(rads)
        rads=rads[np.argmax(rads[:,:,0],axis=0),np.arange(11)]
        info=np.r_[info[:106],rads.ravel()]
        g,K,h=gaps(x,info,buff,jac)
        r=np.r_[RS[:,0],w*np.minimum(0.,g-margin)]
        J=np.vstack([RS[:,1:],w*(g<margin)[:,None]*K]) if jac else None
        metrics.update(efl=info[0],epl=info[26],bfl=info[52],gaps=g,radii=h,
                       min_forward=min(steps),min_cos=min(cos),merit=r@r)
        return r,J,metrics

@lru_cache(maxsize=16)
def color_rule(spec=BASE_SPEC,nr=3,nt=8,rim=9,full_d=True):
    return ColorRule(tuple(spec),nr,nt,rim,full_d)

def fdcheck(z,spec=BASE_SPEC):
    e=color_rule(spec)
    r,B,m=e.evaluate(z,True,margin=1.)
    step=np.r_[np.full(8,2.e-5),np.full(11,5.e-4),np.full(18,1.e-5)]
    def g(x):return e.evaluate(x,False,margin=1.)[0]
    jac=np.column_stack([(g(z-2*s)-8.*g(z-s)+8.*g(z+s)-g(z+2*s))/(12.*h)
          for s,h in zip(np.diag(step),step)])
    rel=np.linalg.norm(jac-B,axis=0)/np.maximum(np.linalg.norm(B,axis=0),1.e-9)
    a=full(z[:25],spec)
    pn,w=disk(3,8)
    # Half-azimuth shift is part of the defined training quadrature.
    angle=np.pi/8
    pn=pn@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
    y=[]
    for u in spectral_indices(z):
        y.append(trace(z[:25],rows(angles(spec),pn),spec[1],False,u)[0][:,:,0].reshape(5,len(w),2))
    p=np.array(y)
    mean=np.sum(p*w[None,None,:,None],axis=2).mean(axis=0)
    v=100/3*np.sum((p-mean[None,:,None,:])**2*w[None,None,:,None])
    return dict(s=z,channels=m,max_rel=max(rel),all_rel=np.linalg.norm(jac-B)/np.linalg.norm(B),
                rel=rel,absolute_J=abs(a['J']-m['J']),absolute_poly=abs(m['color_J']-v))

def verify():
    root=DATA/'J06';guard=Guard(root)
    v=read(DATA/'J05/repair.json')['transport']
    out=[]
    for j,(q,g) in enumerate([(PAPER,PAPER_G),(v['q'],v['glasses'])]):
        s=spectrum(pack(q,indices(g)[1]),g)
        t=fdcheck(s)
        out.append(t);save(root/'check.json',out)
        print(j,t['max_rel'],t['all_rel'],t['absolute_J'],t['absolute_poly'],t['channels']['poly_um'],color_rule().cost,flush=True)
        guard.tick(j+1,3)
    for t in out:require(t['max_rel']<5.e-6 and max(t['absolute_J'],t['absolute_poly'])<1.e-8,'spectral derivatives')
    guard.tick(3,3,True)
if __name__=='__main__':verify()

