"""C16. Surface transport with an optional affine entrance flow.

Uniform real-stop coordinates, lossless geometric parallel input, three equally
weighted lines, common centroid. All derivatives use only first-order rays.
"""
import ctypes as ct
from dataclasses import asdict
import numpy as np
from model import Spec,ptr
from common import BASE,read,save,Guard
from physical import trace
from upstream import make,check,WAVE,lo,START
from joint import joint,separate
from disk import product
from audit import fd

lib=ct.CDLL(str(BASE/'libshape.so'))
lib.shape5.argtypes=[ptr,ptr,ptr,ct.c_double,ptr,ct.c_int,ct.c_int,ptr,ptr]
lib.shape5.restype=ct.c_int

def minimum():
    return np.array(read(BASE/'data/C03/cert/min00.json')['certificate']['center'],float)

def lin(x,params,n,h,entrance,affine):
    nr=len(entrance)
    out=np.empty((nr,4,6))
    meta=np.empty((4,6))
    status=lib.shape5(x,params,np.ascontiguousarray(n,float),h,np.ascontiguousarray(entrance,float),
                      nr,int(affine),out,meta)
    if status or not np.isfinite(out).all() or not np.isfinite(meta).all():
        raise ArithmeticError(f'differential trace failed {status}')
    return out,meta

class Profile:
    def __init__(self,x,spec=Spec(),opt=None):
        self.spec=spec
        self.x=np.ascontiguousarray(x,dtype=float)
        if self.x.shape!=(5,):raise ValueError('five coordinates')
        self.params=spec.params()
        if opt is None:opt=make(**asdict(spec))
        self.system=opt.system_at(self.x)
        self.waves=[lo._at_wavelength(self.system,w) for w in WAVE]
        self.a=self.system.surfaces[4].semi_diameter
    def field(self,h,rule,deriv=False,affine=False,omit_boundary=False,diagnostic=False):
        uv=np.ascontiguousarray(rule[:,:2])
        a=self.a
        batch=np.array([trace(sw,h,uv) for sw in self.waves])
        if np.any(batch[:,:,0]) or not np.isfinite(batch).all():
            raise ArithmeticError('invalid real-stop ray')
        if batch[:,:,5].max()>1.e-9:raise ArithmeticError('aiming residual')
        invd=np.pi*np.cos(h)/(len(self.waves)*batch[:,:,3])
        w=a*a*invd*rule[:,2]
        flux=w.sum()
        image=batch[:,:,1:3]
        ybar=(image[:,:,1]*w).sum()/flux
        r=image-np.array([0.,ybar])
        f=(r*r).sum(axis=-1)
        V=(w*f).sum()/flux
        values=np.array([1000*np.sqrt(V),flux,ybar])
        info=None
        if diagnostic:
            info=dict(det=batch[:,:,3].min(),dz=batch[:,:,4].min(),aim=batch[:,:,5].max(),
                     radius=batch[:,:,9:16].max(axis=(0,1)),n=len(self.waves)*len(uv))
        if not deriv:return values,None,info
        if rule.shape[1]!=4 or abs(rule[:,3].sum()-1)>1.e-12:raise ValueError('rim weights')
        out=[];meta=[]
        for sw,k in zip(self.waves,batch):
            z,m=lin(self.x,self.params,sw.n,h,k[:,7:9],affine)
            out.append(z);meta.append(m)
        z=np.array(out)
        m=np.array(meta)
        err=max(abs(z[:,:,:2,0]-image).max(),abs(z[:,:,2:,0]-batch[:,:,16:18]).max(),
                abs(m[:,0,0]-a).max(),abs(m[:,2,0]-self.system.surfaces[-1].thickness).max(),
                abs(m[:,3,0]-self.system.surfaces[-1].c).max())
        if not err<1.e-8:raise ArithmeticError(f'independent trace disagreement {err}')
        if diagnostic:info['independent']=err
        dy=z[:,:,:2,1:]
        delta=m[:,None,0,1:]-np.einsum('ri,lrik->lrk',uv,z[:,:,2:,1:])
        dw=w[:,:,None]*m[:,None,1,1:]
        if not omit_boundary:
            dw=dw+(2*a*invd*rule[:,3])[:,:,None]*delta
        dflux=dw.sum(axis=(0,1))
        dV=(2*np.einsum('lr,lri,lrik->k',w,r,dy)+np.einsum('lr,lrk->k',f-V,dw))/flux
        dc=(np.einsum('lr,lrk->k',w,dy[:,:,1])+np.einsum('lr,lrk->k',r[:,:,1],dw))/flux
        return values,np.array([500*dV/np.sqrt(V),dflux,dc]),info
    def sweep(self,fields,rule,deriv=False,affine=False,omit_boundary=False):
        rows=[self.field(h,rule,deriv,affine,omit_boundary) for h in np.deg2rad(self.spec.field*np.asarray(fields))]
        return np.array([p[0] for p in rows]),np.array([p[1] for p in rows]) if deriv else None

def report(x,fields,spec=Spec()):
    opt=make(**asdict(spec))
    profile=Profile(x,spec,opt)
    base=product(12,24)
    def evaluate(v):return Profile(v,spec,opt).sweep(fields,base)[0].ravel()
    finite=fd(evaluate,x,1.e-6).reshape((len(fields),3,5))
    finite2=fd(evaluate,x,5.e-7).reshape((len(fields),3,5))
    ref=evaluate(x).reshape(-1,3)
    def rel(d):return np.linalg.norm(d-finite,axis=-1)/np.maximum(1.e-8,np.linalg.norm(finite,axis=-1))
    def scoring(g,af,omit):
        y,d=profile.sweep(fields,g,True,af,omit)
        return dict(rays=len(g),value=y,gradient=d,err=rel(d),rms_frac=np.abs(y[:,0]/ref[:,0]-1))
    scores={}
    for n in (3,5,7,9):
        order=(n+1)//2
        for name,g in [(f'joint{n}',joint(n)),(f'product{n}',separate(order))]:
            for af in (False,True):
                scores[name+('_flow' if af else '')]=scoring(g,af,False)
    for af in (False,True):
        for omit in (False,True):
            name='fine'+('_flow' if af else '')+('_omit' if omit else '')
            scores[name]=scoring(separate(12,24,24),af,omit)
    return dict(x=x,fields=fields,ref=ref,fd=finite,step_error=rel(finite2),scores=scores)

def main():
    check()
    path=BASE/'data/C16/shape'
    guard=Guard(path)
    for j,x in enumerate((minimum(),np.array(START))):
        data=report(x,np.linspace(0.,1.,9))
        save(path/f'p{j}.json',data)
        print('step',np.max(data['step_error'],axis=0))
        for name,z in data['scores'].items():
            print(name,z['rays'],*(f'{r:.2e}' for r in np.max(z['err'],axis=0)))
        guard.tick(j+1,2,True)

if __name__=='__main__':main()
