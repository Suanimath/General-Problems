"""Local replacements and exact paraxial response on GPU, sensor plane included."""
from .optics import cp, dump, launch, module, pulse, require


def matrix(a,b,c,d):
    flat=cp.stack(cp.broadcast_arrays(a,b,c,d),axis=-1)
    return flat.reshape(flat.shape[:-1]+(2,2))


def block(c,t,n,m):
    """T(t/m) L((m-n)c). Inputs broadcast over designs and wavelengths."""
    p=(m-n)*c
    h=t/m
    return matrix(1.-p*h,h,-p,cp.ones_like(p))


def det(a):
    return a[...,0,0]*a[...,1,1]-a[...,0,1]*a[...,1,0]

def compose(first,*others):
    """Batched FP64 2x2 products. No dependency on cuBLAS or a CPU BLAS."""
    x=first
    for y in others:
        if x.shape[-2:]!=(2,2) or y.shape[-2:]!=(2,2):
            raise ValueError('expected a pair of ray matrices')
        x=(x[..., :,0,None]*y[...,None,0,:]+
           x[..., :,1,None]*y[...,None,1,:])
    return x


def check_rows(rows):
    if (not isinstance(rows,cp.ndarray) or rows.dtype!=cp.float64 or
            rows.ndim!=2 or rows.shape[1]!=6 or not 1<=len(rows)<=64):
        raise ValueError('expected 1–64 rows of six CUDA doubles')
    require(cp.isfinite(rows).all() & (rows[:,1]>=0.).all()
            & ((rows[:,2]==-1.)|(rows[:,2]>0.)).all()
            & (rows[:,3:]>=1.).all() & (rows[-1,3:]==1.).all(),'invalid interface data')


class LocalABCD:
    """before[i] maps to the plane just before i, after[i] starts there."""
    def __init__(self,rows):
        check_rows(rows)
        self.rows=cp.ascontiguousarray(rows)
        self.before=cp.empty((len(rows)+1,3,2,2),cp.float64)
        self.after=cp.empty_like(self.before)
        reference=cp.empty((3,2,2),cp.float64)
        launch(module('matrix.cuh'),'cuts',1,32,self.rows,len(rows),
               self.before,self.after,reference)
        self.total=self.before[-1]
        self.residual=cp.abs(compose(self.after,self.before)-reference).max(axis=(-1,-2))
        self.determinant=cp.abs(det(self.total)-1.)
        require((self.residual<=2.e-11*(1.+cp.abs(reference).max(axis=(-1,-2))))
                & (self.determinant<5.e-10),'matrix cut or determinant did not close')
        pulse()

    def summary(self):
        a,c=self.total[:,0,0],self.total[:,1,0]
        require(cp.abs(c)>1.e-12,'afocal wavelength')
        return dict(at_sensor=dump(self.total),cut_error=dump(self.residual),
                    abs_det_error=dump(self.determinant),efl_FdC=dump(-1./c),
                    paraxial_focus_from_sensor=dump(-a/c))

    def replace(self,i,indices):
        """Replace one post-surface spectrum, preserving its bounding vertices."""
        r=self.rows
        if not 0<=i<len(r)-1 or indices.shape[-1:]!=(3,):
            raise ValueError('replacement must have an exit face and F/d/C values')
        if not isinstance(indices,cp.ndarray) or indices.dtype!=cp.float64:
            raise ValueError('expected GPU doubles')
        n=r[i-1,3:] if i else cp.ones(3,cp.float64)
        a=block(r[i,0],r[i,1],n,indices)
        b=block(r[i+1,0],r[i+1,1],indices,r[i+1,3:])
        return compose(self.after[i+2],b,a,self.before[i])

    def screen(self,i,cat,keep):
        """Compatibility API for the original fixed-geometry single-slab screen."""
        if cat.ndim!=2 or cat.shape[1]!=3 or keep<1:
            raise ValueError('expected a three-column catalog and keep>=1')
        m=self.replace(i,cat)
        ref=self.total[:,0]
        cost=(((m[:,:,0]-ref)/(1.+cp.abs(ref)))**2).sum(axis=(1,2))
        valid=(cp.isfinite(m).all(axis=(1,2,3)) & (m[:,1,1,0]<-1.e-12)
               & (cp.abs(m[:,:,1,0])>1.e-12).all(axis=1)
               & (cat!=self.rows[i,3:]).any(axis=1) & (cat>1.).all(axis=1))
        ids=cp.argsort(cp.where(valid,cost,cp.inf))[:keep]
        ids=ids[valid[ids]]
        return dict(ids=dump(ids),cost=dump(cost[ids]),efl_FdC=dump(-1./m[ids,:,1,0]))

    def response(self,names):
        """Analytic Jacobian at fixed vertices except the selected spacing.

        n[i] changes both powers at the ends of the slab and its reduced length.
        Each n column means varying just that spectral line, not changing a glass.
        """
        r=self.rows
        m=r[:,3:]
        n=cp.concatenate((cp.ones_like(m[:1]),m[:-1]),axis=0)
        c,t=r[:,0,None],r[:,1,None]
        h=t/m
        p=(m-n)*c
        a,b=self.total[:,0,0],self.total[:,1,0]
        require(cp.abs(b)>1.e-12,'afocal response not defined')
        z=cp.zeros_like(m)

        def chain(dp,dh):
            local=matrix(-h*dp-dh*p,dh,-dp,z)
            return compose(self.after[1:],local,self.before[:-1])

        def describe(j,pz):
            da,db=j[:,:,0,0],j[:,:,1,0]
            efl=db/b**2
            focus=(a*db-b*da)/b**2
            # det(M) is identically one. Its derivative catches sign/index errors.
            ddet=(j[:,:,0,0]*self.total[:,1,1]+j[:,:,1,1]*a
                  -j[:,:,0,1]*b-j[:,:,1,0]*self.total[:,0,1])
            scale=1.+cp.abs(j).max(axis=(2,3))*cp.abs(self.total).max(axis=(1,2))
            require((cp.abs(ddet)<1.e-10*scale)&cp.isfinite(efl)&cp.isfinite(focus),
                    'nonfinite or inconsistent sensitivity')
            return dict(efl=dump(efl),focus_from_sensor=dump(focus),
                        petzval=dump(pz),sensor_height_coefficients=dump(j[:,:,0,:]),
                        max_abs_derivative_det=dump(cp.abs(ddet).max()))

        jc=chain(m-n,z)
        jt=chain(z,1./m)
        jm=chain(c+z,-h/m)
        jnext=chain(-c+z,z)
        jm[:-1]+=jnext[1:]
        pn=c/m**2
        pn[:-1]-=c[1:]/m[:-1]**2
        # The final slab has no second interface and is fixed air. Air rows
        # are never offered as replaceable materials.
        active=[i for i,v in enumerate(names) if v is not None]
        out=dict(row_order='surface, F/d/C',glass_rows=active,
                 petzval_per_mm=dump((c*(1./n-1./m)).sum(axis=0)),
                 curvature=describe(jc,1./n-1./m),spacing=describe(jt,z),
                 post_index=describe(jm[active],pn[active]) if active else None)
        pulse()
        return out
