"""Differentiable implementation of the discrete 412 objective for a lens family."""
import ctypes as ct
import numpy as np
from dataclasses import dataclass
from common import BASE
from upstream import lo

lib=ct.CDLL(str(BASE/'libtrace.so'))
ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
lib.trace5.argtypes=[ct.c_int,ptr,ptr,ptr,ct.c_int,ptr,ptr]
lib.trace5.restype=ct.c_int
wave=np.array([486.1327,587.5618,656.2725])
chi=(wave**-2-wave[1]**-2)/(wave[0]**-2-wave[2]**-2)

@dataclass(frozen=True)
class Spec:
    f: float=50.
    fn: float=4.5
    field: float=20.
    g1: str='N-SK16'
    g2: str='N-F2'
    g3: str='N-SK16'
    t: tuple=(4.,5.,1.5,2.,3.,4.)
    def glass(self):
        return np.array([lo.GLASSES[g] for g in (self.g1,self.g2,self.g3)]).T
    def params(self):
        return np.array([self.f,self.fn,*self.t,*self.glass()[0]],dtype=float)
    def n(self,disp):
        nd,vd=self.glass()
        return nd+np.asarray(disp)[...,None]*((nd-1)/vd)

def public_nodes():
    a=[]
    for r in (.4,.7,.9,1.):
        angle=np.linspace(0,np.pi,max(3,round(r*6)))
        a.extend(zip(r*np.sin(angle),r*np.cos(angle),np.ones(len(angle))))
    return np.array(a)

def axis_nodes():
    return np.array([[r,0.,n] for r,n in zip([.4,.7,.9,1.],[3,4,5,6])])

def make_rule(exact=False):
    off=public_nodes()
    return [(w,field,x,y,wt) for w in chi for field in (0.,.7,1.)
            for x,y,wt in (off if exact or field else axis_nodes())]

class Model:
    """A rule uses (dispersion coordinate, fractional field, px, py, mass).
    Include the two d-line chief rays. The axial chief is known identically.
    """
    def __init__(self,spec=Spec(),rule=None):
        self.spec=spec
        self.params=spec.params()
        rows=make_rule() if rule is None else rule
        d,h,x,y,w=np.asarray(rows,dtype=float).T
        assert np.all(w>=0)
        self.nmain=len(d)
        heights=np.unique(h)
        index=np.searchsorted(heights,h)
        has_axis=bool(heights[0]==0)
        first=int(has_axis)
        self.ref=self.nmain-first+index
        self.n=len(d)+len(heights)-first
        self.scale=(100*np.sqrt(w))[:,None,None]
        theta=np.deg2rad(np.r_[h,heights[first:]]*spec.field)
        extra=np.zeros(len(heights)-first)
        self.nodes=np.ascontiguousarray(np.column_stack((spec.n(np.r_[d,extra]),np.sin(theta),
                                   np.cos(theta),np.r_[x,extra],np.r_[y,extra])))
        # Use an extra zero row for the axial chief without tracing it.
        if has_axis:self.ref[index==0]=self.n
        assert self.n==len(self.nodes) and np.all(self.ref<=self.n)
    def raw(self,x,jac=False):
        c=np.ascontiguousarray(x,dtype=float)
        if c.shape!=(5,) or not np.isfinite(c).all(): raise ValueError('five finite curvatures')
        out=np.empty((self.n+1,2,6 if jac else 1))
        out[-1].fill(0.)
        geom=np.empty(3)
        status=lib.trace5(int(jac),c,self.params,self.nodes,self.n,out,geom)
        if status: return None,None
        return out,geom
    def evaluate(self,x,jac=False):
        y,_=self.raw(x,jac)
        if y is None: return None,None
        a=((y[:self.nmain]-y[self.ref])*self.scale).reshape(-1,y.shape[-1])
        return a[:,0],(a[:,1:] if jac else None)
    def phi(self,x):
        r,_=self.evaluate(x)
        return np.inf if r is None else float(r@r)
