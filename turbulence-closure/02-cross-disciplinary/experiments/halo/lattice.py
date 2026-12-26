"""Square visible spectrum plus a physical memory layer in unused storage."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from numbers import Integral
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TRANSPORT=ROOT/"transport"
sys.path.insert(0,str(TRANSPORT))
from law import DT,NU,AXIS,Model,grid,read,load
from transfer import resize

SIZES=(64,128)
SUBSETS=("odd","upper","bare")
FIT=HERE/"fit"


def on_side(n,subset):
    if n not in SIZES or subset not in SUBSETS:
        raise ValueError("layer shape")
    k=n//2
    if subset=="bare":
        return set()
    return set(range(1,k,2) if subset=="odd" else range(k//2,k))


def mask(n,subset,pad):
    allowed=on_side(n,subset)
    if pad<n+2 or pad%2:
        raise ValueError("signed outer frequencies must be distinct")
    x,y=np.broadcast_arrays(*grid(pad)[:2])
    x,y=np.rint(x).astype(int),abs(np.rint(y).astype(int))
    s=np.maximum(x,y)
    edge=(s==n//2)&np.isin(np.minimum(x,y),list(allowed))
    return ((s>0)&(s<n//2))|edge


@dataclass(frozen=True)
class Packing:
    push: np.ndarray      # padded half-spectrum -> packed address, else -1
    pull: np.ndarray      # packed slot -> padded address, else -1
    x: np.ndarray
    y: np.ndarray
    valid: np.ndarray
    hidden: np.ndarray
    n: int
    pad: int

    def expand(self,w):
        if w.shape[-2:]!=self.pull.shape:
            raise ValueError("packing grid")
        v=w.reshape(*w.shape[:-2],-1)
        return np.where(self.push>=0,v[...,self.push],0.)

    def gather(self,y):
        if y.shape[-2:]!=self.push.shape:
            raise ValueError("padded grid")
        w=y.reshape(*y.shape[:-2],-1)
        return np.where(self.valid,w[...,self.pull],0.)


@lru_cache(12)
def pack(n,subset):
    k=n//2
    m=3*k
    active=mask(n,subset,m)
    x,y=np.broadcast_arrays(*grid(m)[:2])
    x,y=np.rint(x).astype(np.int32),np.rint(y).astype(np.int32)
    edge=active&(np.maximum(x,abs(y))==k)
    if edge.any() and (edge.sum()!=n or np.any(x[edge]==0)):
        raise ArithmeticError("insufficient packing room")
    push=np.where(active,x+(y%n)*(k+1),-1).astype(np.int32)
    if edge.any():
        # The unused Nyquist column has n complex slots for the 2K independent
        # complex half-plane modes of the halo. Never filter by a packed index.
        push[edge]=np.arange(n)*(k+1)+k
    pull=np.full((n,k+1),-1,np.int32)
    pull.ravel()[push[active]]=np.flatnonzero(active)
    valid=pull>=0
    if valid.sum()!=active.sum() or pull[0,0]!=-1:
        raise ArithmeticError("incorrect frequency map")
    def collect(v):
        return np.ascontiguousarray(np.where(valid,v.ravel()[pull],0.))
    X,Y=collect(x),collect(y)
    hidden=np.maximum(X,abs(Y))==k
    arrays=(push,pull,X,Y,valid,hidden)
    for a in arrays:
        a.flags.writeable=False
    return Packing(*arrays,n,m)


@dataclass(frozen=True)
class Memory(Model):
    scheme: str="wide4"
    subset: str="odd"

    def __post_init__(self):
        super().__post_init__()
        if (self.method not in ("joint","visible","flux","jh") or self.mapping!="clock"
             or self.scheme!="wide4" or self.subset not in SUBSETS or self.every!=1
             or self.folded):
            raise ValueError("unexpected memory law")

    def fft_count(self,n,t):
        if n not in SIZES or t<0 or not isinstance(t,Integral):
            raise ValueError("packing or horizon")
        return float(4*(self.k*t+9*(t>0)))


def layers(src,n,p,folder=FIT):
    if p.method in ("visible","jh"):
        return np.vstack((np.ones(n//2+1),np.zeros((3,n//2+1))))
    records=[v for v in read(folder/"layers.csv") if v["source"]==src and int(v["n"])==n and
             v["subset"]==p.subset and v["method"]==p.method]
    if [int(v["normal"]) for v in records]!=list(range(n//2+1)):
        raise ValueError("incomplete calibration")
    ans=np.array([[float(r[k]) for r in records] for k in ("gain","extra","center","slope")])
    if (not np.isfinite(ans).all() or ans[0,0]!=1 or ans[1,0]!=0 or
            ans[0].min()<.5 or ans[0].max()>1 or ans[1].min()<-.05):
        raise ValueError("invalid estimates")
    return ans


def table(src,n,p,folder=FIT):
    h=DT[src]/p.k
    z=pack(n,p.subset)
    x,y=z.x,z.y
    q=x*x+y*y
    iq=np.divide(1.,q,out=np.zeros_like(q),where=q>0)
    a=np.maximum(x,abs(y)).astype(np.int64)
    g,d,center,slope=layers(src,n,p,folder)[:,a]
    if p.angular:
        d=d+slope*(a*a*iq-center)
    if p.method=="jh":
        # Same fixed splitting as the prior JH control, now also applied on Q.
        r=load(src,n)
        d=(2./p.A)**1.5*r.jh_lambda*q*(q-r.jh_gamma)
    d=np.maximum(-.05,p.rate*d)
    clock=(1.+(q*(h/p.cap)**2)**8)**(-1./16.) if p.cap else np.ones_like(q)
    gain=g*clock
    decay=clock*(.1+NU[src]*q+d)
    filt=np.where(z.valid&~z.hidden,np.exp(-q*(4.*np.pi/n)**2/24.),0.)
    mult=np.where(z.valid,1.+(x>0),0.)
    force=np.zeros_like(q)
    if AXIS[src]:
        force[4,0]=force[-4,0]=-2.
    else:
        force[0,4]=-2.
    force*=clock
    # The forcing shell is visible and has |k|=4. Therefore its energy norm
    # is exactly 1/4 of its enstrophy norm, including the diagonal weight.
    weight=1./gain
    bound=clock*(.1+NU[src]*q) if p.method=="jh" else decay
    slow=bound[z.valid].min()
    fade=np.exp(-slow*h)
    load=-np.sqrt(np.sum(weight*force**2*mult))*np.expm1(-slow*h)/slow
    E=np.exp(-h*decay)
    R=np.exp(-.5*h*decay)
    F=-np.expm1(-h*decay)*force/decay
    if not (slow>0 and np.isfinite(F).all() and 0.<fade<1.):
        raise ValueError("bad time operator")
    info=np.zeros((9,*q.shape))
    info[[0,1,2,7]]=[q,iq,filt,mult]
    co=np.ascontiguousarray([E,R,F,gain,d,clock,weight])
    return info,co,float(fade),float(load)
