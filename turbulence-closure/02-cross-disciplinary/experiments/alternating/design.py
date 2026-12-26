"""Alternating quadrature on exactly the same visible 64-by-64 archive."""
from dataclasses import dataclass,replace
from pathlib import Path
from numbers import Integral
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TRANSPORT=ROOT/"transport"
sys.path.insert(0,str(TRANSPORT))
from law import Model,MULTISTEP,grid

N=64
G=96
FORMULAS={
    "wide":MULTISTEP["wide4"],
    "cancel":(np.array([44,233,-212,-14,205])/256.,
              np.array([4622,-921,-1087,4293,-163])/2048.),
    "second":(np.array([-74,1377,-22,-1162,159,746])/1024.,
              np.array([15994,7487,-17093,6395,14047,-934])/8192.),
    "third":(np.array([-747,1558,1250,-1168,-1150,599,682])/1024.,
             np.array([14804,19795,-14399,-15089,17017,11554,-1162])/8192.),
    "low":(np.array([1176,1728,-910,-894,617,462,75,292,-498])/2048.,
           np.array([32056,-4925,-28936,28958,-984,-1825,6992,-11960,1120])/16384.)
}
for pair in FORMULAS.values():
    for v in pair:
        v.flags.writeable=False

PADS={"checker":48,"oct68":68,"oct70":70,"oct72":72,"oct80":80,"full":96}
MODES=("alternate","fixed","average")


@dataclass(frozen=True)
class Design(Model):
    """'scheme' selects the parent's common linear operators; formula is the time law."""
    scheme: str="wide4"
    rule: str="checker"
    mode: str="alternate"
    formula: str="cancel"
    aligned: bool=False

    def __post_init__(self):
        super().__post_init__()
        if (self.scheme!="wide4" or self.method not in ("line","visible","jh","joint")
              or self.mapping!="clock"
              or self.formula not in FORMULAS or self.rule not in PADS or self.mode not in MODES
              or self.rule=="full" and self.mode!="fixed"
              or self.aligned and self.method!="line"):
            raise ValueError("unsupported quadrature, time law or operator")

    @property
    def coefficients(self):
        return FORMULAS[self.formula]

    @property
    def start(self):
        # Synchronize both the gate refresh and the capture on a four-step boundary.
        return ((len(self.coefficients[0])+2)//4)*4

    @property
    def width(self):
        return PADS[self.rule]

    @property
    def tiles(self):
        return 2 if self.rule=="checker" else 1

    def calls(self,frames):
        if frames<0 or not isinstance(frames,Integral):
            raise ValueError("invalid horizon")
        if frames==0:
            return (0,0)
        s=self.k*frames
        if s<self.start:
            raise ValueError("incomplete startup")
        boot=4*self.start
        advance=s-self.start
        nonlinear=boot*(1 if self.mode=="fixed" else 2)+advance*(2 if self.mode=="average" else 1)
        # A copy with folded=False is used only for adverse accounting.
        gates=boot+advance//self.every if self.method=="line" else 0
        return nonlinear,gates

    def fft_count(self,n,frames):
        if n!=N:
            raise ValueError("grid")
        adv,gates=self.calls(frames)
        ratio=(self.width/G)**2*np.log(self.width)/np.log(G)
        return float(adv*4*self.tiles*ratio+gates*(2.+4./G if self.folded else 4.))


def design(p,**options):
    if p.scheme!="wide4":
        raise ValueError("unexpected base")
    return replace(Design(**vars(p)),**options)


def support(p,x,y):
    """Strict visible slots plus, where used, the entire generated first outer layer."""
    active=np.maximum(abs(x),abs(y))<=N//2
    if p.rule.startswith("oct"):
        active&=3*(abs(x)+abs(y))<2*p.width
    return active


def cis(turns):
    # The four self-conjugate slots have exact phases 1, i, -1, -i.
    a=4.*np.asarray(turns)
    return np.where(a==np.rint(a),np.array([1.,1j,-1.,-1j])[np.rint(a).astype(int)%4],
                    np.exp((.5j*np.pi)*a))


def layout(p):
    """Map G half-spectrum to each velocity tile, then back to the original k.

    Missing = -1. A conjugate read is encoded by adding the size of a half plane.
    Velocity multipliers must use the pre-folding wavenumber.
    """
    m=p.width
    y,x=np.indices((m,m//2+1))
    check=p.rule=="checker"
    slots=[]
    for ax,ay in (((0,0),(0,1),(1,0),(1,1)) if check else ((0,0),)):
        k=x-m*ax
        l=y-m*ay if check else np.where(2*y>m,y-m,y)
        mask=support(p,k,l)
        i=np.where(k<0,-l,l)%G*(G//2+1)+abs(k)
        i+=np.where(k<0,G*(G//2+1),0)
        slots.append(np.where(mask,i,-1))
    # Use only the visible input/output slots. The input ring is never an output.
    l,k=np.indices((N,N//2+1))
    l=np.where(2*l>N,l-N,l)
    a=np.maximum(abs(k),abs(l))
    active=(a>0)&(a<N//2)&support(p,k,l)
    j=np.where(2*k>m,(-l)%m*(m//2+1)+m-k+m*(m//2+1),l%m*(m//2+1)+k)
    route=np.where(active,j,-1)
    def shifts(u,v):
        if check:
            # Color c comprises the two translates (c,0), (c+1,1) in units 2π/96.
            return np.array([cis(u/G),cis((u+v)/G)])
        if p.rule=="full":
            return np.ones((1,*u.shape),complex)
        return np.array([cis((u+v)/(4*m))])
    y=np.where((2*y>m)&(not check),y-m,y)
    return (np.ascontiguousarray(slots,dtype=np.int32),np.ascontiguousarray(route,dtype=np.int32),
            np.ascontiguousarray(shifts(x,y)),np.ascontiguousarray(shifts(k,l)))
