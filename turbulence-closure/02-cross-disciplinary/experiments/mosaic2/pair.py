"""Complementary quarter-cell samples, fixed FP32 input, independent FP64 reference."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from twostage.coefficients import FORMULAS

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"mosaic"
for root in (HERE.parent,OLD):
    if str(root) not in sys.path:
        sys.path.append(str(root))
from method import GRIDS,SEEDS,MEASURE,END,DRAG,VISC,step_size,synthetic

# Integer coefficients. C are the cumulative weights for increments.
TAPS={
    "cancel":(np.array([44,233,-212,-14,205])/256.,
              np.array([4622,-921,-1087,4293,-163])/2048.),
    "wide":(np.array([2336,-138,-1861,1711])/2048.,
            np.array([37303,-45603,35925,-1057])/16384.),
    "old":(np.array([9/8,0.,-25/32,21/32]),
           np.array([583,-707,517,-33])/256.),
}
DUAL={"advance":"wide","timed":"phase","center":"half"}


@dataclass(frozen=True)
class Pair:
    label:str
    scheme:str="cancel"
    side:int=15              # M=N*side/16
    rule:str="interlace"    # exact = average shifts at identical field
    mapping:str="clock"
    cap:float=.135
    loss:float=0.
    halves:int=2
    width:float=1.

    def __post_init__(self):
        if (self.scheme not in (*TAPS,*DUAL) or self.side not in (12,14,15,16,18,20,24)
              or self.rule not in ("interlace","exact","grid","biased")
              or self.mapping not in ("symmetric","clock") or self.cap<0. or self.loss<0.
              or not .7<=self.width<=1. or self.halves not in (1,2)
              or self.rule=="interlace" and self.halves!=2 and self.scheme not in DUAL
              or self.scheme in DUAL and (self.halves!=1 or self.rule=="biased")
              or not self.label.isidentifier()):
            raise ValueError("unrecognised design")

    def layout(self,n):
        m=self.side*n//16
        if n not in GRIDS or m%2:
            raise ValueError("mesh")
        return m,min(n//2-1,(m-1)//3 if self.rule=="grid" else int(np.sqrt(2)*m/3))

    def rhs(self,steps):
        count=steps*self.halves
        start=min(4,count)
        if self.scheme in DUAL:
            return (start*4*(1 if self.rule=="grid" else 2)
                    +(count-start)*(4 if self.rule=="exact" else 2))
        return (start*4*(1 if self.rule=="grid" else 2)
                +(count-start)*(2 if self.rule=="exact" else 1))


def factors(n,method,h,nu=VISC,half=True):
    """Indices are [x, y]. Spatial phases are relative to input cell (0,0)."""
    m,k=method.layout(n)
    u=np.rint(np.fft.fftfreq(n)*n).astype(int)
    x=u[:,None]
    y=(np.arange(n//2+1) if half else u)[None,:]
    q=x*x+y*y
    a=np.maximum(np.abs(x),np.abs(y))
    if method.rule=="grid":
        keep=(a<=k)&(3*a<method.width*m)
        norm=3.*a/(m*method.width)
    else:
        keep=(a<n//2)&(9*q<2*(method.width*m)**2)
        norm=np.sqrt(4.5*q)/(m*method.width)
    keep&=q>0
    if np.any(keep&(a>=m//2)) or not keep[0,4]:
        raise ArithmeticError("dealiased mask")
    inv=np.divide(1.,q,out=np.zeros_like(q,float),where=keep)
    screen=np.ones_like(inv) if not method.cap else (1.+(q*(h/method.cap)**2)**8)**(-1./16.)
    w=np.ones_like(inv)
    cin=np.sqrt(screen) if method.mapping=="symmetric" else w
    cout=np.sqrt(screen) if method.mapping=="symmetric" else screen
    factor=w if method.mapping=="symmetric" else screen
    d=factor*(.1+nu*q+method.loss*norm**16)
    assert d[0,0]==DRAG
    force=np.zeros(d.shape,complex)
    force[0,4]=-2.*factor[0,4]*np.exp(4j*np.pi/n)
    if not half:
        force[0,-4]=np.conj(force[0,4])
    phase=np.ones_like(force) if method.rule=="grid" else np.exp(.5j*np.pi*(x+y)/m)
    return x,y,keep,inv,cin,cout,d,force,phase


def bracket(w,m,table,sgn):
    """Full, unnormalised Fourier series advection. w[0,0] packs mean velocity."""
    x,y,keep,inv,cin,cout,d,f,phase=table
    ph=phase if sgn>0 else phase.conj()
    grid=((x%m)*m+y%m)[keep]
    v=1j*cin*w*ph
    a=np.stack((v*y*inv,-v*x*inv,v*x,v*y))
    b=np.zeros((4,m*m),complex)
    b[:,grid]=a[:,keep]
    b[:2,0]=(w[0,0].real,w[0,0].imag)
    u,v,px,py=np.fft.ifft2(b.reshape(4,m,m),norm="forward").real
    t=-np.fft.fft2(u*px+v*py,norm="forward")
    out=np.zeros_like(w)
    out[keep]=t.ravel()[grid]*ph.conj()[keep]*cout[keep]
    return out


def reference(v,p,steps,every,dt=None,viscosity=VISC,fields=False):
    """Direct histories (independent of the GPU transposition), steps in public units."""
    n=len(v)
    if v.shape!=(n,n,1,2) or not steps or not every or steps%every:
        raise ValueError("state or time grid")
    m,k=p.layout(n)
    h=(step_size(n) if dt is None else dt)/p.halves
    tab=factors(n,p,h,viscosity,False)
    x,y,keep,inv,_,_,d,f,_=tab
    a,b=np.fft.fft2(v[:,:,0,:].astype(np.float64),axes=(0,1),norm="forward").transpose(2,0,1)
    w=1j*(x*b-y*a)*keep
    w[0,0]=a[0,0].real+1j*b[0,0].real
    def linear(w,t):
        return np.exp(-t*d)*w-np.expm1(-t*d)*f/d
    twin=p.scheme in DUAL
    if twin:
        from dual import advance
        plan=FORMULAS[DUAL[p.scheme]].floats()
        memory=[]
    else:
        A,B=TAPS[p.scheme]
    def g(w,sign):
        if sign==0:
            return .5*(g(w,1)+g(w,-1))
        return bracket(w,m,tab,sign)
    states=[]
    gb=[]
    result=[]
    E=np.exp(-h*d)
    R=np.exp(-h*d/2)
    for i in range(steps*p.halves):
        sign=(1 if i%2==0 else -1) if p.rule=="interlace" else (0 if p.rule=="exact" else 1)
        if twin:
            w=advance(plan,p.rule,memory,w,h,d,linear,g)
        else:
            rhs=g(w,sign)
            states.insert(0,w)
            gb.insert(0,rhs)
        if not twin and i<4:
            # RK4 uses both phases everywhere. Store the chosen phase in the history.
            l=linear(w,h/2)
            r=linear(w,h)
            z1=g(w,0)
            z2=g(l+.5*h*R*z1,0)
            z3=g(l+.5*h*z2,0)
            z4=g(r+h*R*z3,0)
            w=r+h/6*(E*z1+2*R*(z2+z3)+z4)
        elif not twin:
            w=sum(A[j]*linear(states[j],(j+1)*h)+h*B[j]*np.exp(-(j+1)*h*d)*gb[j]
                  for j in range(len(A)))
        if not twin:
            states=states[:len(A)-1]
            gb=gb[:len(A)-1]
        if (i+1)%(every*p.halves)==0:
            if fields:
                result.append(w)
            else:
                vel=1j*np.stack([y*w*inv,-x*w*inv])
                vel[:,0,0]=w[0,0].real,w[0,0].imag
                u=np.fft.ifft2(vel,norm="forward").real
                result.append(u.transpose(1,2,0)[:,:,None,:])
    return np.array(result)
