"""Rotational invariants on complementary grids for the Mosaic forward task."""
from dataclasses import dataclass,replace
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"mosaic2"
for root in (PREV,HERE.parent):
    if str(root) not in sys.path:
        sys.path.append(str(root))
from pair import OLD,Pair,DUAL,TAPS,GRIDS,SEEDS,MEASURE,END,VISC,DRAG,step_size,synthetic


@dataclass(frozen=True)
class Shape(Pair):
    side:int=16
    cap:float=0.
    support:str="octagon"

    def __post_init__(self):
        super().__post_init__()
        if (self.support not in ("octagon","disk") or self.scheme not in TAPS or
                self.halves!=2 or self.rule=="grid" or self.width!=1.):
            raise ValueError("unknown momentum scheme")

    def layout(self,n):
        m,k=super().layout(n)
        return m,min(n,m)//2-1 if self.support=="octagon" else k


@dataclass(frozen=True)
class Spectral:
    label:str="fourier"


def geometry(n,p,h,viscosity=VISC,half=False):
    """Keep an injective set of Fourier slots, even when quadrature is narrower."""
    m,_=p.layout(n)
    k=np.rint(np.fft.fftfreq(n)*n).astype(int)
    x,y=k[:,None],(np.arange(n//2+1) if half else k)[None,:]
    q=x*x+y*y
    inf=np.maximum(abs(x),abs(y))
    one=abs(x)+abs(y)
    cut=(q>0)&(2*inf<min(m,n))
    if p.support=="octagon":
        keep=cut&(3*one<2*m)
        norm=np.maximum(2.*inf/m,1.5*one/m)
    else:
        keep=cut&(9*q<2*m*m)
        norm=np.sqrt(4.5*q)/m
    if not keep[0,4]:
        raise ValueError("forcing cannot be discarded")
    iq=np.divide(1.,q,out=np.zeros_like(q,float),where=keep)
    screen=(1+(q*(h/p.cap)**2)**8)**(-1./16) if p.cap else np.ones_like(iq)
    if p.mapping=="symmetric":
        left=right=np.sqrt(screen)
        clock=np.ones_like(iq)
    else:
        left,right,clock=np.ones_like(iq),screen,screen
    d=clock*(DRAG+viscosity*q+p.loss*norm**16)
    f=np.zeros_like(iq,dtype=complex)
    f[0,4]=-2.*clock[0,4]*np.exp(4j*np.pi/n)
    if not half:
        f[0,-4]=f[0,4].conjugate()
    phase=np.exp(.5j*np.pi*(x+y)/m)
    return x,y,keep,iq,left,right,d,f,phase


def curl_div(w,m,table,sign):
    """Full frequency plane and three separate tensor components for the CPU oracle."""
    x,y,keep,iq,left,right,d,f,phase=table
    shift=phase if sign>0 else phase.conj()
    at=((x%m)*m+(y%m))[keep]
    coeff=1j*shift*w*iq*left
    b=np.zeros((2,m*m),complex)
    b[:,at]=(coeff[keep]*np.stack(np.broadcast_arrays(y,-x))[:,keep])
    b[:,0]=[w[0,0].real,w[0,0].imag]
    u,v=np.fft.ifft2(b.reshape(2,m,m),norm="forward").real
    uu,uv,vv=np.fft.fft2(np.stack([u*u,u*v,v*v]),norm="forward").reshape(3,-1)[:,at]
    a,b=np.broadcast_arrays(x,y)
    a,b=a[keep],b[keep]
    out=np.zeros_like(w)
    out[keep]=(a*(a*uv+b*vv)-b*(a*uu+b*uv))*np.conj(shift[keep])*right[keep]
    return out


def cpu(v,p,steps,every,dt=None,viscosity=VISC,fields=False):
    """Implement the integrating-factor histories in direct form, complex128."""
    n=len(v)
    if (v.shape!=(n,n,1,2) or steps<1 or every<1 or steps%every or
            not isinstance(p,Shape)):
        raise ValueError("state or time grid")
    m,_=p.layout(n)
    h=.5*(step_size(n) if dt is None else dt)
    tab=geometry(n,p,h,viscosity)
    x,y,keep,iq,_,_,d,f,_=tab
    raw=np.moveaxis(v[:,:,0,:].astype(np.float64),-1,0)
    a,b=np.fft.fft2(raw,norm="forward")
    w=1j*(x*b-y*a)*keep
    w[0,0]=complex(a[0,0].real,b[0,0].real)
    def force(u,sgn):
        if sgn:
            return curl_div(u,m,tab,sgn)
        return .5*(force(u,1)+force(u,-1))
    def linear(u,j):
        return np.exp(-j*h*d)*u-np.expm1(-j*h*d)*f/d
    A,B=TAPS[p.scheme]
    E=np.exp(-d*h)
    H=np.exp(-d*h/2.)
    history=[]
    frames=[]
    for i in range(2*steps):
        sign={"exact":0,"interlace":1-2*(i%2),"biased":1}[p.rule]
        g=force(w,sign)
        history.insert(0,(w,g))
        if i<4:
            u=linear(w,.5)
            v1=linear(w,1.)
            k1=force(w,0)
            k2=force(u+(h*.5)*H*k1,0)
            k3=force(u+(h*.5)*k2,0)
            k4=force(v1+h*H*k3,0)
            w=v1+(h/6.)*(E*k1+2.*H*(k2+k3)+k4)
        else:
            w=sum(a*linear(u,j)+h*b*E**j*z
                  for j,(a,b,(u,z)) in enumerate(zip(A,B,history,strict=True),1))
        history=history[:len(A)-1]
        if not (i+1)%(2*every):
            if fields:
                frames.append(w)
            else:
                uv=1j*np.stack([y*w*iq,-x*w*iq])
                uv[:,0,0]=[w[0,0].real,w[0,0].imag]
                s=np.fft.ifft2(uv,norm="forward").real
                frames.append(np.moveaxis(s,0,-1)[:,:,None,:])
    return np.array(frames)
