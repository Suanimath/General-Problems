"""Independent complex-FFT direct reference for JH-Smag and the four storage variants."""
import numpy as np
from scipy.fft import fft2,ifft2
from storage import (Smag,Inertia,DT,NU,grid,table,law,correct,energy)


def bracket(w):
    # Use explicitly signed modes on a 2N grid. Only test K<N/2 outputs.
    n,k=len(w),len(w)//2
    h=2*n
    width=k-1
    axis=np.arange(-width,width+1)
    b=axis[:,None]
    a=axis[None,:]
    z=np.where(a<0,w[-b,abs(a)].conj(),w[b,abs(a)])
    inv=np.divide(1.,a*a+b*b,out=np.zeros_like(z.real),where=(a!=0)|(b!=0))
    def field(spec):
        core=np.zeros((h,h),complex)
        core[b,a]=1j*spec*z
        return ifft2(core,norm="forward",workers=1).real
    u,v=field(b*inv),-field(a*inv)
    adv=-u*field(a)-v*field(b)
    data=fft2(adv,norm="forward",workers=1)
    half=np.zeros_like(w)
    half[axis,:k]=data[axis,:k]
    half[0,0]=0.
    return half


def reference(src,p,x,steps):
    n=len(x)
    op,rows=table(src,n,p)
    a,b=law.MULTISTEP[p.scheme]
    h=DT[src]/p.k
    xk,yk,q,iq,_,filt=grid(n)
    mult=1.+(xk>0)
    ext=op.force/op.decay
    E=np.exp(-h*op.decay)
    R=np.sqrt(E)
    if isinstance(p,Smag):
        mu=0.
        eps=1.
    elif isinstance(p,Inertia):
        mu,eps=rows[7:9]
    else:
        raise TypeError("unrecognized probe")

    def rhs(w):
        adv=bracket(w)
        bare=op.gain*adv
        if isinstance(p,Smag):
            m=mult*abs(w)**2
            gamma=.95*(m*q).sum()/m.sum() if m.sum() else 0.
            lam=(2.*np.pi*p.strength/n)**4*np.sqrt(m.sum())
            return bare+op.clock*(op.shift+lam*q*(gamma-q))*w
        linear=op.force-op.decay*w
        # Evaluate the projection on the full derivative.
        return correct(w,bare+linear,mu,eps)-linear

    def envelope(w):
        a=mult*energy(abs(w)**2,mu,eps)*op.guard
        return np.sqrt(np.array([(a*iq).sum(),a.sum()]))

    w=x/filt
    before=envelope(w)
    saved=[x]
    past=[]
    hits=0
    for t in range(steps):
        initial=rhs(w)
        if t<3:
            k2=rhs(R*(w-ext+.5*h*initial)+ext)
            k3=rhs(R*(w-ext)+ext+.5*h*k2)
            k4=rhs(E*(w-ext)+ext+h*R*k3)
            candidate=ext+E*(w-ext)+(h/6.)*(E*initial+2.*R*(k2+k3)+k4)
        else:
            hist=[(w,initial),*past]
            candidate=ext+sum(E**(i+1)*(a[i]*(y-ext)+h*b[i]*v)
                              for i,(y,v) in enumerate(hist))
        if np.max(abs(candidate*filt))>1.e4 or not np.isfinite(candidate).all():
            raise ArithmeticError("unstable pre-projection")
        past=[(w,initial),*past[:2]]
        limited=op.fade*before+np.array([.25,1.])*op.load
        measured=envelope(candidate)
        f=min(1.,*np.divide(limited,measured,out=np.ones(2),where=measured>0))
        hits+=int(f<1.)
        f=f if p.guard else 1.
        before=f*measured
        w=candidate*f
        saved.append(w*filt)
    return np.stack(saved),hits
