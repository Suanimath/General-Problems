"""Estimate one-direction speed quantile from development trajectory 0 only."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import numpy as np
from scipy import fft
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"kf256"))
from development import validation
from run_kf import grid,lowpass,save
from fields import resize


def bounds(u):
    """Off-grid maximum error by Taylor expansion with exact spectral 1-norm."""
    nlarge=2*len(u)
    x,y,q,iq=grid(nlarge)[:4]
    m=resize(u,nlarge)
    v=fft.irfft2(np.array([1j*y*iq*m,-1j*x*iq*m]),norm="forward",workers=1)
    energy=(v*v).mean()
    speed=np.hypot(*v)
    scale=np.sqrt(energy)
    peak=speed.max()/scale
    # At the maximum, derivative of velocity along the maximizing direction vanishes.
    rho=np.sqrt(q)*abs(m)
    residual=(2*rho.sum()-rho[:,0].sum())*(np.pi/nlarge)**2/scale
    return dict(energy=energy,vmax=speed.max(),standardized=peak,upper=peak+residual,
                q99=np.quantile(speed,.99)/scale,q999=np.quantile(speed,.999)/scale,
                kurtosis=(v**4).mean()/(energy**2))


def main(root,out):
    rows=[]
    for n in (32,64):
        for t in range(500):
            w=lowpass(validation(root,t),n)
            rows.append(dict(n=n,t=t,**bounds(w/grid(n)[-1])))
        r=[s for s in rows if s["n"]==n]
        print(n,"initial",r[0])
        for k in ("energy","vmax","standardized","upper","q99","q999","kurtosis"):
            print(k, np.quantile([s[k] for s in r],[.05,.5,.95,.99,1.]))
    save(out,rows)


if __name__=="__main__":
    p=ArgumentParser()
    for k in ("root","out"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
