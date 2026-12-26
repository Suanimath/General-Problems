"""Estimate a diagonal loss from resolved-band steady balances and a passive prior."""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"cascade"))
from line_model import DRAG, geometry, build


@dataclass(frozen=True)
class Estimates:
    rate: np.ndarray
    uncertainty: np.ndarray
    gain: np.ndarray
    prior: np.ndarray
    outward: np.ndarray
    paired: np.ndarray
    theta: float
    return_rate: float


def merge(power,action,nu,strength=.20,limit=.50):
    """Two equal windows. Gains are regularisation parameters, never error bars."""
    K=power.shape[-1]
    if (power.shape!=(2,K,K) or action.shape!=(2,K) or K<16 or K%4
            or not np.isfinite([strength,limit,nu]).all() or not 0<strength<=1.
            or not 0.<=limit<=1. or not np.isfinite(action).all() or nu<=0.
            or np.any(power<0) or not np.isfinite(power).all() or np.any(power[:,0])
            or np.triu(power,1).any()):
        raise ValueError("inconsistent power or transfer")
    a,b,iq=geometry(K)
    q=a*a+b*b
    P=power.mean(0)
    _,d,stats=build(P,action.mean(0),nu)
    p=d["outward"]
    outer=p>0
    if np.any(np.flatnonzero(outer)<3*K//4):
        raise ArithmeticError("unsafe support")
    W=power.sum(-1)
    if np.any(W[:,outer]<=0):
        raise ArithmeticError("absent band")
    # Direct forcing is excluded. Mask on both numerator and denominator.
    f=action-(power*(DRAG+nu*q)).sum(-1)
    r=np.divide(f,W,out=np.zeros_like(f),where=outer[None,:])
    t=np.divide(f.sum(0),W.sum(0),out=np.zeros(K),where=outer)
    # Median-filter neighbouring half differences after extending only on the outer band.
    h=abs(r[0,outer]-r[1,outer])*.5
    smooth=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(h,1,mode="edge"),3),axis=-1)
    s=np.zeros(K)
    s[outer]=np.sqrt((h*h+smooth*smooth)*.5+(.01*(p[outer]+DRAG+nu*np.arange(K)[outer]**2))**2)
    gain=np.divide((strength*p)**2,(strength*p)**2+s*s,out=np.zeros(K),where=outer)
    d=p+np.clip(gain*(t-p),-limit*p,limit*p)
    theta=stats["theta"]
    L=iq-theta
    low=(np.arange(K)>0)&(np.arange(K)<=K//2)
    coeff=float((P*L*d[:,None]).sum()/(P*L*low[:,None]).sum())
    if not 0.<=coeff<=DRAG*.5:
        raise ArithmeticError("unphysical return")
    return Estimates(t,s,gain,p,d,d-coeff*low,theta,coeff)
