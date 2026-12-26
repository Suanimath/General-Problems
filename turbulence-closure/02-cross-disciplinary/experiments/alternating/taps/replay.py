"""Independent numerical check using direct histories and the two-step map.

Reads only the exact certificates and the coefficients. Does not use the
polynomial isolation, transfer functions, transposed solver or optimizer.
"""
from fractions import Fraction
from pathlib import Path
import json

import numpy as np

from formulas import METHODS


HERE=Path(__file__).resolve().parent


def mid(pair):
    return (float(pair[0])+float(pair[1]))/2


def direct(a,b,u,v):
    """Monodromy with (U+V) on the first half-step and (U-V) on the second."""
    d=len(u)
    n=len(a)*d
    def transition(sign):
        m=np.eye(n,k=-d,dtype=complex)
        for j,(x,y) in enumerate(zip(a,b)):
            m[:d,j*d:(j+1)*d]=x*np.eye(d)+1j*y*(u+sign*((-1)**j)*v)
        return m
    return transition(-1)@transition(1)


def scalar(a,b,info):
    edge=mid(info["scalar_radius"])
    s=len(a)
    fine=np.arange(701)*.001
    theta=np.r_[fine,np.linspace(.70,edge-1.e-7,501),edge+1.e-7]
    mats=np.zeros((len(theta),s,s),complex)
    mats[:,1:,:-1]=np.eye(s-1)
    mats[:,0,:]=a+1j*theta[:,None]*b
    poles=np.linalg.eigvals(mats)
    mod=abs(poles)
    assert mod[:-1].max()<1.+2.e-12 and mod[-1].max()>1.+1.e-9
    assert abs(np.sort(mod[0])[-2]-mid(info["schur_radius"]))<5.1e-9
    val=1.+0.j
    obs=[]
    nuisance=0.
    for k,t in enumerate(fine):
        pick=np.argmin(abs(poles[k]-val))
        val=poles[k,pick]
        if k<=560:
            nuisance=max(nuisance,float(np.delete(mod[k],pick).max()))
        if k in (200,400,560,700):
            obs.append(dict(theta=float(t),error=float(abs(val-np.exp(1j*t))),
                            phase_lag=float(t-np.angle(val)),loss=float(1.-abs(val))))
    return dict(inside=float(mod[-2].max()),outside=float(mod[-1].max()),
                branch=obs,parasitic_through_056=nuisance)


def check_witness(a,b,example):
    if "a" in example:
        u=np.array([[mid(example["a"])]])
        v=np.array([[mid(example["b"])]])
    elif "U22" in example:
        u=np.diag([mid(example["U11"]),mid(example["U22"])])
        z=mid(example["V12_real"])-1j*mid(example["minus_V12_imag"])
        v=np.array([[0.,z],[z.conjugate(),0.]])
    else:
        p=mid(example["U11"])
        z=(mid(example["V12_real"])+1j*mid(example["V12_imag"]))*mid(example["V12_factor"])
        u=np.diag([p,-p])
        v=np.array([[0.,z],[z.conjugate(),0.]])
    t=float(Fraction(example["t"]))
    growth=float(Fraction(example["growth"] if "U22" in example else example["growth_per_half_step"]))
    mu=((1.+growth)*(1.+1j*t)/(1.-1j*t))**2
    eig=np.linalg.eigvals(direct(a,b,u,v))
    closest=eig[np.argmin(abs(eig-mu))]
    # The witnesses are deliberately reconstructed from rounded decimal intervals.
    assert abs(closest-mu)<2.e-10 and abs(closest)>1.
    budget=max(np.linalg.norm(u+v,2),np.linalg.norm(u-v,2))
    return dict(budget=float(budget),two_step_modulus=float(abs(closest)),
                mismatch=float(abs(closest-mu)))


def random_pairs(a,b,limit):
    rng=np.random.default_rng(241230)
    d=3
    def matrix():
        x=rng.standard_normal((d,d))+1j*rng.standard_normal((d,d))
        return x+x.T.conj()
    peak=0.
    neutral=0
    for j in range(120):
        v=matrix()
        if j%3==0:
            u=np.diag([1.,-2.,0.])
        elif j%3==1:
            u=np.zeros((d,d))
        else:
            u=matrix()
        scale=.99999*limit/max(np.linalg.norm(u+v,2),np.linalg.norm(u-v,2))
        P=direct(a,b,u*scale,v*scale)
        vals=np.linalg.eigvals(P)
        peak=max(peak,float(abs(vals).max()))
        if j%3!=2:
            count=1 if j%3==0 else 3
            nullity=len(P)-np.linalg.matrix_rank(P-np.eye(len(P)),tol=2.e-10)
            assert nullity==count and np.count_nonzero(abs(vals-1.)<2.e-10)==count
            neutral+=count
    assert peak<1.+2.e-12
    return dict(trials=120,neutral_eigenvalues=neutral,max_modulus=peak)


def check():
    data=json.loads((HERE/"certificates.json").read_text())
    cases=json.loads((HERE/"witnesses.json").read_text())
    small=json.loads((HERE/"weak.json").read_text())
    out={}
    for name,m in METHODS.items():
        a=np.array(m.anum)/m.aden
        b=np.array(m.bnum)/m.bden
        c=np.cumsum(a)[:-1]-1
        for arr in (a,b,c):
            assert np.array_equal(arr,arr.astype(np.float32))
        assert np.array_equal(c,np.array(m.cnum)/m.aden)
        result=scalar(a,b,data[name])
        if name=="cancel":
            result["unstable"]=[check_witness(a,b,r) for r in cases[name]]
        else:
            bound=mid(data[name]["skew"]["radius"])
            result["below"]=random_pairs(a,b,bound)
            result["above"]=check_witness(a,b,cases[name])
            assert 0.<result["above"]["budget"]-bound<5.e-9
            row=small["methods"][name]
            probe=row["growing_example"]
            sample=check_witness(a,b,probe)
            sample["difference"]=abs(complex(mid(probe["V12_real"]),mid(probe["minus_V12_imag"])))
            assert float(row["norm_V"][0])<=sample["difference"]<=float(row["norm_V"][1])
            assert sample["budget"]<.72 and sample["mismatch"]<1.e-13
            result["small_difference"]=sample
        out[name]=result
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(check(),indent=2,allow_nan=False))
