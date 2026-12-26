"""Extra diagonal degree of freedom per square layer to balance mean energy too."""
from pathlib import Path
import sys
from argparse import ArgumentParser
import numpy as np
from profile_fit import HERE,SIZES,MIN_BACK,coefficients,check,save,read
from training import samples
from transfer import allowed,resize,jacobian,grid
sys.path.insert(0,str(HERE/"ring_fit"))
from calibrate import directional,raw_bracket

KINDS=("joint","line","ring")


def radial(k):
    x,y=np.indices((k,k))
    q=x*x+y*y
    iq=np.divide(1.,q,out=np.zeros_like(q,dtype=float),where=q>0)
    v=(x>0)&(y<=x)
    return iq,x*x*iq,v


def fit(data):
    """Orthogonalize z=q_normal^2/q within layer. Preserve the previous gain."""
    s=data.sum(axis=-1)
    g,a=coefficients(s,"joint")
    iq,z,active=radial(len(g))
    u=data[0]
    base=np.divide((u*z).sum(axis=-1),s[0],out=np.zeros_like(g),where=s[0]>0)
    h=(z-base[:,None])*active
    den=(u*h*h).sum(axis=-1)
    val=(h*(data[2]+(g[:,None]-1.)*data[7])).sum(axis=-1)
    slope=np.divide(val,den,out=np.zeros_like(g),where=den>1.e-12*s[0])
    delta=(slope[:,None]*h).min(axis=-1)
    scale=np.divide(a-MIN_BACK,-delta,out=np.ones_like(g),where=delta<0.)
    slope*=np.minimum(1.,scale)
    return g,a,base,slope,scale


def evaluate(data,params,full):
    g,a,base,slope,scale=params
    iq,z,active=radial(len(g))
    gain=g[:,None]*np.ones_like(z)
    drift=a[:,None]+(full*slope[:,None])*(z-base[:,None])*active
    W,_,dz,_,_,_,_,cross,_=data
    diff=drift*W-(gain-1.)*cross-dz
    true=dz-cross
    bias=lambda u:float((diff*u).sum()/(true*u).sum())
    inf=lambda u:float(abs((diff*u).sum(axis=-1)).max())
    v=check(data,gain,drift)
    return dict(error2=v["residual"],fraction=v["explained"],Z_bias=bias(1.),
             E_bias=bias(iq),max_layer_Z=inf(1.),max_layer_E=inf(iq),minimum=v["a_min"],
             changed=int(np.sum(scale<1.)) if full else 0)


def calibrate(src,states,first,length):
    out={(method,n):np.zeros((2,9,n//2,n//2))
                         for n in SIZES for method in KINDS}
    count=0
    for i,raw in states:
        if i<first:
            continue
        if i!=first+count:
            raise ArithmeticError("sample order")
        true=jacobian(raw,max(SIZES))
        for n in SIZES:
            w=resize(raw,n)
            target=resize(true,n)
            for m in KINDS:
                j=jacobian(w,n) if m=="joint" else raw_bracket(w,m)
                a=directional(w,target,j)
                out[m,n][int(count>=length//2)]+=a/(length//2)
        count+=1
        if count%50==0:
            print(src,count,flush=True)
    if count!=length or length%2:
        raise ArithmeticError("invalid calibration")
    return out


def main(root,folder):
    stats=[]
    coeff=[]
    for src,states,first,length in (("case1",samples(root/"dns"),0,100),
                                      ("kf",allowed(root/"kf"/"dev-first"),10,490)):
        data=calibrate(src,states,first,length)
        for (m,n),t in data.items():
            s=t.mean(axis=0)
            for part,l,r in (("first",t[0],t[1]),("last",t[1],t[0]),("same",s,s)):
                params=fit(l)
                spec=dict(source=src,n=n,method=m)
                for full in (False,True):
                    res=evaluate(r,params,full)
                    stats.append(dict(**spec,partition=part,corrected=full,**res))
                if part=="same":
                    if res["max_layer_Z"]>1.e-11 or res["minimum"]<MIN_BACK-1.e-12:
                        raise ValueError("constraint")
                    for j,(g,a,u,b,scale) in enumerate(zip(*params,strict=True)):
                        coeff.append(dict(**spec,normal=j,gain=g,extra=a,center=u,
                                          slope=b,limited=bool(scale<1.)))
    save(folder/"angular.csv",coeff)
    save(folder/"angular_check.csv",stats)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("folder",type=Path)
    main(**vars(p.parse_args()))
