"""Test the optical path against an independent vector calculation and the pupil shift theorem."""
import json
from pathlib import Path
import math
import numpy as np
from audit import System,pupil
from r2_wave import terms,rms
from base import load


def check(name):
    z,i,s=load(name)
    if 5<=s<=8 or s>=15:z[2]=z[1];z[4]=0.
    q=json.loads(Path("models/"+name+".report.json").read_text())
    lens=System(q)
    f=lens.efl
    raw,P,stops=terms(z,i)
    j=0 if s in (10,15)else 3 if s in (11,16)else s%5
    assert j<4
    shift=stops[j]
    S,C,Z,L=raw
    t=S*shift*shift-2*C*shift
    theory=np.array([S,C-S*shift,Z+t,L+t])
    recompute=terms(z,i,shift)[0]
    err=np.max(abs(theory-recompute))
    assert err<1.e-12 and abs(Z-L+P)<1.e-12
    # Physical stop maps to a circular entrance pupil of radius 6.25.
    # Use Gaussian rather than submitted focus before analytic projection.
    lens.z[-1]-=z[6]*.1
    pu,w=pupil(8,20)
    rx,ry=pu*6.25
    S,C,Z,L=theory
    angles=np.sin(np.deg2rad([0.,1.5,3.]))
    cases=[]
    def center(v):return v-(v@w)[:,None]
    def project(F):
        R=np.array([rx,ry])
        t=np.mean([np.sum(v*R@w)for v in F])/np.sum(R*R@w)
        return F-t*R[None,:,:]
    def norm(F):return 1.e3*np.sqrt(np.mean(np.sum(F*F,axis=1)@w))
    for v in angles:
        a=.5*S*(rx**2+ry**2)+C*ry*v+.5*Z*v**2
        b=.5*C*(rx**2+ry**2)+L*ry*v
        cases.append(center(f*np.array([a*rx,a*ry+b*v])))
    approx=project(np.array(cases))
    third=norm(approx)
    exact=np.linalg.norm(rms(theory,f))
    assert abs(exact-third)<1.e-9
    entries=[]
    for scale in (1., .5, .25, .125, .0625, .03125):
        actual=[]
        for v in angles:
            angle=np.rad2deg(np.arcsin(scale*v))
            xy=lens.trace(angle,1,scale*pu)[0]
            actual.append(center(xy)/scale**3)
        T=project(np.asarray(actual))
        entries.append(dict(scale=scale, scaled_fit_um=norm(T), scaled_error_um=norm(approx-T)))
    ratio=entries[-1]['scaled_error_um']/entries[-2]['scaled_error_um']
    assert .22<ratio<.28
    print(name,"coeff err",err,"third",third,"ratio",ratio)
    return dict(canonical=name,petzval=P,max_shift_error=err,third_order_um=third,
                fields=entries,final_error_ratio=ratio)


if __name__=='__main__':
    docs=[check(a) for a in ("plane","nominal","alt11","alt6","track150")]
    Path('runs/r2_check.json').write_text(json.dumps(docs,indent=2)+"\n")
