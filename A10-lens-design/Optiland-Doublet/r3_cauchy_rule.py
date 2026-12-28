"""Continue the colour moments to the leading Cauchy dispersion coordinate.

The three wavelengths alone determine the target, before reading the catalogue.
The numerical path is a way to get close. The existence proof at the endpoint
uses a fresh exact Jacobian and exact rational spectral coordinates.
"""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import numpy as np
import sys,json
import r3_spectralrule as sp
from r3_spectralcheck import check


def gap():
    a,b,c=(1/F(x)**2 for x in ('.4861327','.5875618','.6562725'))
    return (a-b)/(b-c)


def basis(k):
    return ((1,1,1),((2*k+1)/(k+1),(1-k)/(k+1),-(k+2)/(k+1)),(1/(k+1),-1,k/(k+1)))


def path(row,total=16):
    x=np.array(row['x'])
    d=row['degree']
    records=[]
    for j in range(1,total+1):
        r=F(2)+(gap()-2)*F(j,total)
        sp.COLOUR=basis(float(r))
        model=sp.System(d,row['code'])
        for i in range(24):
            u,C=model.fun(x)
            error=np.max(abs(u))
            if error<8.e-15:break
            slack=np.minimum(x,1.-x)
            # A short move measured in units of distance to the nearest constraint.
            scale=np.minimum(.16,slack+.00001)
            dx=np.linalg.lstsq(C*scale[None,:],-u,rcond=1.e-14)[0]*scale
            step=min(1.,.6/np.max(abs(dx)/slack))
            for h in range(30):
                t=x+step*dx
                if np.linalg.norm(model.fun(t)[0])<np.linalg.norm(u):break
                step*=.5
            if h==29:break
            x=t
        error=float(np.max(abs(model.fun(x)[0])))
        assert error<1.e-10 and x.min()>0 and x.max()<1,(j,d,error)
        records.append([float(r),i,error,float(min(x.min(),1.-x.max()))])
    return dict(x=x.tolist(),degree=d,code=row['code']),records


def run(tag='r3cauchy',src='r3spectrum',steps='16'):
    initial=sp.COLOUR;result=[]
    file=Path('runs/'+src+'.json')
    rows=json.loads(file.read_bytes())['tests']
    a=gap()
    try:
        for row in rows:
            seed,history=path(row,int(steps))
            sp.COLOUR=basis(a)
            t=check(seed,(float(a),0.,-1.))
            t['history']=history;result.append(t)
    finally:
        sp.COLOUR=initial
    out=dict(wavelength_um=['.4861327','.5875618','.6562725'],ratio=str(a),
        source=sha256(file.read_bytes()).hexdigest(),tests=result)
    dest=Path('runs/'+tag+'.json')
    assert not dest.exists()
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

