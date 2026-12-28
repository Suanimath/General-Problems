"""Fourth-order optical path of a two-element Gaussian layout.

The power of this shortcut is that the stop parameter enters the meridional
aberrations exactly quadratically. No real ray or per-ray inverse aiming is
needed to choose a candidate aperture. Exact rays must follow any shortlist.
"""
import numpy as np
import json
import sys
from pathlib import Path
from base import G,N,V,names,load,measure


def product(a,b):
    x,y=a
    u,v=b
    return np.stack((x*x*u*u, .5*x*u*(x*v+y*u),
                     .5*(x*x*v*v+y*y*u*u), x*y*u*v))


def terms(z,i,shift=0.):
    n,m=N[i]
    nn=(1.,n,1.,m,1.)
    F=1./(100.+z[8])
    p=np.zeros(4);petzval=0.; stops=[];c=[]
    u=np.array([0.,1.]);h=np.array([1.,-shift])
    for j in range(4):
        n,m=nn[j],nn[j+1]
        v=u/n
        k=z[j]/100. if j<3 else (u[0]+F)/((m-n)*h[0])
        c.append(k);stops.append(h[1]/h[0]+shift)
        t=10*z[j+3] if j<3 else h[0]/F
        phi=(m-n)*k;petzval+=phi/(m*n)
        u=u-phi*h
        w=u/m
        p+=-phi*k*k*product(h,h)+2.*k*(m*product(h,w)-n*product(h,v))-m*t*product(w,w)
        h=h+t*w
    assert abs(h[0])<1.e-12 and abs(h[1]-1./F)<1.e-9
    assert abs(abs(p[2]-p[3])-abs(petzval))<1.e-10
    return p,petzval,stops


def rms(p,f=101.,R=6.25):
    s,c,z,l=p
    g=np.sin(np.deg2rad([0.,1.5,3.]))**2
    return 1.e3*f*np.array([s*R**3/12., c*R**2*np.sqrt(g.mean()/6.),
         (z+l)*R*np.sqrt(g.var()/8.), l*R*np.sqrt((g*g).mean()/8.)])


def describe(tag):
    x,i,slot=load(tag)
    if 5<=slot<=8 or slot>=15:x[2]=x[1];x[4]=0.
    a,P,u=terms(x,i)
    f=100.+x[8]
    best=0 if slot in (10,15)else 3 if slot in (11,16)else slot%5
    p=a if not best else terms(x,i,u[best] if best<4 else u[1]+(u[2]-u[1])*x[7])[0]
    print(tag,'S,C,Z,L',p,'P',P,'Z-L',p[2]-p[3],'shifts',u)
    print('RMS components',rms(p,f),'total',np.linalg.norm(rms(p,f)))
    return dict(label=tag,Seidel=p.tolist(),P_per_mm=P,heights_of_unit_field=u,rms_um=rms(p,f).tolist())


if __name__=='__main__':
    out=[describe(tag)for tag in sys.argv[1:]]
    Path('runs/r2_wave.json').write_text(json.dumps(out,indent=2)+'\n')
