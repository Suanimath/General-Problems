"""Unfused host checks of the edge response. Independent full-step implementation."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"sweep"))
from reference import Grid,quadratic,multiplier,ring,extend,predict


def cn(v,steps,dt,m,tail,atten,edge,jh_gain,protect,nu=.001):
    n=len(v)
    g=Grid(n,nu=nu,filtered=False,forced=False)
    w=v/g.gauss
    a=(0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.)
    b=(0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257)
    c=(.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681)
    f=np.zeros_like(w)
    f[4,0]=f[-4,0]=-2.
    d=g.h-np.maximum(g.x,abs(g.y))
    T=np.sqrt(1.-np.where((d>0)&(d<g.h),atten*2/(1.+2.**(d-1)),0.))
    fade=np.exp(-dt*(.1+nu))
    load=(1.-fade)*np.sqrt(8.)/(.1+nu)
    def norm(x,A):
        return np.sqrt(g.dot(x,A*x))
    fields=[v.copy()]
    gains=[]
    for step in range(steps):
        z=ring(w) if m=="line" else extend(w) if m=="fast" else np.zeros_like(w)
        start=w
        h=0.
        for t in range(5):
            p=T*quadratic(T*w,z,2*n)
            l=multiplier(g,m,w,p,tail,edge,jh_gain)
            y=p+l*w
            if not t and not step:
                rhs=g.gauss*y
            h=b[t]*h+y+f
            r=.5*dt*(a[t+1]-a[t])*(nu*g.q+.1)
            w=((1-r)*w+c[t]*dt*h)/(1+r)
        red=min([1.]+[(fade*norm(start,x)+s*load)/norm(w,x)
                for x,s in ((1.,1.),(g.iq,.25)) if norm(w,x)])
        gains.append(red if protect else 1.)
        if protect:
            w=w*red
        fields.append(w*g.gauss)
    return rhs,np.stack(fields),np.array(gains)


def simulate(trial,v,steps,dt):
    j=trial
    opts=dict(tail=j.tail,atten=j.atten,edge=j.edge,jh_gain=j.jh_gain)
    if j.family=="sweep":
        return predict(v,steps,dt,j.model,**opts,reach=j.reach,law=j.law,
                       semi=j.semi,damp=j.damp,protect=j.protect)
    return cn(v,steps,dt,j.model,**opts,protect=j.family=="guard" or (
        j.family=="cn" and j.model!="jh"))
