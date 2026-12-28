"""Closed-form F/C geometry with a physical shared spherical cap or air-space stop."""
from r2_closure import physical,G,V,allpairs
from r2_fcscan import choose,proposal,scan
import numpy as np
import sys


def contact(xp,glass,a,ratio,phi,kap):
    # Thickness of first glass = 1 during construction. A common c1 is
    # recovered analytically before constructing the other radii.
    n,m=glass[:,0],glass[:,1]
    c0=(1.-a)*n[:,1]/(n[:,1]-1.)
    heights=1.-c0[:,None]*(n-1.)/n
    Q=(1.+phi)*(1.+kap)
    Y=(n-1.)/m
    Z=(n-m)*heights/m
    c1=((Q*heights[:,2]-heights[:,0])/ratio+
         c0*(Y[:,0]-Q*Y[:,2]))/(Z[:,0]-Q*Z[:,2])
    r=(n[:,1]-1.)*(c0-a*c1)
    return xp.stack((a,r,0.*a,ratio,phi,kap),axis=1)


def cement(xp,rng,rev,style,glass):
    draws=rng.random_sample((len(glass),5))
    A,B,C,D,U=draws.T
    k=style%10
    if k==0:
        a=.54+.36*A;ratio=xp.exp(-1.+2.2*B)
    elif k==1:
        a=1.-xp.exp(-5.5+5.*A);ratio=xp.exp(-3.+6.*B)
    elif k==2:
        a=.15+1.25*A;ratio=xp.exp(-4.+6.*B)
    elif k==3:
        a=.33+.50*A;ratio=xp.exp(-3.4+2.9*B)
    elif k==4:
        a=1.+xp.exp(-4.5+5.*A);ratio=xp.exp(-3.+6.*B)
    else:
        a=.32+.56*A;ratio=xp.exp(-.3+3.9*B)
    if style<10:
        phi=0.*C;kap=0.*D
    else:
        phi=(C-.15)*.00093
        kap=-phi+(D-.5)*.00041
    x=contact(xp,glass,a,ratio,phi,kap)
    z,h=physical(xp,glass,x)
    ok,s=choose(xp,x,z,h,glass,0)
    ok&=(abs(z[:,1]-z[:,2])<3.e-8)&((x[:,1]>0.)==bool(rev))
    z[:,2]=z[:,1]
    if style<20:
        s[:]=6
    else:
        s=xp.where(U<.5,xp.where(h[:,0]>0.,15,5),xp.where(h[:,3]<0.,16,8)).astype(xp.int32)
    return x,z,h,ok,s


def middle(xp,rng,rev,style,glass):
    # First build the actual spherical interfaces, then ensure a plane, if
    # used, is not assumed to cut across either spherical cap.
    x=proposal(xp,rng,rev,style%20,len(glass))
    shift=rng.random_sample(len(glass))
    frac=rng.random_sample(len(glass))
    if style>=20:x[:,2]*=xp.exp(1.+2.6*shift)
    z,h=physical(xp,glass,x)
    ok,_=choose(xp,x,z,h,glass,style)
    a,b=h[:,9],h[:,10];gap=10.*z[:,4]
    c,d=h[:,1],h[:,2]
    u=.5*xp.ones_like(a)
    def sag(c,r):
        return c*r*r/(1.+xp.sqrt(xp.maximum(1.e-7,1.-c*c*r*r)))
    for _ in range(3):
        rad=6.25*abs(a+u*(b-a))
        lo=xp.maximum(0.,sag(c,rad))/gap
        hi=1.+xp.minimum(0.,sag(d,rad))/gap
        u=xp.clip(lo+(hi-lo)*(.02+.96*frac),.0001,.9999)
    s=xp.where(shift<.5,1,2).astype(xp.int32)
    if style>=20:
        ok&=(hi>lo+.001)
        z[:,7]=u;s[:]=4
    return x,z,h,ok,s


def trial(model):
    rng=np.random.RandomState(997)
    P=allpairs()
    for rev in (0,1):
        for style in ([0,1,2,3,4,5,10,11,12,13,15,20,21,22,23,25]if model==cement
                      else [0,1,2,3,10,11,12,20,21,22,30,31,32,33]):
            q=P[rng.randint(len(P),size=10000)]
            if rev:q=q[:,::-1]
            x,z,h,ok,s=model(np,rng,rev,style,G[q])
            if model==cement:
                assert np.all(z[ok,1]==z[ok,2])and np.all(z[ok,4]==0.)
                assert np.all(abs(h[ok,1]-h[ok,2])<3.e-10)
            print(rev,style,int(ok.sum()))


if __name__=='__main__':
    mode=sys.argv[1];algorithm=cement if mode=='cement'else middle
    styles=([0,1,2,3,4,5,10,11,12,13,15,20,21,22,23,25]if mode=='cement'
            else [0,1,2,3,10,11,12,20,21,22,30,31,32,33])
    if len(sys.argv)==2:trial(algorithm)
    else:scan(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),styles,constructor=algorithm)
