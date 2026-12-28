"""Real-ray synthesis by angular momentum about successive sphere centres.

Input pairs contain two ray labels on the first vertex plane. Normalization by
the ray height is useful at small heights and permits a paraxial member.
Four rear geometric unknowns follow from two linear solves. No paraxial
approximation is made to a finite ray, even for chromatically distinct pairs.
"""
import numpy as np
from pathlib import Path
from r3_pencil import data,report
from audit import System
from base import measure,load
import json,sys


def chi(n,x):
    return np.arcsin(x)-np.arcsin(x/n)


def front(R,S,t,n,q,theta=0.):
    a0=np.cos(theta)+R*np.sin(theta)/np.where(q==0.,1.,q)
    alpha=theta-chi(n,q*a0/R)
    with np.errstate(invalid='ignore',divide='ignore'):
        r=np.where(q!=0.,n*np.sin(alpha)/q,-(n-1.)/R)
    a=a0+(t+S-R)*r
    air=alpha+chi(n,q*a/S)
    with np.errstate(invalid='ignore',divide='ignore'):
        v=np.where(q!=0.,np.sin(air)/q,r/n+(1.-1./n)*a/S)
    return a,air,v


def back(m,q,p,z):
    phi=np.arcsin(q*p)
    beta=phi-chi(m,q*z)
    with np.errstate(invalid='ignore',divide='ignore'):
        P=np.where(q!=0.,m*np.sin(beta)/q,m*p-(m-1.)*z)
    return beta,P


def linear(u,v,r):
    # u*X - v*Y = r; first axis must index the two independent rays.
    den=v[0]*u[1]-u[0]*v[1]
    return (v[0]*r[1]-r[0]*v[1])/den,(u[0]*r[1]-r[0]*u[1])/den


def solve_front(opt,m,q,p,z,S):
    a,air,v=opt
    beta,P=back(m,q,p,z)
    delta=air-beta
    with np.errstate(invalid='ignore',divide='ignore'):
        eta=np.where(q!=0.,m*np.sin(delta)/(q*np.sqrt((m-1.)**2+4*m*np.sin(delta*.5)**2)),
                     (m*v-P)/(m-1.))
    R2,D12=linear(eta,v,a)
    R3,D23=linear(z,P,R2*eta)
    gap=D12-R2+S;u=D23-R3+R2
    ok=np.all((m*np.cos(delta)>=1.)&(abs(q*eta)<=1.)&(abs(q*z)<=1.),axis=0)
    return R2,R3,gap,u,ok


def solve(R,S,t,n,m,q,p,z,theta=0.):
    return solve_front(front(R,S,t,n,q,theta),m,q,p,z,S)


def observed(key,k,q,theta):
    lens=System(report(key))
    def yy(i,r,a):return lens.trace(a,i,np.array([[0.],[r/6.25]]))[0][1,0]
    b=np.array([yy(i,r,a)for i,r,a in zip(k,q,theta)])
    lens.z[-1]+=65.
    c=np.array([yy(i,r,a)for i,r,a in zip(k,q,theta)])
    U=(c-b)/65.;w=1./np.sqrt(1.+U*U)
    p=w*U/q
    R=lens.R[-1];d=lens.z[-1]-65.-lens.z[-2]
    return p,(w*b/q+(R-d)*p)/R


def gaussian(R,S,R2,R3,t,g,u,n,m):
    a=1-t*(n-1)/(n*R)
    p=(n-1)*(1./R-a/S)
    b=a-g*p
    v=-p-(m-1)*b/R2
    A=b+u*v/m
    F=-v-(m-1)*A/R3
    return A,F


def restore(key):
    c,tt,glass=data(key)
    R,S,R2,R3=1./c
    t,g,u,B=tt
    details=[]
    for k,qr,theta in [([0,2],[.82,.82],[0.,0.]),([1,1],[.25,.91],[0.,0.]),
            ([1,1],[-.71,.88],[1.5,3.]),([0,1],[.54,.67],[0.,3.]),
            ([2,0],[-.98,-.41],[3.,0.]),([2,1],[.12,-.74],[3.,3.])]:
        q=np.array(qr)*6.25
        n,m=glass[:,k]
        p,z=observed(key,k,q,theta)
        r,s,x,y,ok=solve(R,S,t,n,m,q,p,z,np.deg2rad(theta))
        assert ok
        err=max(abs(np.array([r,s,x,y])-[R2,R3,g,u]))
        details.append(dict(colours=k,pupil=qr,angle=theta,error_mm=err))
        assert err<1.e-5
    print('inverse',key,max(v['error_mm'] for v in details))
    return dict(key=key,cases=details)


def test(key):
    c,tt,glass=data(key)
    R,S,_,last=1./c;t,gg,uu,B=tt
    zz,ii,slot=load(key)
    assert slot==10
    A0,F0=gaussian(*list(1./c),*list(tt[:3]),*glass[:,1])
    sigma=1-B/last
    tests=[]
    for k,rr in [([0,2],[np.sqrt(2./3.)]*2),([1,1],[0.,np.sqrt(2./3.)]),([0,2],[0.,0.])]:
        n,m=glass[:,k]
        q=6.25*np.array(rr)
        p=np.array([-F0,-F0]);z=sigma*p
        r,s,x,y,ok=solve(R,S,t,n,m,q,p,z)
        a,F=gaussian(R,S,r,s,t,x,y,*glass[:,1])
        dd=s*(1.-sigma)
        scale=F/F0
        sol=np.array([100/R/scale,100/S/scale,100/r/scale,t*scale*.1,x*scale*.1,y*scale*.1,
                      10.*(dd*scale-a/F0),.5,1/F0-100])
        v,err,st=measure(sol,ii,10,5,0.)if scale>0 and ok else (None,None,None)
        result=dict(k=k,relative_radii=rr,sigma=sigma,r2=r,r3=s,gap=x,second_mm=y,
                    focus_mm=dd,scale=scale,angle_branch=bool(ok),native_rms_um=v,viol=err,
                    z=sol.tolist())
        print('constructed',key,k,rr,'rx',np.round([r,s,x,y,dd,scale],6),'rms,err',v,err)
        tests.append(result)
    return dict(key=key,cases=tests)


if __name__=='__main__':
    keys=['r3focus','r3split0','r3split1','r2pair01','r2fit180','r3_cubic_collimated']
    a=[restore(k)for k in keys]
    t=[test(k) for k in keys]
    Path('runs/r3boundary.json').write_text(json.dumps(dict(recovered=a,constructed=t),indent=2)+'\n')
