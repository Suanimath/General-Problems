"""Invert a spherical prescription using one real skew ray.

The forward check and the inverse use different unknowns.  All transverse
momenta and heights are two-vectors on the last axis.  Complex steps are used
only for differential checks and equality solves, without complex conjugation.
"""
from pathlib import Path
import json
import numpy as np
from r3_pencil import data,report,trace,para
from audit import System
from base import measure,load,save
from r3_synth import final_detector


def dot(x,y):return np.sum(x*y,axis=-1)
def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
def scale(a,x):return np.asarray(a)[...,None]*x
def pz(p,n):return np.sqrt(n*n-dot(p,p))
def step(x,p,n,m,c):
    w=pz(p,n)
    h=w-c*dot(x,p)
    gamma=np.sqrt(h*h-c*c*dot(x,x)*n*n)
    tau=c*dot(x,x)/(h+gamma)
    Y=x+scale(tau,p)
    H=tau*w
    k=(m*m-n*n)/(np.sqrt(m*m-n*n+gamma*gamma)+gamma)
    return Y,H,p-scale(c*k,Y)


def refract(c,t,g,q,theta):
    n=[1.,g[0],1.,g[1],1.]
    x=q
    p=np.stack((np.zeros_like(theta),np.sin(theta)),axis=-1)
    points=[]
    for j in range(len(c)):
        y,h,out=step(x,p,n[j],n[j+1],c[j])
        points.append((y,h,p,out))
        p=out
        x=y+scale((t[j]-h)/pz(p,n[j+1]),p)
    return points,x


def invert(L,p,w,n,m):
    # A sphere's transverse normal is parallel to the ray hit.  Its direction
    # and length are fixed by vector Snell refraction, up to the known index sign.
    dp=w-p
    dz=pz(w,m)-pz(p,n)
    K=np.sign(m-n)*np.sqrt(dot(dp,dp)+dz*dz)
    lam=L/cross(dp,p)
    Y=scale(lam,dp)
    curvature=-1./(lam*K)
    Nz=dz/K
    sag=curvature*dot(Y,Y)/(1.+Nz)
    i=dot(p,dp)/K+pz(p,n)*Nz
    o=dot(w,dp)/K+pz(w,m)*Nz
    return Y,sag,curvature,np.stack((Nz,i,o),axis=-1)


def drift(Y,V,p,n):
    return dot(V-Y,p)*pz(p,n)/dot(p,p)


def recover(front,L,X,path,media):
    # front=(Y,sag), path=(incoming,...,transmitted), media=(n0,...,nk).
    # The back distance uses the terminal X, not a fitted focus.
    C,T,checks=[],[],[]
    a,h=front
    for p,w,n,m in zip(path,path[1:],media,media[1:]):
        b,z,c,d=invert(L,p,w,n,m)
        C.append(c);T.append(drift(a,b,p,n)+h-z);checks.append(d)
        a,h=b,z
    T.append(drift(a,X,path[-1],media[-1])+h)
    return np.stack(C),np.stack(T),np.stack(checks)


def test(key,angles=(-3.,-.75,.75,1.5,3.)):
    c,t,glass=data(key)
    input=trace(c,t,glass,angles=angles)
    U=input['pupil'][0,0]
    # Require a nondegenerate axial angular momentum in this chart. Include
    # both signs of the field and both sides of the pupil.
    sel=abs(U[:,0])>.25*6.25
    X=input['X'][:,:,sel,:]
    p=input['incident']
    L=cross(U[sel],p)
    faces=input['faces']
    path=[f['pout'][:,:,sel]for f in faces]
    front=faces[0]['x'][:,:,sel],faces[0]['h'][:,:,sel,0]
    media=(glass[0][None,:,None],1.,glass[1][None,:,None],1.)
    C,T,checks=recover(front,L,X,path,media)
    errors=dict(max_c_inv_mm=float(np.max(abs(C-c[1:,None,None,None]))),
                max_t_mm=float(np.max(abs(T-t[:,None,None,None]))),
                min_forward=float(np.min(checks)),rays=int(L.size*3))
    assert errors['max_c_inv_mm']<1.e-11 and errors['max_t_mm']<1.e-7 and errors['min_forward']>0.
    # Also invert the input interface directly and reconstruct the sensor
    # momentum using the incident L, prior to any surface intersection.
    _,_,c0,valid=invert(L,p,path[0],1.,media[0])
    assert np.min(valid)>0.
    P=path[-1]
    errors.update(first_c_inv_mm=float(np.max(abs(c0-c[0]))),
                  cross_mm=float(np.max(abs(L-cross(X,P)))),
                  px=float(np.max(abs(P[...,0]-(X[...,0]*P[...,1]-L)/X[...,1]))))
    assert max(errors[k]for k in ['cross_mm','first_c_inv_mm','px'])<1.e-11
    print(key,errors)
    return dict(key=key,**errors)


def field_angle():
    a=np.sin(np.deg2rad([0.,1.5,3.]))**2
    v=np.var(a);q=np.mean(a*a)
    return np.rad2deg(np.arcsin(np.sqrt(np.mean(a)*q/(2.*v+q))))


def make(key,angle,pupil):
    c,t,gs=data(key)
    glass=gs[:,1]
    n,m=glass
    f=para(c,t,gs)[3]
    theta=np.deg2rad(angle)
    front,X=refract(c,t,glass,pupil,theta)
    # Field centroid for the colour-averaged reference, computed at the
    # actual, possibly intermediate field, before any change in geometry.
    tr=trace(c,t,gs,angles=(angle,))
    height=np.einsum('j,kj->',tr['weights'],tr['X'][0,:,:,1])/3.
    L=pupil[0]*np.sin(theta)
    start=np.r_[front[2][-1],front[3][-1][1]]
    q=np.array([np.sqrt(2./3.)*6.25,0.])
    ng=gs[:,[0,2]]
    axial0=refract(c,t,ng,q,0.)[1][:,0]
    center=np.r_[X,axial0]
    def build(a,target):
        P3=a[:2]
        H=target[1]
        P4=np.array([(target[0]*a[2]-L)/H,a[2]])
        cp,tt,checks=recover(front[1][:2],L,target[:2],[front[1][-1],P3,P4],[1.,m,1.])
        C=np.r_[c[:2],cp]
        T=np.r_[t[:1],tt]
        A,V=1.,0.
        for j,dn in enumerate([n-1.,1.-n,m-1.,1.-m]):
            V-=A*dn*C[j]
            if j<3:A+=V*T[j]/[n,1.,m][j]
        ax=refract(C,T,ng,q,0.)[1][:,0]
        # All residuals in length units. Never use the spot merit in this solve.
        return np.r_[(1.+V*f)*q[0],ax-target[2:]],C,T,A,checks
    err,C,T,_,_=build(start,center)
    assert np.max(abs(err))<1.e-10 and max(abs(t-T))<1.e-7 and max(abs(c-C))<1.e-10
    return build,start,center,height,f,L


def solve(key,angle,pupil,case):
    z,ii,slot=load(key);assert slot==10
    _,_,gs=data(key)
    build,initial,target0,H,f,L=make(key,angle,pupil)
    target=target0.copy()
    if case in ('skew','joint'):target[:2]=[0.,H]
    if case in ('axial','joint'):target[2:]=0.
    if case not in ('identity','skew','axial','joint'):raise ValueError(case)
    a=initial.copy()
    lam=0.;h=1.
    counts=0;conditions=[]
    def root(a,y):
        nonlocal counts
        b=a.copy()
        for it in range(12):
            counts+=1
            r,C,T,A,d=build(b,y)
            if not np.all(np.isfinite(r)) or not np.all(d>0.):return None
            if max(abs(r))<2.e-12:return b
            J=np.stack([build(b+dx*1.e-21j,y)[0].imag*1.e21 for dx in np.eye(3)],axis=1)
            conditions.append(float(np.linalg.cond(J)))
            db=np.linalg.solve(J,-r)
            for j in range(7):
                bp=b+db*(.5**j)
                if np.max(abs(build(bp,y)[0]))<np.max(abs(r)):break
            else:return None
            b=bp
        return None
    with np.errstate(invalid='ignore',divide='ignore'):
        while lam<1.:
            x=min(1.,lam+h)
            r=root(a,target0+(target-target0)*x)
            if r is None:
                h*=.5
                if h<1./4096 or counts>360:raise ValueError('continuation stopped at %.9f'%lam)
            else:lam=x;a=r;h*=1.5
    err,c,t,A,d=build(a,target)
    assert max(abs(err))<2.1e-12 and np.min(d)>0.
    if not (min(t[:3])>0 and A>0.):raise ValueError('nonpositive thickness or gap')
    zp=np.r_[100.*c[:3],t[:3]*.1,10.*(t[3]-A*f),z[7],f-100.]
    val,viol,st=measure(zp,ii,10,5,0.)
    if st[0]==0.:raise ValueError('transmission')
    sky=refract(st[:4],st[4:8],gs[:,1],pupil,np.deg2rad(angle))[1]
    ax=refract(st[:4],st[4:8],gs[:,[0,2]],np.array([np.sqrt(2./3.)*6.25,0.]),0.)[1][:,0]
    err2=max(abs(np.r_[sky,ax]-target))
    assert err2<2.e-8
    zo,rms,vi,state=final_detector(zp,ii)
    detail=dict(key=key,angle_deg=angle,pupil_mm=pupil.tolist(),case=case,steps=counts,
        maximum_cond=max(conditions,default=None),angular_momentum_mm=L,target_mm=target.tolist(),
        original_mm=target0.tolist(),initial_parameters=initial.tolist(),final_parameters=a.tolist(),
        max_rebuild_miss_mm=err2,raw_rms_um=val,raw_violation=viol,
        raw_score=(val/20.)**2,profiled_rms_um=rms,profiled_violation=vi,profiled_score=(rms/20.)**2,
        z_raw=zp.tolist(),z=zo.tolist(),geometry_mm=state[4:8].tolist(),raw_bfd_mm=t[3])
    return detail


def run():
    controls=[test(k)for k in ('r3focus','r2pair01','r3split0','r3split1','r2fit180','r2finite','r3_cubic_collimated')]
    res=[]
    s=6.25*np.sqrt(2./3.)
    key='r3focus'
    for angle in (3.,field_angle()):
        for name,q in [('sag',np.array([s,0.])),('up',np.array([s,s])/np.sqrt(2.)),('down',np.array([s,-s])/np.sqrt(2.))]:
            for case in ('identity','skew','axial','joint'):
                try:d=solve(key,angle,q,case)
                except (ValueError,np.linalg.LinAlgError)as e:
                    d=dict(key=key,angle_deg=angle,pupil_mm=q.tolist(),case=case,error=str(e))
                print('synthesis',angle,name,case,d.get('raw_score'),d.get('profiled_score'),d.get('profiled_violation'),d.get('error'))
                d['fan']=name
                res.append(d)
    for case in ('skew','axial','joint'):
        eligible=[d for d in res if d['case']==case and d.get('profiled_violation',1.)<=0.]
        if eligible:
            best=min(eligible,key=lambda d:d['profiled_score'])
            save('r3skew_'+case,np.array(best['z']),load(key)[1],10,5,0.)
    Path('runs/r3skew.json').write_text(json.dumps(dict(controls=controls,models=res),indent=2)+'\n')


if __name__=='__main__':run()
