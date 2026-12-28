"""Exact local pencils of a meridional ray; no small-angle approximation
on the central ray. Differential directions are checked by a separate
global Cartesian finite difference at two planes.
"""
from r3_pencil import data,report
from audit import System
import numpy as np
from pathlib import Path
import json


def pencils(c,t,g,angles,yin,r=6.25):
    theta=np.deg2rad(angles)[:,None,None]
    y=yin[None,None,:]*r
    p=np.sin(theta);w=np.cos(theta)
    ns=(1.,g[0][None,:,None],1.,g[1][None,:,None],1.)
    hs=1.;ht=np.cos(theta)
    vs=vt=0.
    before=0.;contrib=[];errs=[];impact=[];cancel=[]
    for j in range(4):
        n,m=ns[j:j+2]
        # Incoming tangential optical momentum relative to the normal.
        I=p+c[j]*y*w
        impact.append(I)
        gamma=np.sqrt(n*n-I*I);new=np.sqrt(m*m-I*I)
        ci=gamma/n;co=new/m
        K=new-gamma;power=c[j]*K
        length=c[j]*y*y/(w-c[j]*y*p+gamma)
        hit=y+length*p;z=length*w
        ds=(before+z)/w
        hs,ht=hs+ds*vs,ht+ds*vt
        ratio=co/ci
        bracket=c[j]*hs+(gamma+new)*vs/(n*n)
        term=-I*I*K*ht*bracket/(m*m*ci*co)
        cancel.append(bracket)
        contrib=[x/ratio for x in contrib]+[term]
        vs=vs-power*hs
        vt=vt/ratio-power*ht/(ci*co)
        ht=ht*ratio
        errs.append(np.max(np.abs(hs*vt-ht*vs-sum(contrib))))
        p,w=p-power*hit,w+K*(1.-c[j]*z)
        before=t[j]-z
        y=hit+before*p/w
    hs+=before*vs/w;ht+=before*vt/w
    assert np.min(abs(vs))>1.e-6 and np.min(abs(vt))>1.e-6
    zs=-w*hs/vs;zt=-w*ht/vt
    split=np.stack([np.broadcast_to(a*w/(vs*vt),zs.shape)for a in contrib],axis=-1)
    residual=abs(zt-zs-np.sum(split,axis=-1))
    assert np.max(residual)<1.e-8 and max(errs)<1.e-10
    def collect(q):return np.stack([np.broadcast_to(a,zs.shape)for a in q],axis=-1)
    return dict(y=y,hs=hs,ht=ht/w,slope_s=vs/w,slope_t=vt/w**2,
                zs=zs,zt=zt,source=split,impact=collect(impact),aplanatic=collect(cancel),
                error=np.max(residual),werr=max(errs))


def cartesian(key,angles,rays,h_mm,step):
    lens=System(report(key))
    lens.z[-1]+=step
    p=np.stack((np.zeros_like(rays),rays))
    h=h_mm/lens.radius
    q=np.concatenate([p+a*h*b[:,None] for b in np.eye(2)for a in (-2.,-1.,1.,2.)],axis=1)
    res=[]
    for theta in angles:
        r=[]
        for k in range(3):
            X=lens.trace(theta,k,q)[0].reshape(2,2,4,-1)
            v=(X[:,:,0]-8.*X[:,:,1]+8.*X[:,:,2]-X[:,:,3])/(12.*h_mm)
            r.append([v[0,0],v[1,1]])
        res.append(r)
    return np.array(res)


def run(key):
    angles=np.array([0.,.75,1.5,2.25,3.])
    q=np.linspace(-.99,.99,65)
    assert q[32]==0.
    x=pencils(*data(key),angles,q)
    err=[]
    for step in (.004,.002):
        a=cartesian(key,angles,q,step,0.)
        b=cartesian(key,angles,q,step,17.)
        u=(b-a)/17.
        zm=-a/u
        pred=np.stack((x['hs'],x['ht']),axis=2)
        slopes=np.stack((x['slope_s'],x['slope_t']),axis=2)
        z0=np.stack((x['zs'],x['zt']),axis=2)
        error=np.max(abs(z0-zm))
        err.append(dict(step_mm=step,height=np.max(abs(pred-a)),slope=np.max(abs(u-slopes)),z_mm=error))
        assert error<5.e-6
    records=[]
    for j,ang in enumerate(angles):
        for k in range(3):
            for i in [0,16,32,48,64]:
                v=j,k,i
                records.append(dict(angle=ang,line='FdC'[k],pupil=q[i],
                    axial_sag_um=1000*x['zs'][v],axial_tan_um=1000*x['zt'][v],
                    difference_um=1000*(x['zt'][v]-x['zs'][v]),
                    source_um=(1000*x['source'][v]).tolist(),impact=x['impact'][v].tolist(),
                    neutral_condition_per_mm=x['aplanatic'][v].tolist()))
    a=next(r for r in records if r['angle']==3. and r['line']=='d' and r['pupil']==0.)
    print(key,'z errors',err[0]['z_mm'],'chief z',a['axial_sag_um'],a['axial_tan_um'],
              'terms',np.round(a['source_um'],4))
    return dict(key=key,chief_d_edge=a,differential_test=err,raycount=int(x['zs'].size),
                max_telescope_mm=x['error'],max_algebra=x['werr'],selected=records)


if __name__=='__main__':
    q=[run(k)for k in ['r3focus','r2pair01','r3split0','r3split1','r3_cubic_collimated']]
    Path('runs/r3caustic.json').write_text(json.dumps(q,indent=2)+'\n')
