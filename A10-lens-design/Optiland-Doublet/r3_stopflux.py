"""Exact variation from a tangent plane to a front-surface stop.

The interpolation is for differentiating the score; only endpoints are
candidate physical stops. Charge the boundary and redistribution terms
separately and compare their sum to direct complex differentiation.
"""
from r3_action import action,report,pupil,inputs
from r3_glass import read
import numpy as np,json,sys
from pathlib import Path


R=6.25


def system(key):
    a=report(key)
    f=a['prescription']['surfaces']
    assert len(f) in (4,5)and a['prescription']['stop_surface']==0
    if len(f)==5:assert f[0]['radius_mm']is None and f[0]['thickness_after_mm']==0.
    c=np.array([1./r['radius_mm']if r['radius_mm'] else 0. for r in f[-4:]])
    t=np.array([r['thickness_after_mm']for r in f[-4:]])
    g=np.array([i['refractive_indices_FdC']for i in a['geometry']['elements']])
    return (c,t,g),int(len(f)==4),float(a['score'])


def grid(n=64):
    q,p,w=inputs();w=w/w.sum()
    theta=np.arange(n)*2.*np.pi/n
    raw=R*np.column_stack((np.cos(theta),np.sin(theta)))
    return np.concatenate((q,raw[None,None]),axis=2),p,w


def integrate(lens,n=64,count=6):
    q,p,w=grid(n)
    N=len(w);c=lens[0][0]
    s=p[...,1]/np.sqrt(1.-p[...,1]**2)
    y=q[...,1];r2=(q*q).sum(-1)
    b=np.sqrt(1.-c*c*r2)
    delta=-s*c*r2/(1.+b)
    d=-s*c*y/b
    dd=-s*c*(1./b+c*c*y*y/(b**3))
    assert np.max(abs(d))<.5
    def work(lam):
        H=1.+lam*d
        v=delta/H
        vy=d/H-lam*delta*dd/(H*H)
        z=np.broadcast_to(q,(3,1,q.shape[2],2)).astype(np.complex128)
        z[...,1]+=(lam+1.e-22j)*delta
        img=action(*lens,z,p)[0]
        mu=np.einsum('r,fkrd->fd',w/3.,img[:,:,:N].real)
        e=img.real-mu[:,None,None,:];de=img.imag*1.e22
        # Average over colours and convert each field's mm^2 to its
        # contribution to the loss. Derivative of the pooled mean cancels.
        r=(e*e).sum(-1)*2500./9.
        direct=2.*(e*de).sum(-1)*2500./9.
        def avg(x):return (x[:,:,:N]*w).sum((1,2))
        w1=(v*y*r)[:,:,N:].mean(axis=2).sum(axis=1)*(2./(R*R))
        w2=-avg(vy*r)
        return np.stack((avg(r),avg(direct),w1,w2))
    a=work(0.);z=work(1.)
    info=[]
    x,m=np.polynomial.legendre.leggauss(count)
    for r in (x+1.)*.5:info.append(work(r))
    b=np.einsum('t,tij->ij',.5*m,np.stack(info))
    dev=np.stack([a,z]+info)
    return dict(plane=a[0].tolist(),curved=z[0].tolist(),change=(z[0]-a[0]).tolist(),direct=b[1].tolist(),
       rim=b[2].tolist(),density=b[3].tolist(),integration_error=float(np.max(abs(z[0]-a[0]-b[1]))),
       flux_error=float(np.max(abs(dev[:,1]-dev[:,2]-dev[:,3]))),
       slope_at_ends=[float(a[1].sum()),float(z[1].sum())],aim_mm=float(np.max(abs(delta))))


def run(tag='r3stopflux',*keys):
    if not keys:keys=['nominal']+[u['key']for u in read('runs/r3lastangle.json')]
    rows=[]
    for key in keys:
        lens,end,score=system(key)
        d=integrate(lens)
        direct=float(sum(d['change']));flux=float(sum(d['rim'])+sum(d['density']))
        diff=abs(sum(d['curved'if end else'plane'])-score)
        assert np.isfinite(flux) and diff<1.e-9 and d['integration_error']<1.e-11
        if key in ('nominal','r3focus'):
            assert d['flux_error']<1.e-11
            assert direct>0.
        rows.append(dict(key=key,score=score,stop=end,change_total=direct,flux_total=flux,locked_error=diff,**d))
        print(key,score,direct,sum(d['rim']),sum(d['density']),d['flux_error'])
    doc=dict(cases=rows,larger_on_sphere=sum(v['change_total']>0. for v in rows),
                   maximum_error=max(v['flux_error']for v in rows),max_score_error=max(v['locked_error']for v in rows))
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

