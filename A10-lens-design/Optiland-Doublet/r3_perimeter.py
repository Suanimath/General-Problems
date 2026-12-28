"""Recover the geometry of lateral colour from a pupil boundary integral.

The divergence theorem applies in the continuous disk. The locked sampler
is compared explicitly rather than assumed to obey integration by parts.
"""
from r3_action import *
from r3_glass import read


def rim(c,t,g,p,n=32,R=6.25):
    # Gauss-Chebyshev on normalized pupil y, paired by x reflection.
    a=(np.arange(n)+.5)*np.pi/n
    q=R*np.stack([np.sin(a),np.cos(a)],axis=-1)[None,None,:,:]
    x,v,_,s=action(c,t,g,q,p)
    # S includes the incident plane wave. A constant optical length makes
    # no contribution to the boundary functional.
    w=s+dot(q,p)-dot(x,v)
    nu=np.cos(a)*(2./R/n)
    H=(w-w.mean(-1,keepdims=True))@nu
    M=-v[:,:,:,1]@nu
    return H/M,M


def area(c,t,g,q,p,w):
    w=w/w.sum()
    x,v,_,s=action(c,t,g,q,p)
    d=1.e-21j
    y,u,_,b=action(c,t,g,q+d*np.array([0.,1.]),p)
    C=np.imag(u)/d.imag
    A=np.imag(y)/d.imag
    error=np.max(np.abs(b.imag/d.imag+p[...,1]-dot(v,A)))
    # Use the continuous identities on the quadrature grid as a diagnostic.
    H=x[...,1]@w
    M=-C[...,1]@w
    dX=x.copy();dX[...,1]-=H[...,None]
    F=C.copy();F[...,1]+=M[...,None]
    central2=dot(dX,dX)@w
    eps=np.sqrt(dot(F,F)@w)/abs(M)
    correction=(dot(F,dX)@w)/M
    return H,M,eps,central2,correction,error


def score(h,v):
    return float((np.mean((h-h.mean(axis=1,keepdims=True))**2)+np.mean(v))*2500.)


def criterion(h,e):
    W=1./(1.+e*e)
    mean=np.sum(W*h,axis=1,keepdims=True)/np.sum(W,axis=1,keepdims=True)
    return 2500.*float(np.mean(W*(h-mean)**2))


def test(key):
    c,t,g=data(key)
    q,p,w=inputs()
    H,M,e,v,r,a=area(c,t,g,q,p,w)
    B,T=rim(c,t,g,p,64)
    err=np.max(abs(B-H+r))
    assert a<1.e-10 and err<1.e-9 and np.max(abs(T-M))<1.e-10
    assert np.all(abs(H-B)<=e*np.sqrt(v)+1.e-10)
    merit=score(H,v);bound=criterion(B,e)
    assert abs(merit-report(key)['score'])<1.e-9 and bound<=merit+1.e-9
    errors=[]
    for n in [2,3,4,6,8,12]:
        Y,_=rim(c,t,g,p,n)
        errors.append(dict(n=n,max_um=float(1000.*np.max(abs(Y-B))),
             fc_um=float(1000.*np.max(abs(Y[:,0]-Y[:,-1]-B[:,0]+B[:,-1])))))
    fc=lambda y:1000.*(y[:,0]-y[:,-1])
    z=fc(B)-fc(H)
    return dict(key=key,given_score=merit,centroid_contribution=score(H,v*0.),continuous_estimate=bound,
        H=H.tolist(),boundary=B.tolist(),M=M.tolist(),coefficient=e.tolist(),
        rms_um=(1000.*np.sqrt(v)).tolist(),actual_fc_um=fc(H).tolist(),rim_fc_um=fc(B).tolist(),
        fc_max_error_um=float(np.max(abs(z))),max_centroid_error_um=1000.*float(np.max(abs(B-H))),
        max_bound_um=1000.*float(np.max(e*np.sqrt(v))),OPL_derivative=float(a),identity_mm=float(err),
        radial_error=float(np.max(abs(T-M))),angular=errors)


def run(tag='r3perimeter'):
    rows=[]
    for r in read('runs/r3lastangle.json'):
        v=test(r['key']);rows.append(v)
        print(r['key'],v['actual_fc_um'][2],v['rim_fc_um'][2],v['centroid_contribution'],v['continuous_estimate'])
    d={k:max(r[k] for r in rows) for k in ('fc_max_error_um','max_centroid_error_um',
        'max_bound_um','OPL_derivative','identity_mm','radial_error')}
    d['angles']=[dict(n=a[0]['n'],worst_um=max(k['max_um']for k in a),fc_max_um=max(k['fc_um']for k in a))
        for a in zip(*[k['angular']for k in rows])]
    print('summary',d)
    d['rows']=rows
    Path('runs/'+tag+'.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

