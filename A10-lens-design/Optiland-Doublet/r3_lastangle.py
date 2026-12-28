"""All-order angular-momentum lower bound that does not trace surface four.

Given the first three surfaces and two spectra, leave the rear thickness,
curvature and detector free. Applies to a plane or negative final curvature
with a forward exit in air. Numerical tests also check the stronger bound
for a given sphere and the original sensor.
"""
from r3_action import data,inputs,action,weighted,center,dot,scale,pz,report,np,Path,json,System
from r3_skew import step,cross
from base import load


def before(c,t,g,q,p):
    # All inputs are at the first vertex, all outputs at the third vertex.
    med=[1.,g[0,None,:,None],1.,g[1,None,:,None]]
    x=q;L=cross(q,p);err=0.
    for j in range(3):
        n,m=med[j:j+2]
        y,d,r=step(x,p,n,m,c[j])
        w=pz(r,m)
        x=y+scale(((t[j]if j<2 else 0.)-d)/w,r)
        p=r
        err=max(err,float(np.max(abs(cross(x,p)-L))))
    return p,scale(w,x),np.broadcast_to(L,x.shape[:-1]),err


def rms(z,w):
    return 1.e3*np.sqrt(np.einsum('flr,r->',z*z,w)/(z.shape[0]*z.shape[1]))


def fit(y,A,w,scale=1.):
    # All three lines get one common centroid per field. A separate x
    # centroid column may be kept if the quadrature is not exactly symmetric.
    b=np.broadcast_to(np.sqrt(w)*scale,y.shape)
    x=np.asarray(A)
    if x.ndim==y.ndim:x=x[None]
    h=[];err=[]
    for j in range(len(y)):
        D=(x[:,j]*b[j]).reshape(len(x),-1).T
        s=np.linalg.norm(D,axis=0)
        s[s<1.e-24]=1.
        a=np.linalg.lstsq(D/s,-(b[j]*y[j]).ravel(),rcond=None)[0]/s
        e=(y[j]+np.einsum('i,ilr->lr',a,x[:,j]))
        h.append(a);err.append(e*b[j])
    score=float(np.linalg.norm(err)**2*2500./(y.shape[0]*y.shape[1]))
    return score,np.stack(h)


def invariants(c,t,g,q,p):
    a,b,l,err=before(c,t,g,q,p)
    X,P,F,S=action(c,t,g,q,p)
    w=pz(P,1.)
    u=t[2];B=t[3];k=c[3]
    # Use k instead of radius. The identity is continuous through k=0.
    U=k*b+(1.+k*u)*a
    D=1.-k*B
    Z=scale(k*w,X)+D*P
    shear=k*cross(X,P)-k*l
    normal=dot(U,U)+(k*l)**2
    cross_error=cross(X,U)-D*l
    val=dict(L_error=err,sensor_momentum=float(np.max(abs(shear))),
         center_error=float(np.max(abs(U-Z))),cross_error=float(np.max(abs(cross_error))),
         maximum_incidence=float(np.max(normal)))
    assert max(list(val.values())[:4])<2.e-10 and val['maximum_incidence']<1.+2.e-12
    return X,P,a,b,l,U,D,val


def evaluate(key):
    c,t,g=data(key);q,p,w=inputs()
    w=w/w.sum()
    X,P,a,b,l,U,D,chk=invariants(c,t,g,q,p)
    true=float(np.linalg.norm(weighted(center(X,w),w))**2*2500.)
    assert abs(true-report(key)['score'])<1.e-10
    j=np.sqrt(dot(U,U))
    inv=np.divide(1.,j,out=np.zeros_like(j),where=j>1.e-24)
    # Extra columns for x centroids, irrelevant with a perfectly symmetric grid.
    sphere,H=fit(D*l,[U[...,0],-U[...,1]],w,inv)
    fixed_radius,_=fit(max(abs(D),0.)*l,[U[...,0],-U[...,1]],w)
    all_free,s=fit(l,[b[...,0],a[...,0],-b[...,1],-a[...,1]],w)
    # With D=0 the constraint has no nontrivial universal scale.
    assert sphere<=true+1.e-10 and fixed_radius<=sphere+1.e-10
    assert D**2*all_free<=fixed_radius+1.e-10
    if c[3]<=0.:assert all_free<=true+1.e-10
    # Lower bound with radius and axial thickness free, subject to B >= 60
    # and negative c. Tighten denominator by the maximal admissible envelope.
    bound,record=envelope(a,b,l,w,c,t,g)
    if bound is not None and record['covers_key']:
        assert all_free<=bound+1.e-10 and bound<=true+1.e-10
    lm=np.array([*s[1:,1]/s[1:,0]])
    rms=lambda x:20.*np.sqrt(x)
    print(key,'rms',np.round([rms(true),rms(sphere),rms(all_free),rms(bound)if bound is not None else -1.],6),
                   'center',round(t[2]+1./c[-1],3),lm.round(3))
    return dict(key=key,true=true,at_sphere=sphere,scaled=fixed_radius,
           free=all_free if c[-1]<=0. else None,conditioned=bound,regime=record,
           relaxed_centers=lm.tolist(),actual_center=t[2]+1./c[-1],y_centroid=H[:,0].tolist(),
           c=float(c[-1]),tests=chk)


def envelope(a,b,l,w,c,t,g,split=1):
    n,m=g[:,1];h,p=1.,0.
    for k,(u,v) in enumerate([(1.,n),(n,1.),(1.,m)]):
        p-=(v-u)*c[k]*h
        if k<2:h+=t[k]*p/v
    if not (h>0. and -1./101.<p<0. and -h*m/p>=2.):return None,dict(b=h,p=p)
    # At positive paraxial rear height, negative c and f in [99,101],
    # 2 <= t <= -h*m/p. Radius is bilinear in thickness and 1/(p+1/f).
    lo=2.;hi=-h*m/p
    floor=60.
    def vertex(z,f):
        R=-(m-1.)*(h+z*p/m)/(p+1./f)
        U=b+(z+R)*a
        return np.sqrt(dot(U,U))/(floor+abs(R))
    u=np.maximum.reduce([vertex(z,f)for z in [lo,hi]for f in [99.,101.]])
    upper=np.minimum(1.,u)
    score,sol=fit(l,[b[...,0],a[...,0],-b[...,1],-a[...,1]],w,1./np.maximum(upper,1.e-22))
    return score,dict(b=h,p=p,thickness=[lo,hi],covers_key=bool(lo<=t[2]<=hi and c[3]<0.))


def run():
    rows=json.loads(Path('runs/r3moments.json').read_text())
    names=[s['key']for s in rows]+['r3match6_w'+str(j)for j in range(6)]
    records=[evaluate(key)for key in names]
    Path('runs/r3lastangle.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':run()

