"""Resolve the nearly planar exit using physical lens thickness.

The variable y=-c4*u vanishes at a flat surface for every finite u. The
unscaled two-colour focus equation gives a thickness bracket even here.
A separate on-axis real-ray dual bound keeps the common sensor explicit.
"""
from r3_focal import *
from hashlib import sha256


def rayfront(c,t,n,m,X):
    l=box(0.);w=box(1.)
    for j,eta in enumerate((1./n,n,1./m)):
        B=w-c[j]*X*l
        inc=(B.square()-(c[j]*X).square()).root()
        tau=c[j]*X.square()/(B+inc)
        Y=X+l*tau;h=w*tau
        K=(1.-eta.square()*(1.-inc.square())).root()-eta*inc
        l,w=eta*l-K*c[j]*Y,eta*w+K*(1.-c[j]*h)
        assert np.min(w.l)>0. and np.min(B.l)>0.
        X=Y+((t[j]if j<2 else 0.)-h)*l/w
    return X,l,w


def system(G0,shape):
    n=box(G0[:,0]);m=box(G0[:,1])
    c,t=shape[:3],shape[3:5]
    a=1.-(n-1.)*c[0]*t[0]/n
    p=(n-1.)*(c[0]-a*c[1])
    b=a-p*t[1];v=-p-(m-1.)*c[2]*b
    return n,m,b,v,v/m


def convert(table,Q,shape):
    n,m,b,v,d=system(table,shape)
    F,y,D=[Interval(Q[:,k,0],Q[:,k,1]) for k in range(3)]
    x=(v[:,1]+F)/((m[:,1]-1.)*b[:,1])-v[:,1]*y/(b[:,1]*m[:,1])
    return x,y,F,D,(n,m,b,v,d)


def geometric_u(table,Q,shape):
    x,y,F,D,_=convert(table,Q,shape)
    u=y/x;f=1./F
    return u,f,(D-1.)/x


def clamp(a,lo):return Interval(np.maximum(a.l,lo),np.maximum(a.h,lo))
def add(X):
    w=X
    while w.l.shape[2]>1:w=w[:,:,::2]+w[:,:,1::2]
    return w[:,0,0]+w[:,1,0]+w[:,2,0]
def middle(x):return .5*(x.l+x.h)


def plane(table,Q,shape):
    x,y,_,D,(n,m,b,v,d)=convert(table,Q,shape)
    delta=m[:,0]-m[:,2]
    fr=(m-1.)*(b*x[:,None]+d*y[:,None])-v
    assert np.all(fr.l>0.)
    K=v[:,0]*b[:,2]-v[:,2]*b[:,0]
    C=K-delta*(b[:,0]*b[:,2]*x+(b[:,0]*d[:,2]+b[:,2]*d[:,0])*y)
    H=delta*d[:,0]*d[:,2]*(1.-y)
    assert np.min(H.l)>0.
    h=(Interval(-.10000000000000002,.10000000000000002)*fr[:,0]*fr[:,2]-C)/H
    reason=np.where(h.h<2.,1,0)
    u=clamp(h,2.)
    print('max |curvature|',max(abs(x.h).max(),abs(x.l).max()),'u',u.l.min(),u.h.max())
    # Reconstruct the last intersection. Keep the affine dependence
    # Y = X + U u + V B + sag (U - V) for the projection below.
    c,t=shape[:3],shape[3:5]
    _,rad,_=pupil()
    X=Interval(rad[None,None,:,0],rad[None,None,:,1])
    weight=box(rad[None,None,:,2])
    X,l,w=rayfront(c,t,n[:,:,None],m[:,:,None],X)
    U=l/w
    k=-x[:,None,None]
    Y=X+U*u[:,None,None]
    B0=w-k*Y*l
    inc=(B0.square()-(k*Y).square()).root()
    assert np.all(B0.l>0.)
    jump=k*Y.square()/(B0+inc)
    hit=Y+l*jump;sag=jump*w
    eta=m[:,:,None]
    K0=(1.-eta.square()*(1.-inc.square())).root()-eta*inc
    L=eta*l-K0*k*hit;W=eta*w+K0*(1.-k*sag)
    V=L/W
    Z=X+sag*(U-V)
    assert np.all(W.l>0.) and np.all(V.h<0.) and np.all(U.h<0.)
    lim=(box(.004300650000000001)*9./(2500.*weight)).root()
    Bt=(Interval(-lim.h,lim.h)-Z-U*u[:,None,None])/V
    lo=np.maximum(60.,Bt.l.max(axis=(1,2)))
    hi=Bt.h.min(axis=(1,2))
    reason=np.where((reason==0)&(hi<lo),2,reason)
    B=Interval(lo,np.maximum(lo,hi))
    # Choose a floating test vector. The proof only uses the following
    # interval inner products, not the correctness of this fit.
    w0=middle(weight)
    a,r,s=[middle(v)for v in (Z,U,V)]
    def inner(x,y):return np.sum(w0*x*y,axis=(1,2))
    A,T,C=inner(r,r),inner(r,s),inner(s,s)
    P,R=inner(a,r),inner(a,s)
    du=np.clip((R*T-P*C)/(A*C-T*T),u.l,u.h)
    db=np.clip((-R-T*du)/C,B.l,B.h)
    du=np.clip((-P-T*db)/A,u.l,u.h)
    q=box(a+r*du[:,None,None]+s*db[:,None,None])
    def scalar(s):return add(q*s*weight)
    val=scalar(Z)+scalar(U)*u+scalar(V)*B
    lower=(val.square()/scalar(q)*2500./9.).l
    last=lower[reason==0]
    minlower=float(last.min())if len(last)else None
    reason=np.where((reason==0)&(lower>LIMIT),3,reason)
    print('reasons',np.bincount(reason),'min projected',minlower)
    return reason,dict(bounds_u=[float(u.l.min()),float(u.h.max())],
          max_curvature_magnitude=float(np.max(np.maximum(abs(x.l),abs(x.h)))),min_lower=minlower,
          sensor_gap=[float((lo-hi).min()),float((lo-hi).max())]),lower


def run(source='r3senall'):
    tag='runs/'+source
    data=np.load(tag+'.npz');meta=read(tag+'.json')
    ids,P,Q0=[data[k]for k in ('ids','pairs','boxes')]
    ref=meta['reference'];tab=G[P]
    assert np.array_equal(P,catalog()[ids])
    keep=(G[load(ref)[1]]==tab).all(axis=(1,2))
    shape=[iv.bracket(t)for t in exact(report(ref))[:5]]
    assert len(np.unique(ids[keep]))==1
    print('partition',len(ids),sum(keep),sum(~keep))
    assert np.max(abs(Q0[~keep,1]))<1.e-6
    reason,check,low=plane(tab[~keep],Q0[~keep],shape)
    u,f,B=geometric_u(tab[keep],Q0[keep],shape)
    def enclosing(v):return [float(v.l.min()),float(v.h.max())]
    doc=dict(reference=ref,sha256=sha256(Path(tag+'.npz').read_bytes()).hexdigest(),threshold=LIMIT,
         alternative_boxes=int(sum(~keep)),alternatives=len(np.unique(ids[~keep])),
         status=np.bincount(reason,minlength=4).tolist(),checks=check,regular_boxes=int(sum(keep)),
         regular_extent=dict(thickness=enclosing(u),focal=enclosing(f),BFD=enclosing(B)))
    print('reference',doc['regular_extent'])
    np.savez_compressed(tag+'_planar.npz',ids=ids[~keep],reason=reason,low=low)
    Path(tag+'_planar.json').write_text(json.dumps(doc,indent=2)+'\n')
    assert not np.any(reason==0)


if __name__=='__main__':run(*sys.argv[1:])

