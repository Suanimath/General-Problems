"""Necessary aperture and cap separation bounds on surface three. Only
r1, r2, t1, the gap and front plane stop are fixed. No material is fixed.
Also precompute outward-rounded incoming meridional rays at the third vertex.
"""
from r3_planar import *


def front(c,t,n,X,Y,sa,ca):
    l=box(0.);p=sa;w=ca
    for j,eta in enumerate((1./n,n)):
        B=w-c[j]*(X*l+Y*p);r=X.square()+Y.square()
        inc=(B.square()-c[j].square()*r).root()
        assert np.all(B.l>0.)
        tau=c[j]*r/(B+inc)
        x,y,h=X+tau*l,Y+tau*p,w*tau
        K=(1.-eta.square()*(1.-inc.square())).root()-eta*inc
        l,p,w=eta*l-K*c[j]*x,eta*p-K*c[j]*y,eta*w+K*(1.-c[j]*h)
        assert np.all(w.l>0.)
        X=x+(t[j]-h)*l/w;Y=y+(t[j]-h)*p/w
    return l,p,w,X,Y,x,y,h


def limit(c,t,n):
    nodes,rad,angles=pupil()
    # The uppermost scoring spoke has a tiny but nonzero x-coordinate.
    # Its actual x and y are used. In particular we don't identify it with
    # an exactly meridional ray.
    X,Y=[box(x)*6.25 for x in nodes[15*64+16,:2]]
    sa,ca=iv.sine_cosine(3.)
    l,p,w,u,v,x,y,h=front(c,t,n,X,Y,sa,ca)
    assert p.l.min()>0 and y.l.min()>0
    # Both mechanical radii must cover this common radius. The incident
    # y-velocity is positive. Even permit a 1e-8 mm backwards step here.
    r=y-2.e-8
    g=c[1]*r.square()/(1.+(1.-(c[1]*r).square()).root())-t[1]-1.1e-9
    assert g.l.min()>0. and (g.h<r.l).all()
    lower=2.*g/(r.square()+g.square())
    # A necessary incoming-air spherical intersection condition.
    upper=(1.-p)/(w*v)
    assert np.all(v.l>0) and np.all(upper.h>lower.l)
    return Interval(np.max(lower.l,axis=1),np.min(upper.h,axis=1)),r,g


def pack(a):return np.stack((a.l,a.h),axis=-1)
def wide(v):return [float(v.l.min()),float(v.h.max())]


def run(key='r3focus'):
    shape=[iv.bracket(t)for t in exact(report(key))[:5]]
    c,t=shape[:2],shape[3:5]
    n=box(G[unique])
    a=1.-(n-1.)*c[0]*t[0]/n
    b=a+(n-1.)*(a*c[1]-c[0])*t[1]
    R=(n-1.)*(a*c[1]-c[0])/b
    assert b.l.min()>0 and R.l.min()>0 and (R.l[:,0]>R.h[:,1]).all()and (R.l[:,1]>R.h[:,2]).all()
    dom,r,g=limit(c,t,n)
    assert (dom.l<dom.h).all()
    nodes,rad,ang=pupil()
    k=Interval(rad[None,None,:,0],rad[None,None,:,1])
    z=box(0.)
    _,s,w,_,Y,_,_,_=front(c,t,n[:,:,None],z,k,z,box(1.))
    # Scale out the pupil radius.
    A=w*Y/k;p=s/k
    # A less steep chief gives a uniform lower bound on the coefficient
    # of y. It is also required by the distortion test.
    sa,ca=iv.sine_cosine(1.5)
    _,P,W,_,J,_,_,_=front(c,t,n,z,z,sa,ca)
    H=W*J
    # For each first material cache b[3],R[3],dominant curvature interval,
    # chief p and A (3 colours) and normalized axial p and A (16 rings x 3).
    full=np.concatenate((pack(b),pack(R),pack(dom)[:,None],pack(P),pack(H),
                  pack(p).reshape(len(n.l),-1,2),pack(A).reshape(len(n.l),-1,2)),axis=1)
    cache=np.zeros((len(G),109,2));cache[unique]=full
    ref=load(key)[1]
    assert dom.l[np.where((G[unique]==G[ref[0]]).all(axis=1))[0][0]]<shape[2].l
    doc=dict(reference=key,prefix=[i.pair()for i in c+t],common_clearance=wide(r),sag_bound=wide(g),
             b=wide(b),R=wide(R),third_curvature=wide(dom),
             lower_endpoints=[float(dom.l.min()),float(dom.l.max())],
             upper_endpoints=[float(dom.h.min()),float(dom.h.max())],
             chief_p=wide(P),chief_A=wide(H),axial_p=wide(p),axial_A=wide(A),glasses=len(unique))
    print(doc)
    np.savez_compressed('runs/r3frontbox.npz',cache=cache,unique=unique,table=G[unique],rad=rad)
    doc['sha256']=sha256(Path('runs/r3frontbox.npz').read_bytes()).hexdigest()
    Path('runs/r3frontbox.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()

