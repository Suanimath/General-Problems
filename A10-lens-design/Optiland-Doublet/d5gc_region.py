"""Extend the fixed p,q,A,D proof to a free two-thickness region.
No imposed target spectral rows. Stage one uses only necessary conditions
and opposite pairs on axial rings in the fixed binary pupil.
"""
from d5gc_raybound import *
from d5gc_certificate import spectral_solver
from r3_glass import pupil
from r2_path import up,down
def physical_bounds(data):
    p,q,b,u,h=[F(v)for v in data.diag['pivots']]
    f=F(data.diag['f']);n=data.n1[1];m=data.n2[1]
    assert p<0<q and b>1 and 0<u<1
    # c1>=0 at a legal front tangent plane; thickness >=2 mm.
    x0=F(2)/(f*n*b);x1=(1-b)/(p*b);y0=F(2)/(f*m*u);y1=h-x0
    return np.array([[bracket(x0).l,bracket(x1).h,bracket(y0).l,bracket(y1).h]],float)
def trim(B,h):
    B=B.copy()
    B[:,1]=np.minimum(B[:,1],up(h-B[:,2]))
    B[:,3]=np.minimum(B[:,3],up(h-B[:,0]))
    return B[(B[:,0]<=B[:,1])&(B[:,2]<=B[:,3])]
def bisect(B):
    x,y,u,v=B.T
    long=y-x>v-u
    mid=np.where(long,(x+y)*.5,(u+v)*.5)
    a=B.copy();b=B.copy()
    a[long,1]=mid[long];b[long,0]=mid[long]
    a[~long,3]=mid[~long];b[~long,2]=mid[~long]
    return np.vstack([a,b])
def spectral_limits(data):
    K=[F(v)for v in data.diag['pivots']]
    n,m=data.n1[1],data.n2[1];f=F(data.diag['f'])
    def row(k,z):
        p=spectral_solver(K,n,m,data.n1[k],data.n2[k],F(z))[0]
        return Poly({(i,j):q for i,a in enumerate(p)for j,q in enumerate(a)})
    a,b=row(0,0),row(2,0);p=a-row(0,1);q=b-row(2,1)
    diff=(a*q-b*p)*f
    den=p*q*F(1,10)
    def pack(g):
        return [[bracket(g.a.get((i,j),F(0)))for j in range(5)]for i in range(5)]
    return pack(diff-den),pack(diff+den)
def value(P,x,y):
    v=box(0.)
    for row in P[::-1]:
        a=row[-1]
        for c in row[-2::-1]:a=a*y+c
        v=v*x+a
    return v
def fc(B,limits):
    X=Interval(*B[:,:2].T);Y=Interval(*B[:,2:].T)
    a,b=[value(p,X,Y)for p in limits]
    return B[(a*b).l<=0.]
def meridian(h,p,w,c,d,n,m):
    l=p+c*h
    a=n.square()-l.square();b=m.square()-l.square()
    ok=(a.h>=0.)&(b.h>=0.)
    def root(x):return Interval(np.maximum(0.,down(np.sqrt(np.maximum(x.l,0.)))),up(np.sqrt(np.maximum(x.h,0.))))
    s,t=root(a),root(b);v=s+w
    singular=v.l<=0.
    den=Interval(np.where(singular,1.,v.l),np.where(singular,1.,v.h))
    hit=h*(w+p*(l+p)/den)/n.square()
    diff=(t-s)*hit
    q=p-c*diff
    z=m.square()-q.square()
    return h+diff+d*q,q,root(z),ok&(z.h>=0.),singular
def parameters(data,X,Y):
    p,q,b,u,H=[bracket(F(v))for v in data.diag['pivots']];f=bracket(F(data.diag['f']))
    n,m=bracket(data.n1[1]),bracket(data.n2[1])
    curv=[(p/b+(b-1.)/b.square()/X)/(n-1.)/f,(b-1.)/((n-1.)*b*X*f),
          (1.-u)/((m-1.)*u*Y*f),((1.-u)/u.square()/Y-q/u)/(m-1.)/f]
    dist=[f*n*b*X,f*(H-X-Y),f*m*u*Y,box(0.)]
    return curv,dist
def glass(t):
    v=np.array([bracket(k).pair()for k in t])
    return Interval(v[None,:,0,None],v[None,:,1,None])
def axial(B,data,rad,maximum=.004301):
    X,Y=Interval(*B[:,:2].T)[:,None,None],Interval(*B[:,2:].T)[:,None,None]
    C,T=parameters(data,X,Y)
    n,m=glass(data.n1),glass(data.n2)
    h=Interval(rad[None,None,:,0],rad[None,None,:,1]);p=box(0.);w=box(1.)
    valid=True;sing=False
    for c,d,a,b in zip(C,T,[box(1.),n,box(1.),m],[n,box(1.),m,box(1.)]):
        h,p,w,ok,ill=meridian(h,p,w,c,d,a,b)
        valid=valid&ok;sing=sing|ill
    # For each of the 32 pairs on an axial ring, equal weights give
    # >=(1-dot(ua,ub))*weight*min(|ya|,|yb|)^2 after any centering,
    # unless the two radial residuals can straddle zero, in which
    # case the interval lower bound is already zero.
    W=box(rad[None,None,:,2])
    allowance=box(maximum)*9.*1.00000000000001/2500.
    tol=(allowance/W).root()
    velocity=Interval(np.where((p.l<=0.)&(p.h>=0.),1.,p.l),
                      np.where((p.l<=0.)&(p.h>=0.),1.,p.h))
    domain=(Interval(-tol.h,tol.h)-h)/velocity
    mask=(p.l>0.)|(p.h<0.)
    l=np.maximum(60.,np.where(mask,domain.l,-np.inf).max((1,2)))
    r=np.where(mask,domain.h,np.inf).min((1,2))
    finite=np.isfinite(r)&(l<=r)
    # Infinite upper endpoint means this test does not yet constrain focus.
    D=Interval(np.where(finite,l,0.)[:,None,None],np.where(finite,r,0.)[:,None,None])
    square=(h+D*p).square()*W
    s=box(np.zeros(len(B)))
    for j in range(square.l.shape[-1]):
        for k in range(3):s=s+square[:,k,j]
    leave=sing.any((1,2))|(valid.all((1,2))&(l<=r)&(~finite|(s.l<=allowance.h)))
    return B[leave],np.column_stack([l[leave],r[leave]])
def inspect(tag='d5gc_region',levels='18',quota='16000'):
    maxdepth=int(levels);maxcells=int(quota)
    data=PathGeometry();bounds=physical_bounds(data)
    h=bracket(F(data.diag['pivots'][4])).h
    x,y=float(F(data.diag['X'])),float(F(data.diag['Y']))
    nodes,rad,angles=pupil()
    assert box(nodes[:,2]).total().h<1.00000000000001
    outer=rad[[1,8,15]]
    fc0=spectral_limits(data);tic=time.process_time();log=[]
    B=bounds;camera=np.array([[60.,1.e10]])
    for depth in range(1,maxdepth+1):
        Y=trim(bisect(B),h);T=fc(Y,fc0)
        filtered=[];focus=[]
        for s in range(0,len(T),2048):
            q,g=axial(T[s:s+2048],data,outer)
            filtered.append(q);focus.append(g)
        B=np.concatenate(filtered);camera=np.concatenate(focus)
        valid=(B[:,0]<=x)&(B[:,1]>=x)&(B[:,2]<=y)&(B[:,3]>=y)
        assert valid.any()
        report=dict(depth=depth,physical=len(Y),spectral=len(T),survived=len(B),
             box=[B[:,0].min(),B[:,1].max(),B[:,2].min(),B[:,3].max()],
             elapsed=time.process_time()-tic)
        log.append(report)
        print(tag,depth,len(Y),len(T),len(B),np.round(report['box'],5),round(report['elapsed'],3),flush=True)
        if len(B)>maxcells:break
    path=Path('models/'+tag+'.npz')
    np.savez_compressed(path,region=B,camera=camera)
    rec=dict(key='r3fit90172',initial=bounds.tolist(),rings=[1,8,15],steps=log,
        digest=hashlib.sha256(path.read_bytes()).hexdigest(),script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
if __name__=='__main__':inspect(*sys.argv[1:])
