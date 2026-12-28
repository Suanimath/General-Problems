"""Verify the exact normalized exit-ray map against a separate Cartesian
ray trace and measure optical sensitivity to the two remaining shape variables."""
from r3_lastangle import *
from r3_pencil import para
from r3_skew import refract


def affine(c,t,g):
    med,b,h,f,_=para(c,t,g)
    v=h[3];b=b[2];m=med[3]
    return b,v,m,(m-1.)*b,-v/(m*b)


def cap(inp,m,F,y,r,B=None):
    p,z,l=inp
    b,v,n,den,beta=r
    f=(v+F)/den
    x=f+beta*y
    U=p-scale(f,z)-scale(y,p+beta*z)
    g=-x*l
    u=dot(U,U)+g*g
    if np.max(u)>1.:raise ValueError('no transmission')
    H=np.sqrt(m*m-u);h=np.sqrt(1.-u)
    a=(H*h+u)/(m*m)
    s=(H-h)/(m*m)
    w=pz(p,m)
    perp=np.stack((p[...,1],-p[...,0]),axis=-1)
    P=scale(a,p)+scale(w*s,U)+scale(s*g,perp)
    W=a*w-s*dot(p,U)
    assert np.min(W)>0. and np.max(abs(dot(P,P)+W*W-1.))<1.e-12
    D=(n+v/F)/(n-1.) if B is None else 1.+x*B
    V=scale(1./W,P)
    Z=scale(1./(x*W),scale(D,P)-U)
    return Z,V,U,D,x


def refocus(initial,w):
    Z,V,U,D,x=initial
    a,b=[weighted(center(z,w),w)for z in (Z,V)]
    step=-np.sum(a*b)/np.sum(b*b)
    X=Z+step*V
    return X,D+step*x,step,float(np.linalg.norm(a+step*b)*1.e3)


def analysis(key,probe=False):
    c,t,g=data(key)
    r=affine(c,t,g);b,v,n,den,beta=r
    q,p,w=inputs();w=w/w.sum()
    w0=before(c,t,g,q,p)[:3]
    m=g[1,None,:,None]
    F=((1.-n)*c[3]*(b+t[2]*v/n)-v)
    y=-t[2]*c[3]
    geom=cap(w0,m,F,y,r,t[3])
    X,V,U,D,x=geom
    system=System(report(key))
    out=np.array([[system.trace(a,k,q[0,0].T/6.25)[0].T for k in range(3)]for a in (0.,1.5,3.)])
    assert np.max(abs(out-X))<1.e-9
    oracle=action(c,t,g,q,p)
    assert np.max(abs(oracle[1]-scale(1./np.sqrt(1.+dot(V,V)),V)))<1.e-12
    print('check',key,np.max(abs(out-X)),np.max(abs(oracle[0]-X)),1./F,y)
    result=dict(key=key,maximum_Cartesian=float(np.max(abs(out-X))),coeff=list(map(float,r)),
                F=F,y=y,maximum_Snell=float(np.max(abs(oracle[0]-X))))
    if not probe:return result
    checks=[]
    for u in (2.,12.,28.,34.,38.,40.,41.,float(t[2]),42.,43.,44.,48.,52.,70.,90.,120.,180.,240.,300.,400.):
        k=(v+F)/((b+u*v/n)*(n-1.))
        y=u*k
        try:A=cap(w0,m,F,y,r)
        except ValueError:continue
        Z,V,U,D,x=A
        X,E,shift,actual=refocus(A,w)
        assert abs(k-x)<1.e-12
        cc=c.copy();cc[3]=-x
        tt=t.copy();tt[2]=u;tt[3]=(E-1.)/x
        alt=action(cc,tt,g,q,p)
        err=np.max(abs(alt[0]-X))
        assert err<1.e-9
        ht=np.sqrt(dot(U,U))
        bound,h=fit(E*w0[2],[U[...,0],-U[...,1]],w,1./ht)
        cheap,h=fit(E*w0[2],[U[...,0],-U[...,1]],w)
        L,a=fit(E*w0[2],[U[...,0],-U[...,1]],w,1./np.max(ht,axis=2,keepdims=True))
        partial=weighted(center(X,w),w).reshape(X.shape)
        xy=np.sqrt((partial**2).sum(axis=(1,2,3)))*1.e3
        print('u',round(u,4),'y',round(y,5),'true',round(actual,4),'axis',round(xy[0],6),
              'angular',np.round(20.*np.sqrt([bound,L,cheap]),5))
        checks.append(dict(u=u,y=y,score=(actual/20.)**2,axis_energy=xy[0]**2,
                          angular=bound,cheap=cheap,angle_max=L,sensor=tt[3],err=err))
    result['tested']=checks
    return result


def run():
    objects=json.loads(Path('runs/r3moments.json').read_text())
    values=[analysis(t['key'],i==0)for i,t in enumerate(objects)]
    Path('runs/r3captest.json').write_text(json.dumps(values,indent=2)+'\n')


if __name__=='__main__':run()

