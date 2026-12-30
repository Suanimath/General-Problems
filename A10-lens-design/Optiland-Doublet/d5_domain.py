"""Compact domain for a free air gap plus the whole rear lens.

The front shape and front tangent stop are held at the re-opened JSON values.
Every sin/cos, radius and thickness is enclosed by the directed operations
of r2_path. No assumed track or upper limit on either axial distance.
"""
from d4_native import G,names,unique,load
from r3_frontbox import front,pack,pupil,iv,exact,report,Interval,box
from pathlib import Path
from fractions import Fraction as Q
import numpy as np, json,sys,hashlib
def fread(key):
    a=report(key)
    truth=exact(a)
    x,i,s=load(key)
    assert s==10
    L=np.array([r['refractive_indices_FdC']for r in a['geometry']['elements']])
    assert np.array_equal(L,G[i]) and a['eligible'] and a['evaluator_version']=='2.1.0'
    c=[iv.bracket(u)for u in truth[:2]]
    t=[iv.bracket(truth[3]),box(0.)]
    n,m=map(box,L)
    H=1.-(n-1.)*c[0]*t[0]/n
    y=(n-1.)*(c[1]*H-c[0])
    assert np.min(H.l)>0 and np.min(y.l)>0
    return c,t,n,m,H,y

def hold(x):return Interval(np.min(x.l),np.max(x.h))
def compact(r,z0,z1):return z1+(z0-z1)*r
def chief(c,t,n,angle,X=0.,Y=0.):
    sa,ca=iv.sine_cosine(angle)
    return front(c,t,n,box(X),box(Y),sa,ca)
def on_rim(c,t,n,angle,spoke):
    node=pupil()[0][15*64+spoke]
    return chief(c,t,n,angle,box(node[0])*6.25,box(node[1])*6.25)

def bound_v(H,y,n,m,c,t,low,high,div=64):
    # v=-c4*T < 0 implies C=y-(m-1)*ell<0. Use the real
    # 1.5 degree extreme negative meridional pupil point, tiny x retained.
    p1,p,w,L,Y,xx,yy,h=on_rim(c,t,n,1.5,48)
    l0=max(float(low),(y/(m-1.)).l)
    if l0>=high:return box(0.),box(0.)
    Lbins=np.linspace(l0,high,div+1)
    rbins=np.linspace(0.,1.,div+1)
    r=Interval(rbins[:-1,None],rbins[1:,None])
    ell=Interval(Lbins[None,:-1],Lbins[None,1:])
    # A= W times height in plane 3 divided by B. Work with the
    # transverse vector to retain the full non-meridional geometry.
    Ax=compact(r,w*L/H,p1/y);Ay=compact(r,w*Y/H,p/y)
    t0=w-ell*(p1*Ax+p*Ay)/w
    s=(Ax.square()+Ay.square())/w.square()
    gg=(t0.square()-ell.square()*s).root()
    dt=ell*s/(t0+gg)
    bend=(m*m-1.)/((m*m-1.+gg.square()).root()+gg)
    extra=(bend/w-(m-1.))*Ay+bend*p*dt
    # k4_y=k3_y-A0*(m*Ay+extra)-v*den
    den=r*(p-y*w*Y/H)-(y+ell)/m*extra
    A0=(y+Interval((1./box(101.)).l,(1./box(99.)).h))/(m-1.)
    base=p+ell*Ay-A0*(m*Ay+extra)
    if np.min(den.l)<=0.:
        if div<256:return bound_v(H,y,n,m,c,t,low,high,2*div)
        raise ValueError(('den',np.min(den.l)))
    return hold((base+Interval(-1.,1.))/den),hold(den)
def refpoint(key):
    a=report(key)
    c1,c2,c3,t1,g,T,delta,f=exact(a)
    c4=1/Q(a['prescription']['surfaces'][-1]['radius_mm'])
    bfd=Q(a['prescription']['surfaces'][-1]['thickness_after_mm'])
    n=Q(a['geometry']['elements'][0]['refractive_indices_FdC'][1])
    H=1-(n-1)/n*c1*t1
    u=(n-1)*(c2*H-c1)
    b=H+u*g
    return [H/b,c3*b,1/f,-c4*T,b/(b+T),bfd/(b+T)]
def run(key='d5_bestApex',tag='d5_domain'):
    c,t,N,M,H,y=fread(key)
    n,m=N[1],M[1]
    F=Interval((1./box(101.)).l,(1./box(99.)).h)
    nodes,rad,angles=pupil()
    # Every feasible lens must transmit this oblique ray.
    lx,P,w,U,Y,xx,yy,h=on_rim(c,t,n,3.,16)
    L0,L1=w*Y/H[1],P/y[1]
    L=Interval(min(L0.l,L1.l),max(L0.h,L1.h))
    assert L.l>0. and P.l>0.
    ell=(Interval(-1.,1.)-P)/L
    vmax=(y[1]+F)/(m-1.)*m/y[1]
    raw,b=bound_v(H[1],y[1],n,m,c,t,ell.l,ell.h)
    v=Interval(min(0.,raw.l),vmax.h)
    domain=np.array([[0.,1.],ell.pair(),F.pair(),v.pair(),[0.,1.],[0.,np.inf]])
    # Moments for the top ray on three wavelengths, a negative pupil
    # point, two chiefs, and normalized axial rays at the quadrature radii.
    data=[H,y,N,M];special=[]
    for ang,k in [(3.,16),(1.5,48),(1.5,None),(3.,None),(3.,48),(.75,48),(1.5,16)]:
        A=on_rim(c,t,N,ang,k) if k is not None else chief(c,t,N,ang)
        l,p,w,X,Y,x,Yhit,z=A
        special.append([l,p,w,w*X,w*Yhit-p*z,Yhit,z])
        # w*(Yhit-p*z/w) is the same expression as w*Y.
        assert (np.maximum((w*Yhit-p*z).l,(w*Y).l)<=np.minimum((w*Yhit-p*z).h,(w*Y).h)).all()
    pt=Interval(rad[None,:,0],rad[None,:,1])
    zero=box(0.)
    l,p,w,X,Y,*_=front(c,t,N[:,None],zero,pt,zero,box(1.))
    tables=np.concatenate([pack(o).reshape(-1,2)for o in data+[z for a in special for z in a]+[p/pt,w*Y/pt]])
    cur=refpoint(key)
    assert all(Q(float(a))<=z and (not np.isfinite(b)or z<=Q(float(b)))for z,(a,b)in zip(cur,domain))
    point=np.array([float(z)for z in cur])
    coords=np.array([i.pair()for i in c+t])
    src=Path('runs/'+tag+'.npz')
    np.savez(src,domain=domain,table=tables,point=point,rad=rad,angles=angles,nodes=nodes,prefix=coords)
    info=dict(key=key,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),prescription=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest(),
              h=H[1].pair(),y=y[1].pair(),ell=ell.pair(),v=v.pair(),den=b.pair(),reference=point.tolist(),
              shape=coords.tolist(),right_ray=yy.pair(),direction=P.pair())
    print(info)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
