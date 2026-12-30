"""Design all four refractors from two direction histories.

One is the normalised d line at zero aperture, the other a finite meridional
ray at any one wavelength. Lengths are in units f_d. No small angle
approximation for the second ray. At each interface solve for curvature
and one plus curvature times the preceding thickness (when nonzero).
"""
from d5_cusp import *
from d5_map import encode,decode
from scipy.optimize import brentq

def sag(c,h):return c*h*h/(1.+np.sqrt(1.-(c*h)**2))
def power(p,n):return np.sqrt(n*n-p*p)
def snell(k,p,n,m):
    return m*np.sin(np.arcsin(p/n)+np.arcsin(k/m)-np.arcsin(k/n))
def momentum(p,y,n,m):
    w=power(p,n);u=power(y,m)
    if w*u+p*y<min(n,m)**2-1.e-10:raise ValueError('unphysical angle')
    return (w*y-p*u)/(np.sign(n-m)*np.hypot(p-y,w-u))
def state(x,i):
    a=encode(x,i)
    t,(l,p),c,_=forward(*a)
    n,m,q,x,y,z,E,g,U=a
    return np.array([x,y,z,-1.]),np.array(c),np.array([n*E,g,m*U])
def material(i,k):
    return np.array([1.,G[i[0],k],1.,G[i[1],k],1.])

def encode_two(x,i,h,angle=0.,color=1):
    f=100.+x[-1]
    P,c,d=state(x,i)
    g=material(i,color)
    a=h/f;w=np.cos(angle);p=np.sin(angle)
    K=[];Y=[];Z=[]
    for j in range(4):
        k=p+c[j]*a*w
        K.append(k)
        p=snell(k,p,g[j],g[j+1]);w=power(p,g[j+1]);Y.append(p)
        # crossed level of W*y at the current vertex just after refraction
        A=(k-p)/c[j]
        Z.append(A)
        if j!=3:a=(A+d[j]*p)/w
    return P,np.array(Y),np.array(K),np.array(Z)

def restore_two(i,f,h,angle,color,P,Y,diag=False,t0=None):
    n=material(i,1);m=material(i,color)
    U=1.;V=h*np.cos(angle)/f
    a=0.;b=np.sin(angle)
    cs=[];ds=[];det=[];ks=[]
    for j in range(4):
        p=P[j];y=Y[j]
        kp=(n[j]*p-n[j+1]*a)/(n[j]-n[j+1])
        k=momentum(b,y,m[j],m[j+1])
        if not j:
            c=kp/U
            if abs(k-(b+V*c))>1.e-10:raise ValueError('first two rays demand different radii')
        else:
            D=U*b-V*a
            if abs(D)<1.e-14:raise ValueError('singular plane')
            det.append(D)
            if j==1 and t0 is not None:
                c=(kp-a)/(U+t0*a)
                ds.append(t0)
            else:
                c=(kp*b-k*a)/D
                q=(U*k-V*kp)/D
                if abs(c)<1.e-12:raise ValueError('plane')
                ds.append((q-1)/c)
        cs.append(c);ks.append(k)
        U=(kp-p)/c;V=(k-y)/c
        a,b=p,y
    x=np.r_[np.array(cs[:3])*100./f,np.array(ds)*f/10,0.,.5,f-100.]
    return (x,np.array(cs),np.array(det),np.array(ks)) if diag else x
def select(x,i,h=5.1,k=1):
    P,Y,J,Z=encode_two(x,i,h,0.,k)
    n,m=G[i,1]
    f=100+x[8]
    scale=h/f
    A=(m+P[2])/(m-1)
    return np.r_[P[:3],x[3]*10./f,-Y[3]/scale-1.,(J[3]-A*Y[3])/scale]
def launch(v,i,h=5.1,k=1,f=100.99999):
    n,m=G[i,1];fn,fm=G[i,k]
    x,y,z,t,e,delta=v
    A=(m+z)/(m-1)
    scale=h/f
    c1=x/(1.-n);a=1.+x*t/n
    c2=(y-x)/((n-1)*a)
    k1=c1*scale
    p1=snell(k1,0.,1.,fn)
    k2=p1+c2*((k1-p1)/c1+t*p1)
    p2=snell(k2,p1,fn,1.)
    p4=-scale*(1.+e)
    k4=A*p4+delta*scale
    p3=snell(k4,p4,1.,fm)
    return restore_two(i,f,h,0.,k,np.r_[x,y,z,-1.],np.array([p1,p2,p3,p4]),t0=t)

def alternatives(key='d4plane10',h=5.1,k=1,zero=False):
    x,i,s=load(key)
    p,y,K,Z=encode_two(x,i,h,0.,k)
    n,m=G[i,1]
    E=(m+p[2])/(m-1)
    a=E if zero else K[-1]/y[-1]
    M=G[i[1],k]
    if a<=1:return []
    km,fm=critical(a,M)
    beta=np.arcsin(y[2]/M)
    levels=np.unique([-1.,-km,km,1.])
    fun=lambda t:F(t,a,M)-beta
    out=[]
    for l,r in zip(levels,levels[1:]):
        if fun(l)*fun(r)>=0:continue
        t=brentq(fun,l,r,xtol=1.e-15)
        u=y.copy();u[-1]=t/a
        try:
            z,c,det,ks=restore_two(i,100+x[8],h,0.,k,p,u,True)
        except (ValueError,FloatingPointError):continue
        row=dict(k=t,p=u[-1],det=det.tolist(),z=z.tolist(),same=bool(abs(t-K[-1])<1.e-9),offset=(a-E)/c[3]*-1,curve=c[3])
        if min(z[3:6])>=0.:
            try:
                r0,g,o=trace(z,i,s,6,14)
                row.update(score=float(r0@r0),slack=float(g.min()))
            except ArithmeticError:pass
        out.append(row)
    return out
def test(tag='d5_two'):
    lenses=['d4plane10','d5_twins_near','d5_twins_fold','d5_twins_far','d5_twins_same_six','d4plane0','d5_bestLift','d5_bestA','d4exp2','d4sag']
    out=[]
    for key in lenses:
        x,i,s=load(key);f=100+x[8]
        worst=0;unstable=[];T=[];count=0;values=[]
        for k in range(3):
            for h in [2.,4.,5.1,6.25]:
                for theta in [0.,.0311,-.026]:
                    p,y,kk,w=encode_two(x,i,h,theta,k)
                    z,c,d,t=restore_two(i,f,h,theta,k,p,y,True)
                    err=np.max(abs(z[:6]-x[:6]))
                    assert np.max(abs(t-kk))<1.e-10,(key,h,k,err)
                    if err>5.e-7:
                        unstable.append(dict(h=h,color=k,angle=theta,err=float(err),pivots=d.tolist()))
                    worst=max(err,worst);count+=1
                q=select(x,i,h,k)
                z=launch(q,i,h,k,f)
                worst=max(worst,np.max(abs(z[:6]-x[:6])))
                assert np.max(abs(z[:6]-x[:6]))<5.e-7,(key,k,h,z)
                if h==5.1:values.append(q.tolist())
                for zero in [False,True]:
                    branches=alternatives(key,h,k,zero)
                    T.append(dict(h=h,k=k,zero=zero,roots=branches))
        alt=[u for signs in T if not signs['zero'] for u in signs['roots']if not u['same']]
        good=[u for u in alt if u.get('slack',-1)>=-1.e-10]
        print(key,np.round(values[1],6),'{:.2g}'.format(worst),len(alt),len(good),flush=True)
        out.append(dict(key=key,tests=count,max_error=worst,warnings=unstable,values=values,branches=T,other=len(alt),good=len(good)))
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
