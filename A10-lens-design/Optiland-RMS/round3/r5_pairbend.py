"""Pairwise allocation of signed principal-plane offsets with unchanged
physical air gaps, six powers, physical S6 height, and d-line ABCD.
For any prescribed Petzval sum the exact inverse needs only a quadratic.
"""
from r5_principal import *
interfaces=(0,1,3,4)
def line_heads(x,I,j):
    assert j in interfaces
    a,b,e,p,l,r,g=layers(x)
    n=qc.G[I,1]
    # +u on exit of lens j, -u on entrance of j+1
    E=e[...,j];F=e[...,j+1]
    H=1.-p[...,j]*l[...,j];K=1.-p[...,j+1]*r[...,j+1]
    X=(a[...,j]+b[...,j])/n[...,j];Y=(a[...,j+1]+b[...,j+1])/n[...,j+1]
    U=(p[...,j]*l[...,j])**2/(n[...,j]*E)
    V=(p[...,j+1]*r[...,j+1])**2/(n[...,j+1]*F)
    return E,F,H,K,X,Y,U,V
def value(c,s):
    E,F,H,K,X,Y,U,V=c
    return X+Y+s*(U/(E+H*s)-V/(F-K*s))
def roots(c,target):
    E,F,H,K,X,Y,U,V=c
    d=X+Y-target
    # d (E+Hs)(F-Ks) + s[U(F-Ks)-V(E+Hs)]
    a=-d*H*K-U*K-V*H
    b=d*(H*F-K*E)+U*F-V*E
    z=d*E*F
    det=b*b-4.*a*z
    with np.errstate(all='ignore'):
        y=-.5*(b+np.copysign(np.sqrt(np.maximum(0.,det)),b))
        x0=np.where(a!=0.,y/a,-z/b)
        x1=np.where(y!=0.,z/y,0.)
    # If both the linear and quadratic terms vanish, zero represents
    # the constant matching line. Other points are not enumerated there.
    x0=np.where((a==0.)&(b==0.)&(z==0.),0.,x0)
    x1=np.where((a==0.)|(y==0.),x0,x1)
    both=(det>=0.)&((a!=0.)|(b!=0.)|(z==0.))
    return np.where(both[...,None],np.stack([x0,x1],-1),np.nan)
def bend(x,I,j,u):
    assert j in interfaces
    a,b,e,p,l,r,g=layers(x)
    L=np.broadcast_to(l,(*u.shape,6)).copy();R=np.broadcast_to(r,L.shape).copy()
    L[...,j+1]-=u;R[...,j]+=u
    Y=rebuild(x,L,R)
    Y[...,25:]=qc.h[I].reshape(*I.shape[:-1],18)
    return Y
def peak(c):
    E,F,H,K,X,Y,U,V=c
    A=np.sqrt(U*E);B=np.sqrt(V*F)
    return (A*F-B*E)/(A*K+B*H)
def test(tag='r5_pairbend',num='1200'):
    rng=np.random.default_rng(1234567);n=int(num);rows=[]
    for key in ('f4n1','f4c','p4Long:2','p4nAfter:19'):
        x,i=load_root(key);M,T=transfer(x)
        v=rng.choice(qc.catalogue,(n,6));g0=layers(x)[-1]
        for j in interfaces:
            tab=line_heads(x,v,j)
            E,F,H,K,X,Y,U,V=tab
            u=rng.uniform(-2.,2.,n);u=np.clip(u,-.45*E/max(abs(H),.1),.45*F/max(abs(K),.1))
            y=bend(x,v,j,u);ph=petzval(y).sum(1)
            ref=petzval(y)[:,j:j+2].sum(1)
            err=np.max(abs(ref-value(tab,u)))
            s=roots(tab,ref)
            d=np.min(abs(s-u[:,None]),axis=1)
            assert np.all(np.isfinite(d)) and err<1.e-11 and np.quantile(d,.999)<1.e-5
            a,b=transfer(y);e1=metric_error(a,M).max();e2=metric_error(b,T).max()
            e3=metric_error(layers(y)[-1],g0).max()
            assert max(e1,e2,e3)<1.e-9
            ep=0.
            if min(H,K)>0.:
                t=peak(tab)
                assert np.min(E+H*t)>0. and np.min(F-K*t)>0.
                ep=float(np.max(ref-value(tab,t)));assert ep<1.e-10
            new=petzval(x).sum()-ph+ref
            r=roots(tab,new)
            ok=np.isfinite(r)&(E+H*r>2./(-M[2]*49.5*qc.G[v[:,j],1,None]))&(F-K*r>2./(-M[2]*49.5*qc.G[v[:,j+1],1,None]))
            rows.append(dict(key=key,interface=j+1,coefficients=[float(t)for t in (H,K)],count=n,rootmax=float(d.max()),
                formula=float(err),ABCD=float(e1),stop=float(e2),gap=float(e3),peak=ep,feasible=np.bincount(ok.sum(1),minlength=3).tolist()))
        print(key,[(z['interface'],z['feasible'])for z in rows[-4:]],flush=True)
    qc.save('runs/'+tag+'.json',dict(seed=1234567,rows=rows))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
