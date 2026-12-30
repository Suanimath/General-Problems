"""Seventh-degree simultaneous two-wavelength aiming, preserving exact
colour differences at the first rear surface or a legal air-gap stop.
No derivative dispersion surrogate; the two pre-stop height denominators
are cancelled symbolically before numerical root finding.
"""
from d5gc_aim import *

class Poly:
    """Batch univariate polynomials, ascending x coefficients."""
    __array_priority__=1000
    def __init__(self,v):
        if isinstance(v,Poly):self.q=v.q;return
        a=np.asarray(v)
        if a.ndim==1:a=a[:,None]
        if a.ndim==0:a=a.reshape(1,1)
        self.q=a
    def __add__(self,v):
        a=self.q;b=Poly(v).q
        m=max(a.shape[1],b.shape[1]);n=max(len(a),len(b))
        r=np.zeros((n,m),dtype=np.result_type(a,b))
        r[:,:a.shape[1]]+=a;r[:,:b.shape[1]]+=b
        return Poly(r)
    __radd__=__add__
    def __neg__(self):return Poly(-self.q)
    def __sub__(self,v):return self+(-Poly(v))
    def __rsub__(self,v):return Poly(v)+(-self)
    def __mul__(self,v):
        a=self.q;b=Poly(v).q
        if a.shape[1]==1 or b.shape[1]==1:return Poly(a*b)
        return Poly(conv(a,b))
    __rmul__=__mul__
    def take(self,i,x):
        return dot(self.q[i],x)
def coupled(K,L,depth,slot,tau,J,T,dz,du):
    """U_J-U_T=du, Z_J-Z_T=dz. No condition on their means."""
    p,q,b,u,a,v,e,k=K;n,m=L[:,:,1].T
    E=Poly(np.column_stack([e,-b]));O=Poly(0.*e);I=Poly(1.+0.*e);X=Poly(np.column_stack([0.*e,e*0+1.]))
    kk=[Poly(k),Poly(-u),O]
    if slot==4:
        h=Poly(a-p*tau);s=E;t=I
    elif slot==1:
        h=Poly(a)+X*p;s=I;t=E
    else:raise ValueError(slot)
    def parts(j):
        N,M=L[:,:,j].T
        P,R,S,H,_,B=lens_factors(K,n,m,N,M,depth)
        P=Poly(np.column_stack(P));H=Poly(np.column_stack(H));R=[Poly(R[0]),Poly(R[1]),O]
        if slot==4:
            U=H-P*tau
            V=[Poly(S[l])-R[l]*tau for l in range(3)]
        else:
            r=n/N*(N-1.)/(n-1.)
            U=Poly(1.+r*(a-1.))+X*(p*r)
            V=[Poly(S[l])+R[l]*X for l in range(3)]
        return U,V,P,R
    A,F,P,R=parts(J);B,C,Q,S=parts(T);Y=A*B
    W=[F[i]*B-C[i]*A for i in range(3)]
    H=[h*(Q*C[i]*A-P*F[i]*B)for i in range(3)]
    d=[t*(h*(R[j]-S[j])-kk[j]*dz) for j in range(3)]
    d[2]=O
    U=[s*W[j]-Y*kk[j]*du for j in range(3)]
    Z=[d[j]*Y+H[j]for j in range(3)]
    def minor(i,j):
        return (s*(W[i]*d[j]-W[j]*d[i]+h*(P-Q)*(C[i]*F[j]-F[i]*C[j]))
             +(H[i]*kk[j]-H[j]*kk[i]+Y*(d[i]*kk[j]-d[j]*kk[i]))*du)
    minors=[minor(0,1),minor(0,2),minor(1,2)]
    M,N,T=map(lambda d:Poly(d),minors)
    resultant=N*N-M*T
    # d_2 and k_2 are identically zero, some stored trailing columns vanish.
    if resultant.q.shape[1]>8:assert np.max(abs(resultant.q[:,8:]),initial=0.)==0.
    return [Poly(a.q[:,:8])for a in minors],resultant.q[:,:8],U,Z,Y

def evaluate(U,i,x,y):
    poly=[p.q[i]for p in U];a,b,c=[dot(p,x)for p in poly]
    a1,b1,c1=[dot(p[:,1:]*np.arange(1,p.shape[1]),x)for p in poly]
    return a+y*(b+y*c),a1+y*(b1+y*c1),b+2.*c*y
def inverse(P,span=7.):
    minors,r,U,Z,Y=P
    q=np.zeros((len(r),9));q[:,:r.shape[1]]=r
    i,j,x=proots(q,-span,span,False)
    y=-minors[1].take(i,x)/minors[2].take(i,x)
    ok=np.isfinite(y)&(abs(y)<20.)
    i=i[ok];j=j[ok];x=x[ok];y=y[ok]
    for k in range(3):
        f,a,b=evaluate(U,i,x,y);g,c,d=evaluate(Z,i,x,y)
        det=a*d-b*c;dx=(f*d-b*g)/det;dy=(g*a-c*f)/det
        ok=(abs(dx)<.03*(1.+abs(x)))&(abs(dy)<.03*(1.+abs(y)))
        x-=np.where(ok,dx,0.);y-=np.where(ok,dy,0.)
    f,a,b=evaluate(U,i,x,y);g,c,d=evaluate(Z,i,x,y)
    angle=abs(a*d-b*c)/(np.hypot(a,b)*np.hypot(c,d))
    return i,j,x,y,angle
def targets(t,mode):
    J,T={'FC':(0,2),'GC':(0,2),'Fd':(0,1),'Cd':(2,1)}[mode]
    v=t['rows'][J]-t['rows'][T]
    if mode=='GC':v+=np.asarray(t['transfer'][1.]['FC'])
    return J,T,v[0],v[1]
def verify(tag='d5gc_coupled'):
    rng=np.random.default_rng(34971);report=[]
    for order in (0,1):
        t=origin(order);n=1000
        params=catalogue(t,n,3712,'regular')
        K=pivot(*params);L=np.broadcast_to(t['L'],(n,2,3));A=params[2]
        x=-rng.uniform(.03,.46,n);y=-x+rng.uniform(.01,.16,n)
        tau=rng.uniform(.15,.85,n)*(x+y)-x
        for slot in (1,4):
            J,T=0,2
            z0,w0,_,_=coordinates(K,x,y,L,A,slot,J,tau)
            z1,w1,_,_=coordinates(K,x,y,L,A,slot,T,tau)
            obj=coupled(K,L,A,slot,tau,J,T,z0-z1,w0-w1)
            minors,r,U,Z,Y=obj
            ids=np.arange(n)
            err=0.
            for k,(i,j)in enumerate(((0,1),(0,2),(1,2))):
                raw=(U[i]*Z[j]-U[j]*Z[i]).q
                v=(minors[k]*Y).q
                m=min(raw.shape[1],v.shape[1])
                err=max(err,np.max(abs(raw[:,:m]-v[:,:m])/(1.+abs(v[:,:m]))))
            er=max(np.max(abs(evaluate(q,ids,x,y)[0]))for q in (U,Z))
            scale=np.max(abs(dot(r,x))/(1.+np.sum(abs(r),1)))
            with np.errstate(all='ignore'):
                i,j,v,h,ang=inverse(obj)
            near=(abs(x[i]-v)+abs(y[i]-h))<1.e-5
            obtained=len(np.unique(i[near]))
            row=dict(order=order,slot=slot,coeff_error=err,polynomial_error=scale,
                    system_error=er,hit=obtained,total=n)
            print('coupled inversion',row,flush=True)
            assert err<1.e-7 and scale<1.e-9 and obtained>.88*n
            report.append(row)
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
