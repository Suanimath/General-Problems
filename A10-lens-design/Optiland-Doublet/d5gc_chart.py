"""ABCD, isolated powers, and two translated reciprocal-thickness coordinates.

All lengths are in units of d-line EFL. For L1=[[a,e],[-p,b]],
L2=[[u,k],[-q,v]] the variables X=e/b and Y=k/u translate the
inner matrices to [[1/b,0],[-p,b]] and [[u,0],[-q,1/u]].
The full system is fixed. Physical air space is g0-X-Y.
Functions through 'frame' also accept exact Fraction arguments.
"""
import numpy as np, sys, time, json, hashlib
from pathlib import Path

def one(c,d,t,n):
    e=t/n
    p=(n-1)*(c-d+e*(n-1)*c*d)
    P=(n-1)*(c-d)/n
    return (1-e*(n-1)*c,e,-p,1+e*(n-1)*d),P
def compose(M,N):
    a,b,c,d=M;e,f,g,h=N
    return a*e+b*g,a*f+b*h,c*e+d*g,c*f+d*h
def raymap(c1,c2,c3,c4,t,g,w,n,m):
    L,P=one(c1,c2,t,n);R,Q=one(c3,c4,w,m)
    M=compose(R,compose((1,g,0,1),L))
    return M,(P,Q),L,R
def extract(cv,t,g,w,n,m):
    (A,B,C,D),(P,Q),L,R=raymap(*cv,t,g,w,n,m)
    a,e,p1,b=L;u,k,q1,v=R
    p=-p1;q=-q1
    X=e/b;Y=k/u;g0=g+X+Y
    return (p,q,b,u,g0),X,Y,(A,B,C,D),(P,Q)
def fixed(p,q,A,D):
    b=p*D+q;u=q*A+p
    g0=1/(p*b)+1/(q*u)-1/(p*q)
    return p,q,b,u,g0
def restore(L,X,Y,n,m):
    p,q,b,u,g0=L
    e=X*b;k=Y*u
    a=(1-e*p)/b;v=(1-k*q)/u
    c1=(1-a)/((n-1)*e);c2=(b-1)/((n-1)*e)
    c3=(1-u)/((m-1)*k);c4=(v-1)/((m-1)*k)
    return c1,c2,c3,c4,n*e,g0-X-Y,m*k
def petz(K,n,m):
    p,q,b,u,g0=K
    return p/(n*b)+q/(m*u), (b-1)**2/(n*b*b), (u-1)**2/(m*u*u)
def isolated(Phi,P,t,n):
    # Roots are exchanged by reflecting and reversing the two surfaces.
    disc=t*t*P*P+4*t*(Phi/n-P)
    s=2-t*P
    def build(root):
        a=(s+root)/2;b=(s-root)/2
        return (1-a)*n/((n-1)*t),(b-1)*n/((n-1)*t)
    v=np.sqrt(disc)
    return build(v),build(-v),disc
def parity(K,n,m,g,P):
    p,q,b,u,g0=K
    H,alpha,beta=petz(K,n,m)
    span=g0-g;rhs=H-P
    mid=rhs*span+alpha-beta
    disc=mid*mid-4*rhs*alpha*span
    # Avoid cancellation in the smaller root. Filter zero roots separately.
    z=(mid+np.copysign(np.sqrt(disc),mid))/2
    x=z/rhs;y=alpha*span/z
    return (x,span-x),(y,span-y),disc
def dispersion(p,b,n,N):
    gamma=(N-1)/(n-1)
    rat=n/N
    h=rat*gamma
    s=1+h*(b-1)
    pc=gamma*s*p/b
    pt=-gamma*(1-h)*(b-1)**2/(b*b)
    # T(-X)L at wavelength N has first row [A+B X, W X].
    # Power pc + pt/X and lower-right s.
    A=1-h*(1-1/b)+pt;B=pc-h*p;W=rat*b-s
    return A,B,W,pc,pt,s
def frame(K,X,Y,n,m,N,M):
    p,q,b,u,g0=K
    a,d,h,P,E,B=dispersion(p,b,n,N)
    v,r,l,Q,H,U=dispersion(q,u,m,M)
    left=(a+d*X,h*X,-P-E/X,B)
    right=(U,l*Y,-Q-H/Y,v+r*Y)
    return compose(right,compose((1,g0,0,1),left))

def spectral_solver(K,n,m,N,M,Z):
    # Coefficients of XY times the first column of the sensor row
    # and Y times its second column. Ascending powers, rows by X.
    p,q,b,u,g0=K
    a,d,h,P,E,B=dispersion(p,b,n,N)
    v,r,l,Q,H,U=dispersion(q,u,m,M)
    f0=-Z*H;f1=U-Z*Q
    g1=g0*f1+Z*v;g2=l+Z*r
    j0=g0*f0
    return ((-j0*E,-g1*E,-g2*E),
            (f0*a-j0*P,f1*a-g1*P,-g2*P),
            (f0*d,f1*d)),((j0*B,g1*B,g2*B),(f0*h,f1*h))
def polys(K,L,Z,diff=(0.,0.),w=(1.,0.,-1.)):
    p,q,b,u,g0=K
    n,m=L[:,:,1].T
    x=tuple(np.broadcast_to(v,n.shape) for v in K)
    data=[spectral_solver(x,n,m,L[:,0,k],L[:,1,k],Z)for k in range(3)]
    def component(ix,k):
        return sum(np.column_stack(t[ix][k])*c for c,t in zip(w,data)if c!=0.)
    A,B,C=[component(0,j)for j in range(3)]
    D,E=[component(1,j)for j in range(2)]
    B[:,1]-=diff[0];D[:,1]-=diff[1]
    return A,B,C,D,E
def conv(P,Q):
    R=np.zeros((len(P),P.shape[1]+Q.shape[1]-1))
    for j in range(P.shape[1]):R[:,j:j+Q.shape[1]]+=P[:,j:j+1]*Q
    return R
def resultant(P):
    A,B,C,D,E=P
    # A+B X+C X²=0, D+E X=0
    z=conv(C,conv(D,D))-conv(B,conv(D,E))
    z[:,:5]+=conv(A,conv(E,E))
    return z
def dot(P,x):
    v=np.zeros(len(P))
    for col in P.T[::-1]:v=v*x+col
    return v
def converter(f,K,X,Y,L):
    n,m=L[:,:,1].T
    c1,c2,c3,c4,t,g,w=restore(K,X,Y,n,m)
    f=np.broadcast_to(f,X.shape)
    x=np.column_stack([100*c1/f,100*c2/f,100*c3/f,t*f/10,g*f/10,w*f/10,0*f,.5+0*f,f-100])
    return x,c4
def existing(x,L):
    x=np.atleast_2d(x);f=100.+x[:,8];n,m=L[:,:,1].T
    c1,c2,c3=(x[:,:3]*f[:,None]*.01).T
    t,g,w=(10*x[:,3:6]/f[:,None]).T
    M=raymap(c1,c2,c3,0,t,g,w,n,m)[0]
    c4=(M[2]+1)/((1-m)*M[0])
    return extract((c1,c2,c3,c4),t,g,w,n,m)
def focus(M,z):
    A,B,C,D=M
    return A+z*C,B+z*D
def color(K,X,Y,L,Z):
    n,m=L[:,:,1].T
    F,C=[focus(frame(K,X,Y,n,m,L[:,0,k],L[:,1,k]),Z)for k in (0,2)]
    return F[0]-C[0],F[1]-C[1]
def physical(K,X,Y,L,f=100.999995):
    p,q,b,u,g0=K;n,m=L[:,:,1].T
    z,c4=converter(f,K,X,Y,L)
    a=frame(K,X,Y,n,m,n,m)
    s=[frame(K,X,Y,n,m,L[:,0,k],L[:,1,k])for k in (0,2)]
    fc=f*(-s[0][0]/s[0][2]+s[1][0]/s[1][2])
    return z,fc,a[0],c4
def key_data(key):
    from d4_native import load,G
    x,i,s=load(key);L=G[i][None]
    K,X,Y,M,h=existing(x,L)
    p,q,b,u,g0=K
    A,B,C,D=M
    assert abs(C[0]+1)<1.e-9
    f=100.+x[8];g=x[4]*10./f
    return dict(x=x,L=L[0],i=i,s=s,f=f,g=g,frame=np.array(K).ravel(),M=np.array(M).ravel(),
       X=float(X[0]),Y=float(Y[0]),P=np.array(h).ravel(),Z=A[0]+x[6]*.1/f)


def roots5(P,lo=-3.,hi=5.):
    from d5_sagcoma import proots
    eq=resultant(P)
    i,j,Y=proots(eq,lo,hi,False)
    A,B,C,D,E=[dot(p[i],Y)for p in P]
    valid=np.isfinite(Y)&(abs(E)>1.e-13)
    i,j,Y=i[valid],j[valid],Y[valid]
    X=-D[valid]/E[valid]
    # A transversely degenerate root is not a numerical exclusion.
    return i,j,X,Y
def direct(cv,n,m):
    a,b,c,d=1,0,0,1
    for k,(ni,nj) in enumerate(((1,n),(n,1),(1,m),(m,1))):
        phi=(nj-ni)*cv[k]
        c-=phi*a;d-=phi*b
        if k<3:
            e=cv[k+4]/nj
            a+=c*e;b+=d*e
    return a,b,c,d
def exact(tag='d5gc_exact',count='720'):
    from fractions import Fraction as Q
    import random
    r=random.Random(815492)
    total=0;hist=np.zeros(6,int);checks=0;lead=0
    while total<int(count):
        n,m=[Q(r.randint(139,207),100)for j in range(2)]
        z=[Q(r.randint(-28,32),9)for j in range(4)]
        if total%13==0:z[0]=Q(0)
        t,w=[Q(r.randint(1,60),21)for j in range(2)]
        g=Q(0)if total%11==0 else Q(r.randint(1,14),29)
        cv=(*z,t,g,w)
        M=direct(cv,n,m)
        if M[2]==0:continue
        try:K,X,Y,U0,(P,Q0)=extract(z,t,g,w,n,m)
        except ZeroDivisionError:continue
        p,q,b,u,g0=K
        assert restore(K,X,Y,n,m)==cv and M==U0 and frame(K,X,Y,n,m,n,m)==M
        H,a,d=petz(K,n,m)
        assert H-a/X-d/Y==P+Q0
        checks+=4
        h=H-P-Q0;span=g0-g
        assert h*X*X-(h*span+a-d)*X+a*span==0
        checks+=1
        if p!=0 and q!=0:
            f=-1/M[2];A,B,C,D=M
            K1=fixed(p*f,q*f,A,D)
            assert K1==(p*f,q*f,b,u,g0/f)
            checks+=1
        for j,(c1,c2,R,phi,ps,l)in enumerate(((z[0],z[1],t,p,P,n),(z[2],z[3],w,q,Q0,m))):
            delta=(R*ps)**2+4*R*(phi/l-ps)
            assert delta==((l-1)*R*(c1+c2)/l)**2
            assert one(-c2,-c1,R,l)[0][2]==-phi
            checks+=2
        Z=Q(r.randint(-13,37),19)
        solns=[]
        for sg in (1,-1):
            N=n+sg*Q(r.randint(1,8),333)
            M2=m+sg*Q(r.randint(1,8),421)
            dev=direct(cv,N,M2);expected=focus(dev,Z)
            assert dev==frame(K,X,Y,n,m,N,M2)
            mat=spectral_solver(K,n,m,N,M2,Z)
            def calc(P):
                return sum(sum(a*Y**j for j,a in enumerate(row))*X**i for i,row in enumerate(P))
            assert calc(mat[0])==X*Y*expected[0] and calc(mat[1])==Y*expected[1]
            checks+=3
            solns.append((mat,expected))
        ((A,B),C0),((D,E),C1)=solns
        def diff(a,b):return tuple(u-v for u,v in zip(a,b))
        def ev(row):return sum(u*Y**j for j,u in enumerate(row))
        A0,A1,A2=[diff(a,b)for a,b in zip(A,D)]
        B0,B1=[diff(a,b)for a,b in zip(B,E)]
        a=ev(A0);d=ev(A1)-Y*(C0[0]-C1[0]);c=ev(A2)
        e=ev(B0)-Y*(C0[1]-C1[1]);k=ev(B1)
        assert a*k*k-d*e*k+c*e*e==0
        checks+=1
        lead+=int((A2[1]*B0[2]-A1[2]*B1[1])*B0[2]!=0)
        hist+=np.array([b<0,u<0,p>0,q<0,z[0]==0,g==0])
        total+=1
    print('fraction checks',total,checks,hist,lead,flush=True)
    record=dict(seed=815492,count=total,equalities=checks,degree5=lead,
          categories=['b<0','u<0','p>0','q<0','first_plane','gap_zero'],totals=hist.tolist())
    Path('runs/'+tag+'.json').write_text(json.dumps(record,indent=2)+'\n')
def verify(tag='d5gc_chart',samples='6000'):
    from d5_sigma import archived
    from d4_native import G
    t0=time.monotonic()
    x,i=archived(int(samples));L=G[i];f=100.+x[:,8]
    K,X,Y,M,Pet=existing(x,L)
    p,q,b,u,g0=K
    n,m=L[:,:,1].T
    C=restore(K,X,Y,n,m)
    xx,_=converter(f,K,X,Y,L)
    delta=np.max(abs(x[:,:6]-xx[:,:6])/(1.+abs(x[:,:6])),axis=1)
    h=np.ones((len(L),3))
    Z=M[0]+x[:,6]*.1/f
    V=[]
    for k in (0,1,2):
        R=frame(K,X,Y,n,m,L[:,0,k],L[:,1,k])
        R0=direct(C,L[:,0,k],L[:,1,k])
        h[:,k]=np.max(abs(np.subtract(R,R0))/(1.+np.abs(R0)),axis=0)
        V.append(np.asarray(focus(R0,Z)))
    P=polys(K,L,Z,V[0]-V[2])
    a,b0,c,d,e=[dot(v,Y)for v in P]
    check=np.max(np.c_[abs(a+b0*X+c*X*X),abs(d+e*X)],1)/(1+abs(X*Y))
    H,alpha,beta=petz(K,n,m)
    qp=abs(H-alpha/X-beta/Y-Pet[0]-Pet[1])/(1.+abs(Pet[0]+Pet[1]))
    ix=np.flatnonzero((abs(X)<4)&(abs(Y)<4)&(abs(b)>.15)&(abs(u)>.15)&(abs(p)>.05)&(abs(q)>.05))
    j,k,X0,Y0=roots5([v[ix]for v in P],-4.,4.)
    err=np.full(len(ix),np.inf)
    np.minimum.at(err,j,np.hypot(X0-X[ix[j]],Y0-Y[ix[j]]))
    ok=err<1.e-6
    rec=dict(test_rows=len(i),inverse_rows=len(ix),inverse_roots=len(j),back=int(sum(ok)),
             other_roots=int(sum(np.hypot(X0-X[ix[j]],Y0-Y[ix[j]])>.001)),
             anchor=float(err[0]),elapsed=time.monotonic()-t0)
    for key,values in [('restore',delta),('spectral',h.ravel()),('power',qp),('equations',check)]:
        rec[key]=np.quantile(values,[.5,.99,.999,1.]).tolist()
        assert rec[key][1]<2.e-8
    print('verified',rec,flush=True)
    assert rec['anchor']<1.e-7
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
