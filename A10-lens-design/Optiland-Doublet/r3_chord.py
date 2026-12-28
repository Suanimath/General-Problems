"""Remove the d-line projective denominator before interpolating exact
paraxial colour at the F and C lines. Test the degree limits and interval
root counts over Q. Separate from finite-aperture scoring.
"""
from r3_line import *
from r3_pencil import data
import sympy as sp


def heights(y,h):
    x,r,v=y;E,g,U=h
    a=1+x*E;b=a+r*g;A=b+v*U
    return a,b,A


def numerators(n,m,N,M,y,h):
    x,r,v=y;E,g,U=h
    a,b,A=heights(y,h)
    # Distribute the common denominators between the height and momentum
    # rows. Both right-hand sides (collimated and chief) are carried along.
    j=(N-1)/(n-1);k=(M-1)/(m-1)
    u=np.array([j*x,1+0*x])
    Y=np.array([1+0*x,0*x])+n*E/N*u
    p=a*u+j*(r-x)*Y
    Y=a*Y+g*p
    p=b*p+k*(v-r)*Y
    Y=b*Y+m*U/M*p
    p=A*p-k*(v+1)*Y
    # Position at A is (Y+p)/(a b). Back focus is -A Y[0]/p[0].
    return Y,p


def direct_color(n,m,N,M,y,h):
    x,r,v=y;E,g,U=h
    a,b,A=heights(y,h)
    c=(x/(1-n),(r-x)/(n-1)/a,(r-v)/(m-1)/b,-(v+1)/(m-1)/A)
    t=(E*n,g,U*m,A)
    p=np.array([x*0,1+x*0])
    X=p[::-1].copy()
    for i,(l,s)in enumerate(zip([1,N,1,M],[N,1,M,1])):
        p=p-c[i]*(s-l)*X
        X=X+t[i]*p/s
    return X,p


def interp(vec):
    z=[np.asarray(p,dtype=object)for p in vec]
    co=[];w=[Q(1)]
    while z:
        co.append(z[0]*0)
        for j,v in enumerate(w):co[j]+=v*z[0]
        i=len(w)
        w=[((w[j-1] if j else 0)-(i-1)*(w[j]if j<i else 0))/Q(i)for j in range(i+1)]
        z=[b-a for a,b in zip(z,z[1:])]
    return np.stack(co)


def value(A,t):
    a=A[-1]
    for j in range(len(A)-2,-1,-1):a=t*a+A[j]
    return a


def check_exact(num=256):
    rng=np.random.default_rng(223700)
    count=0;flat=0
    for idx in range(num):
        n,m=[Q(int(j),100)for j in rng.integers(141,221,2)]
        q=Q(int(rng.integers(42,195)),100)
        y=np.array([Q(int(j),50)for j in rng.integers(-150,151,3)])
        if idx%5<3:y[idx%5]=Q(0)
        h=np.array([Q(int(j),100)for j in rng.integers(4,120,3)])
        if idx%7==0:h[1]=Q(0)
        M=matrices(n,m,q,*y)
        if not all(heights(y,h)):continue
        K,F,_=moments(M,y,h)
        # Match the first spectral derivative after clearing N and M.
        a,b,A=heights(y,h)
        def spec(s):
            N=n+(n-1)*s;R=m+(m-1)*q*s
            Y,p=numerators(n,m,N,R,y,h)
            return (Y+p)*N*R
        denom=a*b
        co=interp([spec(Q(t))for t in range(5)])
        assert np.array_equal(co[0],np.array([0,a*b*n*m]))
        assert co[1,0]==-denom*n*m*K[0]
        assert co[1,1]==denom*(m*(n-1)+n*(m-1)*q-n*m*F[0])
        assert np.array_equal(value(co,Q(-1,100)),spec(Q(-1,100)))
        count+=1
        p0,dp=line(M,K)
        if p0 is None:continue
        N=n+Q(7,500);R=m-Q(3,400)
        V=interp([np.stack(numerators(n,m,N,R,y,p0+u*dp))for u in range(4)])
        for u in (Q(3,17),Q(-2,45)):
            H=p0+u*dp;a,b,A=heights(y,H)
            if not (a*b*A):continue
            Y,p=value(V,u)
            U,P=direct_color(n,m,N,R,y,H)
            assert np.array_equal((Y+p)/(a*b),U)
            assert np.array_equal(p/(a*b*A),P)
            flat+=1
    print('exact spectral',count,'spacing',flat)
    return dict(spectral_polynomials=count,paraxial_checks=flat)


def polyq(A,t):
    return sp.Poly(sum(sp.Rational(v)*t**i for i,v in enumerate(A)),t,domain=sp.QQ)


def cases():
    results=[];t=sp.symbols('t')
    for obj in read('runs/r3targets.json')['fixtures']:
        key=obj['key']
        c,d,gg=data(key)
        n,m=map(Q,gg[:,1])
        V,W=[(Q(j)-1)/(Q(i)-Q(k))for i,j,k in gg];q=V/W
        # Normalize with exact d-line paraxial power inferred from the four
        # physical curvatures. Retain fifth-decimal candidate variants too.
        height=Q(1);v=Q(0);angles=[]
        for j,(i,k)in enumerate(zip([1,n,1,m],[n,1,m,1])):
            v-=(k-i)*height*Q(c[j])
            if j<3:
                angles.append(v);height+=v*Q(d[j])/k
        f=-1/v
        y=np.array([s*f for s in angles])
        h=np.array([Q(d[0])/n/f,Q(d[1])/f,Q(d[2])/m/f])
        M=matrices(n,m,q,*y)
        K,F,_=moments(M,y,h)
        p,l=line(M,K)
        if l is None:continue
        j=np.argmax(abs(l));r=(h[j]-p[j])/l[j]
        assert np.array_equal(p+l*r,h)
        X,D=conic(M,y,(K,F),p,l)
        study=polyq(deriv(X,D,[Q(1),Q(1)]),t)
        assert study.degree()<=4 and study.eval(sp.Rational(r))==0
        # Angular and axial exact paraxial moments need only two cubics per colour.
        P=[];S=[];den=polyq(D,t);cc=[]
        for i in (0,1,2):
            n0,m0=map(Q,gg[:,i])
            polynomial=interp([np.stack(numerators(n,m,n0,m0,y,p+j*l))for j in range(4)])
            c=[polyq(u,t)for u in polynomial.sum(axis=1).T]
            if i==1:assert c[0].is_zero and c[1]==den
            S.append(c);P.append([polyq(v,t)for v in polynomial[:,:,0].T])
            Y,U=value(polynomial,r)
            cc.append(-f*height*Y[0]/U[0])
        A0=heights(y,p)[-1];A1=heights(y,p+l)[-1]
        B=polyq([A0,A1-A0],t)
        diff=f*B*(P[0][0]*P[2][1]-P[2][0]*P[0][1])
        scale=P[0][1]*P[2][1];edges=[diff+scale.mul_ground(sp.Rational(i,10)) for i in (-1,1)]
        tr=sp.Rational(r)
        assert diff.eval(tr)/scale.eval(tr)==sp.Rational(cc[2]-cc[0])
        assert max(v.degree() for v in edges)<=7
        # Centre each column over wavelength. The denominator is still a*b.
        a=[3*sum((s[k]**2 for s in S),start=den*0)-sum((s[k]for s in S),start=den*0)**2 for k in (0,1)]
        W=a[0]+a[1]
        stat=W.diff()*den-2*W*den.diff()
        assert stat.degree()<=7
        z=dict(key=key,f=float(f),efd_diff_FC=float(cc[0]-cc[2]),quartic=study.degree(),
            field_zero_derivative=True,chromatic_stationary=stat.degree(),
            chromatic_constraint=[u.degree()for u in edges])
        print(z);results.append(z)
    return results


if __name__=='__main__':
    tab=dict(exact=check_exact(),cases=cases())
    Path('runs/r3chord.json').write_text(json.dumps(tab,indent=2)+'\n')

