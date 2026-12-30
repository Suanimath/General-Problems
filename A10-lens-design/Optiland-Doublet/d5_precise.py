"""Exact rational round-trip and sensitivity audit for the gap polynomial.
This is an independent host check on the cases the quick solver missed.
It certifies the algebra at the input, not global coverage of prescriptions.
"""
import sympy as sp
from d5_quint import *
from fractions import Fraction as F
def rational(t):return F(float(t))
def inputs(x,indices,mode):
    n,m=map(rational,G[indices,1]);q=rational(V[indices[1]])/rational(V[indices[0]])
    f=100+rational(x[8])
    h=10*rational(x[3])/(f*n);g=10*rational(x[4])/f;k=10*rational(x[5])/(f*m)
    c1,c2,c3=[rational(a)*f/100 for a in x[:3]]
    p=-(n-1)*c1; H=1+h*p
    u=p+(n-1)*c2*H; v=1+h*(n-1)*c2
    b=h+g*v;B=H+g*u;z=u-(m-1)*c3*B;A=B+k*z
    assert B*v-b*u==1
    # Two independent chromatic derivatives by differentiation
    # of the ABCD matrix with the sensor at A.
    c4=-(z+1)/((m-1)*A)
    def variation(a,t):
        da=dt=F(0)
        for ni,l,nout,d,dn,dm in [(1,c1,n,n*h,F(0),q*(n-1)), (n,c2,1,g,q*(n-1),F(0)),
                  (1,c3,m,m*k,F(0),m-1),(m,c4,1,A,m-1,F(0))]:
            dt-=l*((dm-dn)*a+(nout-ni)*da)
            t-=l*(nout-ni)*a
            da+=d*(dt/nout-t*dm/(nout*nout))
            a+=d*t/nout
        return da
    Z=variation(F(1),F(0));U=variation(F(0),F(1))
    assert Z==q*(u*H-h*p*p/n)-B*(u+1)-k*z*(1+z/m)
    assert U==q*h*(u-p/n)-b*(u+1)-k*(1+b*z)*(1+z/m)/B
    P=(n-1)*(c1-c2)/n+(m-1)*(c3-c4)/m
    return (n,m,q,B,b,u,v,Z,U,P if not mode else A),(h,g,k,z,A,c1,c2,c3,c4)
def equation(arr,mode):
    n,m,q,B,b,u,v,Z,U,P=map(sp.Rational,arr)
    t=sp.symbols('t');g=sp.Poly(t,t,domain=sp.QQ)
    H=B-u*g;h=b-v*g
    X=q*(H*h*u-(H-1)**2/n)-h*(Z+B*(u+1))
    R=q*((H-1)*(g-b)/n-g*u*h)+h*(b*Z-B*U)
    W=R+X/m
    D=B*h*W+X*R;L=B*(u+1)*h*W+(u*R-X)*X
    return (m*B*((2-H-v)/n-P*h)*D+h*L if not mode else D-P*h*W),X,R,W
def unpack(arr,mode,g):
    n,m,q,B,b,u,v,Z,U,P=arr
    H=B-u*g;h=b-v*g;x=(H-1)/h
    X=q*(u*H-h*x*x/n)-Z-B*(u+1)
    R=q*(-g*u+x*(g-b)/n)+b*Z-B*U
    if not X and not R:
        z=-m
        A=P if mode else (1-m)/(m*(P-(2-H-v)/(n*h))-(u+m)/B)
        k=(A-B)/z
    else:
        z=X/R;k=R*R/(R+X/m);A=B+z*k
    return h,g,k,z,A,-x/(n-1),(1-v)/(1-n)/h,(u-z)/B/(m-1),-(z+1)/(m-1)/A
def run(tag='d5_precise',src='d5_gapbridgeB',limit='14'):
    start=time.monotonic()
    x,i,orig,keys=pools()
    rep=json.loads(Path('runs/'+src+'.json').read_text())
    records=[]
    for row in rep['arms']:
        mode=row['mode']
        idx=np.array(row['missed'],int)
        pp=params(target(x[idx],i[idx]),i[idx],mode)
        for j,rp in zip(idx,pp):
            Q,Y=inputs(x[j],i[j],mode)
            h,g,k,z,A=Y[:5]
            E,X,R,W=equation(Q,mode)
            assert E.eval(g)==0 and E.degree()<=5-mode
            assert R.eval(g)==sp.Rational(h*k*(1+z/Q[1]))
            assert X.eval(g)==z*R.eval(g)
            assert W.eval(g)==sp.Rational(h*k*(1+z/Q[1])**2)
            assert unpack(Q,mode,g)==Y
            # How close is the inverse problem with a binary64-rounded target?
            data=[]
            for txt,A0 in [('nearest',tuple(map(lambda t:F(float(t)),Q))),('native',tuple(map(rational,rp)))]:
                E0=equation(A0,mode)[0]
                roots=E0.intervals(eps=sp.Rational(1,10**40))
                H=[]
                for (a,b),mult in roots:
                    s=(F(a)+F(b))/2
                    if s < F(-1,10**9) or s>F(limit):continue
                    try:T=unpack(A0,mode,max(F(0),s))
                    except ZeroDivisionError:continue
                    err=max(abs(a-b)/(1+abs(b))for a,b in zip(T,Y))
                    H.append([float(err),float(s),int(mult)])
                data.append(dict(target=txt,roots=len(roots),distance=min(H) if H else None))
            a=dict(mode=int(mode),idx=int(j),origin=keys[orig[j,0]],row=int(orig[j,1]),order=E.degree(),
               h=float(h),gap=float(g),k=float(k),z=float(z),B=float(Q[3]),m=float(Q[1]),
               concentric=float(abs(1+z/Q[1])),R=float(R.eval(g)),W=float(W.eval(g)),
               exact=True,derivative=float(E.diff().eval(g)),rounded=data)
            print(mode,j,a['origin'],'g %.3g R %.3g W %.3g'%(g,a['R'],a['W']),[r['distance'] and '%.2g'%r['distance'][0] for r in data])
            records.append(a)
    out=dict(src=src,limit=float(limit),count=len(records),rows=records,elapsed=time.monotonic()-start)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

