"""Rational contraction tests for cubature across fields, independent of search basis."""
from r3_fieldrule import *
from hashlib import sha256
from scipy.linalg import qr


def equations(layout,deg,xc):
    # Only raw monomials, no orthogonal-polynomial algebra.
    n,k,f=combined(layout)
    x=list(map(F,xc))
    t,m,v=x[:n],x[n:2*n],x[2*n:]+[F(0)]*(n-k)
    J=[];R=[];L=[]
    for i,j,weights in combinations(deg):
        u=list(map(F,weights));s=i+j;h=i+2*j
        r=-sum(u)*target(i,j)
        d=[F(0)]*len(x)
        for a in range(n):
            g=u[f[a]];z=t[a];w=m[a];b=v[a]
            c=g*z**s*b**j
            r+=w*c
            d[n+a]=c
            if s:d[a]=w*g*s*z**(s-1)*b**j
            if j and a<k:d[2*n+a]=w*g*j*z**s*b**(j-1)
        J.append(d);R.append(r)
        L.append(h*(h+1)*sum(u[q]for q in f))
    return J,R,L


def check(start):
    layout=start['layout'];degree=start['degree']
    n,k,field=combined(layout)
    x=np.array(start['x'])
    j0=equations(layout,degree,x)[0]
    select=qr(np.array(j0,float),pivoting=True,mode='economic')[2][:len(j0)]
    ix=list(map(int,select))
    assert len(ix)==len(j0) and len(set(ix))==len(ix)
    for _ in range(3):
        J,r,L=equations(layout,degree,x)
        x[select]-=np.linalg.solve(np.array(J,float)[:,select],np.array(r,float))
    J,r,L=equations(layout,degree,x)
    P=[[y[i]for i in ix]for y in J]
    a=np.linalg.inv(np.array(P,float))
    A=[list(map(F,row))for row in a]
    b=max(abs(sum(c*z for c,z in zip(row,r)))for row in A)
    err=max(sum(abs(F(i==j)-sum(u*v for u,v in zip(row,col)))for j,col in enumerate(zip(*P)))
            for i,row in enumerate(A))
    lip=max(sum(abs(u)*v for u,v in zip(row,L))for row in A)
    rad=F(1,10**12)
    slope=err+lip*rad
    mf=list(map(F,x))
    assert min(mf)>rad and max(mf)<1-rad
    sep=min(abs(mf[i]-mf[j])for i in range(n)for j in range(i)if field[i]==field[j])
    assert sep>2*rad
    print(degree,n+k,'step',float(b),'slope',float(slope),'spacing',float(sep))
    assert err<1 and slope<1 and b+slope*rad<rad
    item=dict(degree=degree,layout=layout,points=n+k,x=x.tolist(),min_spacing=str(sep),free=ix,
            inverse=a.tolist(),step=str(b),linear=str(err),lip=str(lip),radius=str(rad),slope=str(slope))
    item['direct']=direct(unfold(rows_of(item)),degree)
    return item


def direct(A,L):
    # Verify every raw moment of the three-variable space, including odd y,
    # and the single-field moments needed to subtract the colour centroid.
    errors=[]
    u=[0.,.25,1.]
    for i in range(L+1):
        for j in range(L+1-i):
            exact=0. if j%2 else float(target(i,j//2))
            for h in range(L+1-i-j):
                err=0.
                for a,coeff in zip(A,u):
                    x,y,w=a.T;t=x*x+y*y
                    err+=coeff**(h+.5*j)*((t**i*y**j)@w-exact)
                errors.append(abs(float(err))/3.)
            if i+j<=(L-1)//2:
                for x,y,w in (a.T for a in A[1:]):
                    errors.append(abs(float(((x*x+y*y)**i*y**j)@w-exact)))
    # First y moment of q A has an extra y; A depends on t, s y, s^2.
    for a in A[1:]:
        x,y,w=a.T;t=x*x+y*y
        for i in range((L+1)//2):
            for j in range((L+1)//2-i):
                ref=float(target(i,(j+1)//2)) if j%2 else 0.
                errors.append(abs(float((t**i*y**(j+1))@w-ref)))
    assert max(errors)<2.e-14
    return dict(count=len(errors),max_error=max(errors),rays=3*sum(map(len,A)))


def run(tag='r3interfield',f5='r3link5b',f7='r3link7c'):
    result=dict(cubic=test3(),cubic_check=direct(get(3),3),tests=[],inputs={})
    for label in (f5,f7):
        path=Path('runs/'+label+'.json')
        a=json.loads(path.read_text())['winners']
        choice=min(a,key=lambda q:(q['points'],-q['margin']))
        result['inputs'][label]=sha256(path.read_bytes()).hexdigest()
        result['tests'].append(check(choice))
    path=Path('runs/'+tag+'.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

