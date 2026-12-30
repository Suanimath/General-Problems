"""Exact conditional lower bounds for two independent thickness coordinates.

The optical rays used to measure the Gram matrix are not interval-certified.
The statement is about the exact Gram of frozen binary samples, a specified
anchor and two exact paraxial color-transfer changes. No Huygens, diffraction
or global nonlinear challenge bound is asserted.
"""
from d5gc_certificate import Poly,F,comb,recipe,spectral_solver,frame,focus,raymap,extract
from pathlib import Path
import heapq,hashlib,json,math,sys,time
from functools import lru_cache
import numpy as np
from d5gc_target import images,columns,gram

def dyadic(v):
    data=[float(k).as_integer_ratio()for k in v.ravel()]
    # Denominators are powers of two because input samples are binary64.
    D=max(j for i,j in data)
    a=np.array([i*(D//j)for i,j in data],dtype=object).reshape(v.shape)
    return a,D
def measured(key):
    x,v,p,w,ws,f=images(key,16,64)
    basis=columns(x,v,p,f)
    g0,c0=gram(basis,v,w)
    A,D=dyadic(basis)
    W,_=dyadic(w);s=sum(W)
    assert (W>=0).all()and s>0
    # Centroids, all contractions and the axial projection are rational.
    # W is exactly normalized within this calculation.
    C=np.full((6,6),F(0),dtype=object);G=C.copy();B=C.copy()
    for j in range(3):
        mu=[];M=[]
        for k in range(3):
            row=A[:,j,k].reshape(6,-1)
            mean=(A[:,j,k]@W)*F(1,s*D)
            cov=((row*np.tile(W,2))@row.T)*F(1,s*D*D)-mean@mean.T
            mu.append(mean);M.append(cov)
        c=sum(m@ m.T for m in mu)-sum(mu)@sum(mu).T*F(1,3)
        total=sum(M);b=total[:,5]
        axial=sum(np.outer(m[:,5],m[:,5])/m[5,5]for m in M)-np.outer(b,b)/b[5]
        C+=c+axial
        G+=total-axial
        # Alternative color norm, independent of *any* monochromatic
        # shift common to the three wavelength traces at each pupil node.
        common=A[:,j].sum(1).reshape(6,-1)
        raw=((common*np.tile(W,2))@common.T)*F(1,s*D*D)
        B+=total+sum(m@m.T for m in mu)-raw*F(1,3)
    scale=F(10**6,3)
    G*=scale;C*=scale;B*=scale
    err=max(np.max(abs(np.asarray(a,float)-b)/(1.+abs(b)))for a,b in ((G,g0),(C,c0)))
    assert err<1.e-7,err
    h=hashlib.sha256(basis.tobytes()+w.tobytes()).hexdigest()
    return G.tolist(),C.tolist(),B.tolist(),dict(basis_and_weights=h,reference_normalized_discrepancy=float(err))
def eliminate(H):
    d=H[-1][-1];assert d>0
    return [[v-i[-1]*j[-1]/d for v,j in zip(i[:-1],H[:-1])]for i in H[:-1]]
def profile(poly,H):
    total=Poly(0)
    for i,p in enumerate(poly):
        for j in range(i+1):
            total+=p*poly[j]*(H[i][j]*(1 if i==j else 2))
    return total
def closure(key):
    files=[Path('models/'+key+'.json'),Path('models/'+key+'.report.json')]
    z,r=[json.loads(a.read_bytes(),parse_float=F) for a in files]
    N,M=[e['refractive_indices_FdC']for e in r['geometry']['elements']]
    n,m=N[1],M[1];f=100+z['z'][8];a,b,c=[f*h/100 for h in z['z'][:3]]
    t,g,w=[10*h/f for h in z['z'][3:6]]
    A,_,Q,_=raymap(a,b,c,F(0),t,g,w,n,m)[0]
    c4=(Q+1)/((1-m)*A)
    K,x,y,mat,petz=extract((a,b,c,c4),t,g,w,n,m)
    Z=A+z['z'][6]/(10*f)
    if key=='r3fit90172':
        old=recipe()[0]
        assert all(F(v)==k for v,k in zip(old['pivots'],K))
        assert (F(old['X']),F(old['Y']),F(old['image']))==(x,y,Z)
    p,q,b,u,h=K
    assert p<0<q and b>1 and 0<u<1 and mat[2]==-1 and z['slot']==10
    # Necessary tangent-stop and center-thickness constraints only.
    low=F(2)/(f*n*b);v=F(2)/(f*m*u);hi=min((1-b)/(p*b),h-v)
    assert 0<low<x<hi and 0<v<y<h-x
    S=Poly({(1,0):1});T=Poly({(0,1):1})
    X=low+(hi-low)*S;Y=v+(h-X-v)*T
    origin=((x-low)/(hi-low),(y-v)/(h-x-v))
    xy=X*Y
    first=[];second=[]
    for k in (0,2):
        ax,la=spectral_solver(K,n,m,N[k],M[k],Z)
        def poly(tab):
            val=Poly(0);xp=Poly(1)
            for row in tab:
                yp=Poly(1)
                for a in row:
                    val+=xp*yp*a
                    yp*=Y
                xp*=X
            return val
        direct=focus(frame(K,x,y,n,m,N[k],M[k]),Z)
        first.append(poly(ax)-direct[0]*xy)
        second.append(poly(la)*X-direct[1]*xy)
        assert first[-1](*origin)==second[-1](*origin)==0
    # Independent check at an interior point, including both column signs.
    sample=(F(5,11),F(7,13))
    for q,k in enumerate([0,2]):
        a=frame(K,x,y,n,m,N[k],M[k])
        d=frame(K,X(*sample),Y(*sample),n,m,N[k],M[k])
        aa,bb=[i-j for i,j in zip(focus(d,Z),focus(a,Z))]
        assert first[q](*sample)==aa*xy(*sample)
        assert second[q](*sample)==bb*xy(*sample)
    data=dict(inputs={str(a):hashlib.sha256(a.read_bytes()).hexdigest()for a in files},
              x0=str(low),x1=str(hi),y0=str(v),sum_max=str(h),origin=[str(k)for k in origin],
              pivots=[str(k)for k in K],image=str(Z),EFL=str(f),initial_score=float(r['score']))
    return data,[xy,*first,*second],X,Y
def convert(poly,n,m):
    # Elevate both coefficient tables to the same tensor degree.
    return [[sum(v*F(comb(i,a),comb(n,a))*F(comb(j,b),comb(m,b))
       for (a,b),v in poly.a.items()if a<=i and b<=j)for j in range(m+1)]for i in range(n+1)]
def initial(A,B):
    n=max(i for p in (A,B)for i,j in p.a)
    m=max(j for p in (A,B)for i,j in p.a)
    U,V=convert(A,n,m),convert(B,n,m)
    scale=math.lcm(*(q.denominator for a in (U,V)for r in a for q in r))
    def integer(q):return q.numerator*(scale//q.denominator)
    def cast(z):return tuple(tuple(map(integer,row))for row in z)
    A=cast(U);B=cast(V)
    assert min(min(v)for v in B)>0
    return A,B
def transpose(A):return tuple(zip(*A))
def split1(A):
    """de Casteljau at 1/2. Integer tables acquire the same scale 2^n."""
    n=len(A)-1
    left=[];right=[]
    for h in range(n+1):
        left.append(tuple(x<<(n-h) for x in A[0]))
        right.append(tuple(x<<(n-h) for x in A[-1]))
        if h<n:A=tuple(tuple(x+y for x,y in zip(u,v))for u,v in zip(A,A[1:]))
    return tuple(left),tuple(reversed(right))
def split(A,j):
    if j:return [transpose(z)for z in split1(transpose(A))]
    return split1(A)
def corners(A,B,s,t):
    for i in (0,-1):
        for j in (0,-1):yield A[i][j],B[i][j],s[i],t[j]
def branch(A,B,places=5,quota=20000):
    X,Y=initial(A,B);digits=10**int(places);err=2
    top=None;best=None;queue=[];serial=0;depth=0;minimum=None
    def visit(U,V,s,t,level):
        nonlocal top,best,serial,depth,minimum
        serial+=1
        lower=min(a*digits//b for x,y in zip(U,V)for a,b in zip(x,y))
        for a,b,ss,tt in corners(U,V,s,t):
            value=-((-a*digits)//b)
            if top is None or value<top:top=value;best=(ss,tt)
        assert top is not None
        if lower>=top-err:return
        depth=max(depth,level)
        heapq.heappush(queue,(lower,serial,level,U,V,s,t))
    visit(X,Y,(F(0),F(1)),(F(0),F(1)),0)
    while queue and queue[0][0]<top-err and serial<quota:
        lower,_,level,U,V,s,t=heapq.heappop(queue)
        j=level%2
        l,r=(s,t)[j];m=(l+r)/2
        for k,(A1,B1) in enumerate(zip(split(U,j),split(V,j))):
            z=((l,m),(m,r))[k]
            visit(A1,B1,s if j else z,z if j else t,level+1)
    # Every discarded cell had floor >= its then-current top-err. Its
    # actual lower bound also beats the final (smaller) top-err.
    lower=min(top-err,queue[0][0])if queue else top-err
    witness=F(A(*best),B(*best))
    assert lower<=witness*digits<=top
    return dict(integer_lower=lower,integer_upper=top,scale=digits,lower=lower/digits,upper=top/digits,
       witness=[str(q)for q in best],witness_value=float(witness),
       degree=[len(X)-1,len(X[0])-1],leaves=(serial+1)//2,depth=depth,finished=bool(top-lower<=err))

def assert_psd(H):
    # Exact symmetric elimination. Permit singular pivots due to common
    # image shifts or a deliberately ignored channel.
    W=[row.copy() for row in H]
    n=len(H);pivots=[]
    for i in range(n):
        h=W[i][i]
        pivots.append(float(h))
        if h==0:
            if any(W[i][j]!=0 for j in range(i,n)):return False,pivots
            continue
        if h<0:return False,pivots
        for j in range(i+1,n):
            for k in range(i+1,n):
                W[j][k]-=W[i][j]*W[i][k]/h
    return True,pivots
def certify(key,places=5,stored=None):
    diag,P,X,Y=closure(key)
    if stored is None:
        g,c,b,details=measured(key)
    else:
        assert diag==stored['recipe']
        details=stored['details']
        g,c,b=([list(map(F,row))for row in stored[k]]for k in ['G','C','paired_colour'])
    w=[[x+y for x,y in zip(a,b)]for a,b in zip(g,c)]
    # Positive semidefiniteness of every projection checked exactly.
    ok,pivot=assert_psd(w);assert ok
    assert assert_psd(g)[0]and assert_psd(c)[0]and assert_psd(b)[0]
    assert assert_psd([[x-y for x,y in zip(i,j)]for i,j in zip(w,b)])[0]
    results={}
    for kind,M in [('total',w),('chromatic',c),('paired_colour',b)]:
        J=eliminate(M)
        numerator=profile(P,J);den=P[0]*P[0]
        minimum=branch(numerator,den,places)
        s,t=[F(q)for q in minimum['witness']]
        psd,chk=assert_psd(J)
        assert psd
        minimum.update(positive_semidefinite=bool(psd),pivots=chk,original=float(J[0][0]),
                      fixed_sensor_original=float(M[0][0]),
                      x=float(X(s,t)),y=float(Y(s,t)))
        results[kind]=minimum
        print(key,kind,minimum,flush=True)
    def pack(M):return [[str(v)for v in x]for x in M]
    return dict(key=key,recipe=diag,G=pack(g),C=pack(c),paired_colour=pack(b),
                total_pivots=pivot,minima=results,details=details)
def run(tag='d5gc_chrombound',places='5',restore='0'):
    start=time.process_time();q=[]
    file=Path('runs/'+tag+'.json')
    previous=json.loads(file.read_bytes())['rows'] if int(restore) else [None]*3
    for row,key in zip(previous,['r3fit90172','r3fit90103','d5_bestApex']):
        one=certify(key,int(places),row)
        if row is not None:assert one==row
        q.append(one)
    results=dict(rows=q,places=int(places),seconds=time.process_time()-start,
              script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not int(restore):file.write_text(json.dumps(results,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
