"""Exact algebra cross-check using independent forward refraction
and propagation at fixed physical curvature and physical thickness.
No floating-point calculations enter any reconstruction identity.
"""
from fractions import Fraction as Q
import random,itertools,json,sys,time
from pathlib import Path
def gauss(A,B):
    t=[list(x)+list(y)for x,y in zip(A,B)]
    n=len(t)
    for i in range(n):
        pivot=next((j for j in range(i,n)if t[j][i]),None)
        if pivot is None:raise ZeroDivisionError('singular')
        t[i],t[pivot]=t[pivot],t[i]
        r=t[i][i]
        t[i]=[x/r for x in t[i]]
        for j in range(n):
            if j!=i:t[j]=[a-t[j][i]*b for a,b in zip(t[j],t[i])]
    return [row[n:]for row in t]
def forward(s,las):
    p,C,y,T,g,t=s
    f,n,c=las[0];F,m,E=las[1]
    tau=[T,g,t]
    def row(N,M,c4=None,A=None):
        H=[Q(1),Q(0)];P=[Q(0),Q(1)]
        for j,(v,w) in enumerate([(1,N),(N,1),(1,M),(M,1)]):
            if j==3 and A is None:return H[0],P[0]
            curve=[p,C,y,c4][j]
            P=[q-(w-v)*curve*a for a,q in zip(H,P)]
            d=A if j==3 else tau[j]
            H=[a+d*q/w for a,q in zip(H,P)]
        return H,P
    A,z=row(n,m)
    c4=(1+z)/((1-m)*A)
    result=[row(N,M,c4,A)for N,M in zip(*las)]
    assert result[1][0]==[0,1]and result[1][1][0]==-1
    return [r for r,v in result],(z,A,c4)
def twice(s,las,obs):
    p,C,y,T,g,t=s
    la=y/C;G=g*C
    m=las[1][1]
    Z=[];K=[];V=[];W=[]
    for (N,M),(O,I)in zip(zip(*las),obs):
        a=1+G*(N-1);e=N-1-la*(M-1)*a
        q=(M-1)/(m-1);d=(M-m)/(M*(m-1))
        Z.append([-q*a,e,-d*e]);K.append([O+(q-1)*a,(N-1)*I])
    u,b,l=gauss(Z,K)
    for (N,M),(O,I) in zip(zip(*las),obs):
        d=1-la*G*(M-1);q=(M-1)/(m-1);k=(M-m)/(M*(m-1))
        V.append([I,-O/N,-(N-1)*I/N])
        W.append([G*(1-q-q*u[0])+d*(b[0]-k*l[0]),-G*q*u[1]+d*(b[1]-k*l[1])])
    r,h,w=gauss(V,W)
    def reconstruct(j):
        pair=lambda x:x[0]+j*x[1]
        z,C1,T1=map(pair,[u,r,h])
        assert z!= -m and pair(w)==j*T1
        return (j,C1,la*C1,T1/C1,G/C1,pair(l)*m/((m+z)*C1))
    assert reconstruct(p)==s
    if not h[1]:return None
    # Known root, no numerical extraction of the discriminant.
    other=(w[1]-h[0])/h[1]-p
    new=reconstruct(other)
    assert forward(new,las)[0]==obs
    return new
def reduced(s,las,obs,key):
    p,C,y,T,g,t=s;z,A,c4=key
    la=y/C;R=p/C;H=T*C;G=g*C
    m=las[1][1]
    slopes=[]
    for N,M in zip(*las):
        a=1+G*(N-1);e=N-1-la*(M-1)*a
        b=G+a*H/N;v=1-la*G*(M-1)+e*H/N
        slopes.append((a-b*(N-1)*R,e-v*(N-1)*R,b,v))
    B,Z,_,_=slopes[1];W=C*(m+z)*t/m
    assert z==C*Z and B==A-t*z/m
    O=[];I=[]
    for j,(M,(a,e,b,v))in enumerate(zip(las[1],slopes)):
        q=(M-1)/(m-1);d=(M-m)/(M*(m-1))
        O.append([(1-q)*a,B*e-q*Z*a,-d*e])
        I.append([(1-q)*b,B*v-q*Z*b,-d*v])
        assert O[j][0]+O[j][1]*C+O[j][2]*W==obs[j][0]
        assert I[j][0]+I[j][1]*C+I[j][2]*W==C*obs[j][1]
    a,b=[[p-q for p,q in zip(f[0],f[2])]for f in [O,I]]
    a[0]-=obs[0][0]-obs[2][0];b[1]-=obs[0][1]-obs[2][1]
    assert gauss([a[1:],b[1:]],[[-a[0]],[-b[0]]])==[[C],[W]]
def run(tag='d5_airrational',num='1600',seed='760'):
    t=time.monotonic();r=random.Random(int(seed))
    stats=dict(cases=0,ordinary=0,double=0,distinct=0,linear=0,zero_first=0,zero_gap=0,tied=0,
               singular_air=0,singular_linear=0)
    for j in range(int(num)):
        def glass():
            n=Q(r.randint(1410,2080),1000)
            return (n+Q(r.randint(52,222),10000),n,n-Q(r.randint(18,95),10000))
        las=[glass(),glass()]
        p,C,y=[Q(r.randint(-90,90),10)for i in range(3)]
        if j%7==0:p=Q(0)
        if not C:C=Q(2)
        if j%6==0:y=C
        t1,g,t2=[Q(r.randint(2,170),100)for i in range(3)]
        if j%4==0:g=Q(0)
        s=(p,C,y,t1,g,t2)
        obs,key=forward(s,las)
        stats['cases']+=1;stats['zero_first']+=int(not p);stats['zero_gap']+=int(not g);stats['tied']+=int(y==C)
        try:
            other=twice(s,las,obs)
            stats['ordinary']+=1
            if other:
                stats['double']+=1
                if other!=s:stats['distinct']+=1
        except ZeroDivisionError:stats['singular_air']+=1
        try:
            reduced(s,las,obs,key);stats['linear']+=1
        except ZeroDivisionError:stats['singular_linear']+=1
    assert min(stats['linear'],stats['ordinary'])>.9*stats['cases']
    print(stats,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(seed=int(seed),counts=stats,wall=time.monotonic()-t),indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
