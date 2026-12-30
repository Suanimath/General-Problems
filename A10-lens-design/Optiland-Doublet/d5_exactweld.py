"""Pure rational algebra tests. Simultaneously vary material, reduced
lengths and the d-line direction after the third refracting surface.
Validate the support of the two thickness curves including z=0.
"""
from fractions import Fraction as Q
from pathlib import Path
import sys,random,json,time,math
def op(A,B,w=1):return [u+w*v for u,v in zip(A,B)]
def scale(a,w):return [w*u for u in a]
def signal(M,h,k,n,m,z,tilt=Q(0)):
    B,b,u,v,f=M
    c2=(v-1)/((n-1)*h);c1=(c2-u/(n-1))/v
    c3=(u-z)/((m-1)*B)
    A=B+z*k
    c4=-(z+1/f)/((m-1)*A)
    D=(h,(b-h)/v,k,A*f)
    r=[1,n,1,m,1]
    a,l,w,j=Q(1),-tilt,Q(0),Q(1)
    total=[Q(0)]*4;U=[Q(0)]*2;V=[Q(0)]*2
    powers=Q(0)
    for t,(c,th) in enumerate(zip([c1,c2,c3,c4],D)):
        if t==2:assert (a,l,w,j)==(B,b-tilt*B,u,v-tilt*u)
        x,y=map(Q,r[t:t+2]);q=c*(y-x);K=w+x*c*a;H=j+x*c*l
        w-=q*a;j-=q*l
        assert a*j-l*w==1 and a*H-l*K==1
        if t==2:assert w==z
        if t==3:assert a==A and w==-1/f
        D2=x*y*c*c;T=q/(x*y)
        powers+=T
        Z=[2*a*a*K*K-D2*a**4,a*l*K*K+a*a*K*H-D2*a**3*l,
           a*a*H*H+l*l*K*K-D2*a*a*l*l,4*a*l*K*H-2*D2*a*a*l*l]
        total=op(op(total,Z,T),[w**4,w**3*j,w*w*j*j,2*w*w*j*j],th/(y*y))
        for h0 in range(2):
            ent=(1 if t+1==2*h0+1 else 0)
            dn=ent-(1 if t==2*h0+1 else 0)
            U[h0]+=f*(-c*dn*a*a+w*w*ent*th/y)
            V[h0]+=f*(-c*dn*a*l+w*j*ent*th/y)
        a+=th*w;l+=th*j
    assert a==0 and l==f
    S,C,D,E=scale(total,-f/2)
    assert D-E/2==-f*powers/2
    return [S,C,D+E/2,E]+U+V
def interpolate(X,Y,t):
    r=[Q(0)]*len(Y[0])
    for x,y in zip(X,Y):
        r=op(r,y,math.prod((t-k)/(x-k)for k in X if k!=x))
    return r
def test(tag='d5_exactweld',count='120'):
    rng=random.Random(191982)
    tic=time.monotonic()
    grades=[Q(1,2),Q(3,4),Q(1),Q(5,4),Q(3,2)]
    def glass():return Q(rng.randint(130,202),100)
    wins=0;z0=0;neg=0
    while wins<int(count):
        B=Q(rng.randint(6,14),10)
        u=Q(rng.randint(-20,22),1000)
        b=Q(rng.randint(1,130))
        v=(1+b*u)/B
        if not v:continue
        f=Q(rng.randint(990,1010),10)
        M=(B,b,u,v,f)
        z=Q(rng.randint(-12,15),1000)if wins%5 else Q(0)
        z2=Q(rng.randint(-15,20),1000)
        n,m,n2,m2=[glass()for j in range(4)]
        h0=Q(rng.randint(8,120));k0=Q(rng.randint(4,36))
        H=h0*Q(14,13);K=k0*Q(8,11)
        if any(not(B+z*t)for t in [K]+[k0*u for u in grades])or not (B+z2*K):continue
        tilt=Q(rng.randint(-60,180)) if wins%3 else Q(0)
        def F(h,k,n=n,m=m,z=z):
            return signal(M,h,k,n,m,z,tilt)
        base=F(h0,k0)
        assert op(F(H,K,n2,m2,z2),base)==op(F(h0,K,n,m2,z2),F(H,k0,n2))
        ts=[h0*x for x in grades]
        ys=[scale(F(t,k0),t**3)for t in ts]
        assert interpolate(ts,ys,H)==scale(F(H,k0),H**3)
        ts=[k0*x for x in grades[:3]]
        ys=[scale(F(h0,t),B+z*t)for t in ts]
        assert interpolate(ts,ys,K)==scale(F(h0,K),B+z*K)
        noref=signal(M,h0,k0,n,m,z)
        S,C,D,E,U,W,V,G=noref
        assert base==[S,C-tilt*S,D-4*tilt*C+2*tilt**2*S,E-4*tilt*C+2*tilt**2*S,U,W,V-tilt*U,G-tilt*W]
        neg+=v<0;z0+=z==0;wins+=1
    val=dict(seed=191982,exact_trials=wins,negative_v=neg,z_zero=z0,arithmetic='fractions.Fraction',
             tests=['frame','Petzval','stop shear','additivity','front degree','rear degree'],elapsed=time.monotonic()-tic)
    print(val,flush=True);Path('runs/'+tag+'.json').write_text(json.dumps(val,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

