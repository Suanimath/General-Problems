"""Exact check and resultant factorisations of the joint two-colour
pullback. The polynomial variable is z, the vector index is sigma.
"""
from d5_precisering import frac,Poly,Q,parameters_q,direct
import sys,json,time,random
from pathlib import Path
def lift(x,u,n,m,target,N,M,ref,j):
    (U0,U1,r0,r1,p0,p1,d0,d1,d2),(c0,c1)=parameters_q(x,u,n,target)
    z=Poly([0,1]);b=m+z;a=m*u-z
    i=1/(m*m*(m-1)**2)
    A=i*(m*m*u-z)*(u-z);H=i*(m*m+z)
    Ta=a*A+b*H*(1+z)
    T=Ta+r0;v=r1*z;W=m*u*Ta+z*r0
    hb=H*b;k0=T+(m-1)*(1+u)*hb
    q0=U0-m*Ta-z*c0;q1=U1-z*c1
    ai=(N-1)/(n-1);r=(M-1)/(m-1);k=(m-M)/((m-1)*M)
    h0,h1=[(1,x*(N-n)/(N*(n-1))),(0,n/N)][j]
    p0=[u*ai,Q(1)][j];p1=(u-x)*ai*h1
    iq=[W*h0+q0*p0,W*h1+v*h0+q0*p1+q1*p0,v*h1+q1*p1]
    jq=[U0*p0,U1*p0+U0*p1,U1*p1]
    E=[p0-u*h0-ref,p1-u*h1+x*ref]
    D=(1+u)*hb-r*T
    coeff=[Poly([])for t in range(4)]
    for idx in range(3):
        coeff[idx]+=k*(D*iq[idx]+k0*jq[idx])
        coeff[idx+1]+=k*r1*(jq[idx]-r*iq[idx])
    for idx in range(2):
        coeff[idx]+=W*hb*E[idx]
        coeff[idx+1]+=v*hb*E[idx]
    return coeff,[W*hb,(v-x*W)*hb,-x*v*hb],U1*W-U0*v
def det(F,G):
    def s(i,j):return F[i]*G[j]-F[j]*G[i]
    a,b,c,d,e,f=s(1,0),s(2,0),s(3,0),s(3,0)+s(2,1),s(3,1),s(3,2)
    return a*d*f+2*b*c*e-a*e*e-d*c*c-f*b*b
def val(P,z,v):
    return sum((p(z)*(v**j) for j,p in enumerate(P)),Q(0))
def sub(a,b):return [x-y for x,y in zip(a,b)]
def series(total):
    rng=random.Random(10923);answers=[];count=0
    while count<total:
        x,u=[Q(rng.randint(-12,15),13) for a in range(2)]
        if x*u*(u-x)==0:continue
        n,m=[1+Q(rng.randint(4,8),12)for a in range(2)]
        g=[Q(rng.randint(-11,12),13)for j in range(4)]
        if not g[0]:continue
        z,v=[Q(rng.randint(-14,14),17)for j in range(2)]
        if (1-x*v)==0:continue
        a=(n*u-x)/(n-1);b=m+z;d=m*u-z
        par,chi=parameters_q(x,u,n,g)
        U=par[0]+par[1]*v;r=par[2]+par[3]*v
        H=(m*m+z)/(m*m*(m-1)**2);D=(m*m*u-z)/(m*m*(m-1)**2)
        base=d*D*(u-z)+H*b*(1+z);W=m*u*base+z*r
        eta=1-x*v
        if not H*U*W*b:continue
        t=v/eta;gap=(U-m*base-z*(chi[0]+v*chi[1]))/(eta*W)
        rear=U*(base+r+(m-1)*(1+u)*H*b)/(eta*W*H*b*b)
        B=1/eta+u*gap;A=B+rear*z
        if not A:continue
        cs=[-x/(n-1),(u-x)*eta/(n-1),eta*W/(U*(m-1)),-(1+z)/(A*(m-1))]
        l=[]
        for dn,dm in [(Q(3,400),Q(1,230)),(Q(-1,300),Q(-1,515))]:
            N=n+dn;M=m+dm
            for j in range(2):
                ref=Q(rng.randint(-9,9),1000)+j
                coeff,den,Ws=lift(x,u,n,m,g,N,M,ref,j)
                y,h=Q(1-j),Q(j)
                for k,(ni,no,s) in enumerate([(1,N,t*n/N),(N,1,gap),(1,M,rear*m/M),(M,1,A)]):
                    h-=(no-ni)*cs[k]*y;y+=s*h
                assert val(coeff,z,v)==(y-ref)*val(den,z,v)
                l.append(coeff)
        if count<8:
            zero=Poly([0,1])
            f,c=sub(l[0],l[2]),sub(l[1],l[3])
            data=[]
            for mode,R in [('joint',det(f,c)),('blue',det(l[0],l[1])),('focus',det(l[0],l[2])),('chief',det(l[1],l[3]))]:
                if not R:raise RuntimeError('singular')
                _,factors=R.factor()
                rep=dict(kind=mode,degree=int(R.degree()),factors=[[int(p.degree()),k,str(p)if p.degree()<4 else None]for p,k in factors],
                   wsp=bool(not divmod(R,Ws)[1]),hb=bool(not divmod(R,(zero+m)*(zero+m*m))[1]))
                data.append(rep)
            answers.append(dict(params=list(map(str,[x,u,n,m,*g])),star=str(Ws),data=data))
            if count==0:print(answers[0],flush=True)
        count+=1
    return answers
def run(tag='d5_specProof',N='700'):
    t=time.monotonic();ans=series(int(N))
    report=dict(count=int(N),seed=10923,rational_columns=int(N)*4,examples=ans,elapsed=time.monotonic()-t)
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
    print(report['rational_columns'],report['elapsed'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
