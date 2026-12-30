"""Rational Laurent-polynomial tests for the signed height coordinates.
Only scalar divisions occur. No floating point identities used here."""
from flint import fmpq as Q,fmpq_poly as Poly
from pathlib import Path
import sys,json,random,time
class Laurent:
    __slots__=('p','s')
    def __init__(self,p,s=0):
        p=p if type(p)==Poly else Poly([p])
        if not p:
            self.p=p;self.s=0;return
        j=0
        while not p[j]:j+=1
        self.s=s+j;self.p=p.right_shift(j) if j else p
    def __neg__(self):return Laurent(-self.p,self.s)
    def __add__(self,q):
        if not isinstance(q,Laurent):q=Laurent(q)
        if not q.p:return self
        if not self.p:return q
        j=min(self.s,q.s)
        return Laurent(self.p.left_shift(self.s-j)+q.p.left_shift(q.s-j),j)
    __radd__=__add__
    def __sub__(self,q):return self+(-q)
    def __rsub__(self,q):return (-self)+q
    def __mul__(self,q):
        if isinstance(q,Laurent):return Laurent(self.p*q.p,self.s+q.s)
        return Laurent(self.p*q,self.s)
    __rmul__=__mul__
    def __truediv__(self,q):
        if isinstance(q,Laurent):
            assert q.p.degree()==0
            return Laurent(self.p/q.p[0],self.s-q.s)
        return Laurent(self.p/q,self.s)
    def __rtruediv__(self,q):return Laurent(q)/self
    def __pow__(self,n):
        if n<0:return (1/self)**(-n)
        return Laurent(self.p**n,self.s*n)
    def __eq__(self,q):return not (self-q).p
    def band(self):return [int(self.s),int(self.p.degree()+self.s)] if self.p else [0,0]
def fixed(n,m,H,T,W,K,A,N,M,var=0,default=Q(4,5)):
    lst=list(map(Laurent,[default,H,T,W,K,A]));lst[var]=Laurent(1,1)
    u,H,T,W,K,A=lst
    c1=(u-H)/((n-1)*T);c2=u*(u*(1+T)-H)/((n-1)*T*H)
    c3=u*((K-A)*u+W)/((m-1)*W*K);c4=-(K+u*A-W)/((m-1)*A*K)
    t=T/u;k=K/u;g=(W-H)/(u*u)
    phi1=(n-1)*(c1-c2+(n-1)*c1*c2*t)
    phi2=(m-1)*(c3-c4+(m-1)*c3*c4*k)
    assert phi1==-u and phi2==(W+A-K)*u/(A*W)
    def beam(n0,m0,primary):
        a,b,y,v=map(Laurent,[1,0,0,1])
        S,C,E,P=map(Laurent,[0,0,0,0])
        for j,(ni,no,c,l) in enumerate([(1,n0,c1,t*n/n0),(n0,1,c2,g),(1,m0,c3,k*m/m0),(m0,1,c4,0)]):
            phi=(no-ni)*c;d=y-phi*a;r=v-phi*b
            if primary:
                i=y+ni*c*a;w=v+ni*c*b
                weight=a*(y/(ni*ni)-d/(no*no))
                S+=weight*i*i;C+=weight*i*w;E+=weight*w*w;P+=phi/(ni*no)
            a+=l*d;b+=l*r;y=d;v=r
            assert a*v-b*y==1
            if primary:
                if j==0:assert a*u==H
                if j==1:assert a*u==W and y==u
                if j==2:assert a==A and y*K==A*u-W
                if j==3:assert y==-1 and b+A*v==1
        return S,C,E,P,a,-y,a+A*y,b+A*v
    geom=beam(n,m,True)
    row=beam(N,M,False)
    return geom[:4]+row[4:]
def run(tag='d5_coneExact',total='450'):
    names='S Q E Pet A P axial chief'.split()
    start=time.monotonic();rng=random.Random(1976623)
    cases=[];ranges={q:[0,0]for q in names}
    for k in range(int(total)):
        pos=lambda:Q(rng.randint(2,17),rng.randint(3,14))
        n,m=1+pos(),1+pos()
        R=[pos()*rng.choice([-1,1])for j in range(5)]
        if k%5==1:R[2]=R[0]  # air gap is zero
        if k%5==2:R[4]=R[3]  # rear momentum independent of u
        if k%5==3:R[3]=R[2]  # last slope proportional to u
        if k%5==4:R[1]=-1
        N=n+pos()/300;M=m-pos()/300
        a=fixed(n,m,*R,N,M)
        for key,p in zip(names,a):
            i,j=p.band();ranges[key][0]=min(i,ranges[key][0]);ranges[key][1]=max(j,ranges[key][1])
        if k<2:cases.append(dict(inputs=list(map(str,[n,m,*R,N,M])),terms=[v.band()for v in a]))
    print(ranges,flush=True)
    doc=dict(trials=int(total),seed=1976623,ranges=ranges,examples=cases,elapsed=time.monotonic()-start)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
