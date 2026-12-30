"""Enumerate regular real cubic branches for the three exact anchor targets.

The original shape gives a rational root. Every other possible real root is
quadratic. Signs of physical constraints are computed by polynomial reduction
modulo the quadratic and exact rational comparisons, never from printed floats.
"""
from fractions import Fraction as F
from decimal import Decimal,localcontext
from pathlib import Path
import numpy as np,json,sys,hashlib
from d5gc_principal import direct,system,digest

class P:
    def __init__(self,v):
        if isinstance(v,P):self.c=v.c
        elif isinstance(v,(list,tuple,np.ndarray)):self.c=tuple(map(F,v))
        else:self.c=(F(v),)
    def __add__(self,w):
        v=P(w).c
        x=[F(0)]*max(len(self.c),len(v))
        for row in (self.c,v):
            for i,c in enumerate(row):x[i]+=c
        return P(x)
    __radd__=__add__
    def __neg__(self):return P([-x for x in self.c])
    def __sub__(self,v):return self+(-P(v))
    def __rsub__(self,v):return P(v)+(-self)
    def __mul__(self,v):
        b=P(v).c;c=[F(0)]*(len(self.c)+len(b)-1)
        for i,x in enumerate(self.c):
            for j,y in enumerate(b):c[i+j]+=x*y
        return P(c)
    __rmul__=__mul__
    def __call__(self,x):
        ans=F(0)
        for v in self.c[::-1]:ans=ans*x+v
        return ans
def sign(x):return int(x>0)-int(x<0)
def decimal(x):
    return Decimal(x.numerator)/Decimal(x.denominator)
class Root:
    def __init__(self,rational=None,abc=None,side=1):
        self.r=rational;self.abc=abc;self.side=side
        if abc is not None:
            a,b,c=abc;self.D=b*b-4*a*c
            assert self.D>=0 and a!=0
    def value(self,expr):
        if self.r is not None:return float(P(expr)(self.r))
        # Only for displaying coordinates and passing a witness to real rays.
        with localcontext()as ctx:
            ctx.prec=80
            a,b,c=self.abc
            x=(-decimal(b)+self.side*decimal(self.D).sqrt())/(2*decimal(a))
            y=Decimal(0)
            for v in P(expr).c[::-1]:y=y*x+decimal(v)
            return float(y)
    def test(self,expr):
        if self.r is not None:return sign(P(expr)(self.r))
        a,b,c=self.abc
        # Reduce the polynomial to u+v*x modulo a*x^2+b*x+c.
        u=v=F(0)
        for z in P(expr).c[::-1]:u,v=z-v*c/a,u-v*b/a
        A=2*a*u-b*v;B=v*self.side
        if self.D==0 or B==0:s=sign(A)
        elif A==0 or sign(A)==sign(B):s=sign(B)
        else:s=sign(A)*sign(A*A-B*B*self.D)
        return s*sign(a)

def study(key):
    source=Path('models/'+key+'.json')
    official=Path('models/'+key+'.report.json')
    z=json.loads(source.read_bytes(),parse_float=F)
    r=json.loads(official.read_bytes(),parse_float=F)
    X=np.array([list(map(F,z['z']))],dtype=object)
    L=np.array([[a['refractive_indices_FdC']for a in r['geometry']['elements']]],dtype=object)
    S,w,sh,M=direct(X,L)
    R=system(L,S)
    assert np.all(R['errors']==0)
    f=X[0,8]+100;p,q=S[0,:2]
    n,m=L[0,:,1]
    x=P([0,1]);y=P(R['k2'][0]);v=w[0,0]
    cubic=P(R['poly'][0])
    assert cubic(v)==0
    d,c,b,a=cubic.c
    b=b+a*v;c=c+b*v
    assert a and d+c*v==0
    disc=b*b-4*a*c
    rs=[Root(rational=v)]
    if disc>=0:
        rs.append(Root(abc=(a,b,c),side=-1))
        if disc>0:rs.append(Root(abc=(a,b,c),side=1))
    A,B,D,U,T,Gp=[P(R[k][0])for k in ('A','B','det','front','focal_den','gap')]
    t=n*(1-x)-1;u=m*(1-y)-1
    factors=dict(sigma1=x,sigma2=y,det=D,An=A,Bn=B,front=U,rear=T)
    for j in (0,2):
        factors['power1_'+str(j)]=1+x*((L[0,0,j]-n)/(n-1))
        factors['power2_'+str(j)]=1+y*((L[0,1,j]-m)/(m-1))
    # Physical observables N/D with real mm units.
    readings=dict(gap=(f*Gp,x*y*D),thickness1=(f*n*p*B*B,x*D*U),
             thickness2=(f*m*q*A*A,y*D*T),c1=(U,f*(n-1)*B),c2=(t*x*D,f*(1-n)*B),
             c3=(u*y*D,f*(m-1)*A),c4=(T,f*(1-m)*A))
    rows=[]
    for j,t0 in enumerate(rs):
        s=t0.test;assert s(cubic)==0
        tests={k:s(h)for k,h in factors.items()}
        row=dict(index=j,anchor=j==0,sigma1=t0.value(x),sigma2=t0.value(y),
                 sign_regular=tests,regular=bool(all(tests.values())))
        if not row['regular']:
            rows.append(row);continue
        chk={}
        for k,cut in [('gap',0),('thickness1',2),('thickness2',2),('c1',0)]:
            N,J=readings[k]
            chk[k]=s(N-cut*J)*s(J)
        for key0 in ('c1','c2'):
            N,J=readings[key0]
            chk['sphere_'+key0]=s(J*J-F(625,16)*N*N)
        passed=all(q>0 if k.startswith('sphere')else q>=0 for k,q in chk.items())
        row.update(checks=chk,necessary=bool(passed),
             display_mm={k:t0.value(a)/t0.value(b)for k,(a,b)in readings.items()})
        rows.append(row)
    assert rows[0]['regular'] and rows[0]['necessary']
    return dict(key=key,recipe=digest(source),report=digest(official),
              discriminant_sign=sign(disc),all_roots=len(rs),branches=rows)
def run(tag='d5gc_cubiccert'):
    rows=[]
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        row=study(key);rows.append(row)
        print(key,'discriminant',row['discriminant_sign'],[(r['sigma1'],r.get('necessary'),r.get('checks'))for r in row['branches']],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(rows=rows,script=digest(Path(__file__))),
         allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
