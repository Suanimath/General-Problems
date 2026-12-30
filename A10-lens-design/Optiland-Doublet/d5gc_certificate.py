"""Exact positivity and root-count checks for the fixed-power BPH5
F-C transfer homotopy. The decimal recipe, spectral indices and two
target increments are treated as specified rationals. No interval
conclusion is inferred from the separately evaluated full-aperture scores.
"""
from fractions import Fraction as F
from pathlib import Path
from math import comb
import hashlib,json,sys
from d5gc_chart import raymap,extract,frame,focus,spectral_solver

class Poly:
    # variables (Y, s) with s in [0,1]
    def __init__(self,x):
        if isinstance(x,Poly):self.a=x.a
        elif isinstance(x,dict):self.a={k:F(v)for k,v in x.items()if v}
        else:self.a={(0,0):F(x)}if x else {}
    def __add__(self,x):
        a=self.a.copy()
        for k,v in Poly(x).a.items():a[k]=a.get(k,F(0))+v
        return Poly(a)
    __radd__=__add__
    def __neg__(self):return Poly({k:-v for k,v in self.a.items()})
    def __sub__(self,x):return self+(-Poly(x))
    def __rsub__(self,x):return Poly(x)+(-self)
    def __mul__(self,x):
        out={}
        for (i,j),a in self.a.items():
            for (l,m),b in Poly(x).a.items():
                k=i+l,j+m
                out[k]=out.get(k,F(0))+a*b
        return Poly(out)
    __rmul__=__mul__
    def partial(self,k):
        return Poly({(i-(k==0),j-(k==1)):a*[i,j][k]for (i,j),a in self.a.items()if [i,j][k]})
    def __call__(self,y,s):
        return sum(a*y**i*s**j for (i,j),a in self.a.items())
    def bernstein(self,l,r):
        # Power coefficients after Y=l+(r-l)t. The second variable already
        # uses the unit interval. Convert both axes to tensor Bernstein form.
        n=max(i for i,j in self.a);m=max(j for i,j in self.a)
        z={}
        for (i,j),v in self.a.items():
            for d in range(i+1):
                z[d,j]=z.get((d,j),F(0))+v*comb(i,d)*l**(i-d)*(r-l)**d
        return [[sum(v*F(comb(i,a),comb(n,a))*F(comb(j,b),comb(m,b))
            for (a,b),v in z.items()if a<=i and b<=j)for j in range(m+1)]for i in range(n+1)]
    def sign(self,l,r,depth=0):
        b=self.bernstein(l,r);v=[q for row in b for q in row]
        if min(v)>0:return 1,1
        if max(v)<0:return -1,1
        if depth>=16 or l==r:return 0,1
        m=(l+r)/2
        a,n=self.sign(l,m,depth+1)
        if not a:return 0,n
        c,k=self.sign(m,r,depth+1)
        return (a if c==a else 0),n+k
Y=Poly({(1,0):F(1)});S=Poly({(0,1):F(1)})
def recipe():
    key='r3fit90172'
    paths=[Path('models/'+key+'.json'),Path('models/'+key+'.report.json'),Path('runs/d5gc_target.json')]
    m,r,u=[json.loads(p.read_text(),parse_float=F)for p in paths]
    assert m['ids']==['OHARA:BPH5','CDGM:D-ZPK1A-25']and m['slot']==10
    q=[v for v in u if v['key']==key][0]
    d1,d2=q['target']['1.0']['FC']
    N,M=[el['refractive_indices_FdC']for el in r['geometry']['elements']]
    n,v=N[1],M[1];z=m['z'];f=F(100)+z[8]
    c,d,g=[h*f/100 for h in z[:3]];t,k,o=[10*h/f for h in z[3:6]]
    A,_,Q,_=raymap(c,d,g,F(0),t,k,o,n,v)[0]
    h=(Q+1)/((1-v)*A)
    K,x,y,mat,petz=extract((c,d,g,h),t,k,o,n,v)
    assert mat[2]==-1 and K[2]>0 and K[3]>0
    Z=A+z[6]/10/f
    V=[focus(frame(K,x,y,n,v,N[j],M[j]),Z)for j in (0,2)]
    q1,q2=[a-b for a,b in zip(*V)]
    U=[spectral_solver(K,n,v,N[j],M[j],Z)for j in (0,2)]
    def weights(i,j):
        return Poly({(k,0):a-b for k,(a,b)in enumerate(zip(*[z[i][j]for z in U]))})
    a,b,c1=[weights(0,j)for j in range(3)]
    d,e=[weights(1,j)for j in range(2)]
    b=b-Y*(S*d1+q1);d=d-Y*(S*d2+q2)
    R=a*e*e-b*d*e+c1*d*d
    assert R(y,F(0))==0 and d(y,0)+x*e(y,0)==0
    z=dict(inputs={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in paths},
           q=[str(v)for v in (d1,d2)],pivots=[str(v)for v in K],image=str(Z),X=str(x),Y=str(y),f=str(f))
    return z,R,d,e
def proof(tag='d5gc_certificate'):
    diag,R,D,E=recipe();H=F(diag['pivots'][4])
    assert F(106,100)<H<F(1061,1000)
    bands=[(F(546,1000),F(552,1000)),(F(815,1000),F(816,1000))]
    boundary=[F(0),*bands[0],*bands[1],H]
    rows=[]
    def prove(name,Q,l,r):
        s,k=Q.sign(l,r)
        print(name,float(l),float(r),s,k,flush=True)
        assert s,('undecided',name,l,r)
        rows.append(dict(test=name,left=str(l),right=str(r),sign=s,leaves=k))
        return s
    for i in [0,2,4]:prove('R outside',R,boundary[i],boundary[i+1])
    for j,(l,r)in enumerate(bands):
        assert prove('R left',R,l,l)*prove('R right',R,r,r)==-1
        ry=prove('dR/dY',R.partial(0),l,r)
        es=prove('E nonzero',E,l,r)
        # X=-D/E. The larger-X root violates the physical gap.
        if j==0:
            assert prove('X>.530',D+E*F(53,100),l,r)==-es
            assert F(53,100)+l>H
        else:
            assert prove('X>.234',D+E*F(234,1000),l,r)==-es
            assert prove('X<.237',D+E*F(237,1000),l,r)==es
            assert F(237,1000)+r<H
            Rs=R.partial(1);Ry=R.partial(0)
            xp=(D.partial(0)*E-D*E.partial(0))*Rs-D.partial(1)*E*Ry
            gp=E*E*Rs-xp
            assert -prove('Y decreasing',Rs,l,r)*ry<0
            assert prove('X increasing',xp,l,r)*ry>0
            assert prove('gap decreasing',gp,l,r)*ry<0
    diag.update(method='Exact rational tensor Bernstein signs on Y × s, s in [0,1].',
       degree=[max(i for i,j in R.a),max(j for i,j in R.a)],
       regular_real_roots_in_triangle=1,positive_Y_roots_in_interval=2,bands=[[str(u),str(v)]for u,v in bands],tests=rows)
    Path('runs/'+tag+'.json').write_text(json.dumps(diag,indent=2)+'\n')
def rays(tag='d5gc_certRays'):
    from d5gc_bph import target_rec,KEY,physical,trace,np
    meta,R,D,E=recipe();t=target_rec(KEY)
    rows=[]
    for j in range(21):
        s=F(j,20)
        l=F(815,1000);r=F(816,1000)
        left=R(l,s)>0
        for _ in range(66):
            m=(l+r)/2
            if (R(m,s)>0)==left:l=m
            else:r=m
        y=(l+r)/2;x=-D(y,s)/E(y,s)
        K=tuple(np.array([float(F(a))])for a in meta['pivots'])
        z,fc,A,c4=physical(K,np.array([float(x)]),np.array([float(y)]),t['L'][None],t['f'])
        z[0,6:8]=t['x'][6:8]
        a,g,b=trace(z[0],t['i'],10,16,64,fixed=True,full=True)
        c,k,v=trace(z[0],t['i'],10,16,64,full=True)
        u,h,e=trace(z[0],t['i'],10,32,128,full=True)
        rows.append(dict(s=float(s),X=float(x),Y=float(y),gap_mm=z[0,4]*10.,fixed=a@a,
            focus=c@c,dense=u@u,slack=min(k),slack_fixed=min(g),slack_dense=min(h),fc=b[10]))
    print('real-ray samples',min(row['focus']for row in rows),max(row['focus']for row in rows),
          min(row['slack']for row in rows),flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(rows,indent=2)+'\n')
def run():
    proof();rays()
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
