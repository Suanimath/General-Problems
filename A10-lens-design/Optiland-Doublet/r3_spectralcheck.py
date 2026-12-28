"""Exact integer enclosure of the chromatic cubature equations."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from math import lcm
from scipy.linalg import qr
import numpy as np
import json,sys
import r3_spectralrule as sp


def equations(code,degree,x):
    n,k,f,c=sp.layout(code)
    X=list(map(F,x));M=len(x)
    T,W,V=X[:n],X[n:2*n],X[2*n:]+[F(0)]*(n-k)
    R=[];J=[];L=[]
    for a,i,j,u in sp.laws(degree):
        h=i+2*j;s=i+j
        weights=[F(v)for v in u]
        g=[weights[r]*sp.COLOUR[a][v] for r,v in zip(f,c)]
        val=-sum(weights)*sum(sp.COLOUR[a])*sp.target(i,j)
        d=[F(0)]*M
        for m,(t,w,v,z)in enumerate(zip(T,W,V,g)):
            if not z:continue
            d[n+m]=z*t**s*v**j
            val+=d[n+m]*w
            if s:d[m]=z*w*s*t**(s-1)*v**j
            if j and m<k:d[2*n+m]=z*w*j*t**s*v**(j-1)
        R.append(val);J.append(d)
        L.append(h*(h+1)*sum(map(abs,g)))
    return J,R,L


def integers(m):
    D=lcm(*(v.denominator for row in m for v in row))
    return [[q.numerator*(D//q.denominator)for q in row]for row in m],D


def dot(p,q):return sum(x*y for x,y in zip(p,q))


def norm(A,P,r,L):
    X,a=integers(A);Y,b=integers(P);Cols=list(zip(*Y))
    R,c=integers([r]);H,d=integers([L])
    step=F(max(abs(dot(row,R[0]))for row in X),a*c)
    err=F(max(sum(abs((i==j)*a*b-dot(row,col))for j,col in enumerate(Cols))for i,row in enumerate(X)),a*b)
    lip=F(max(dot(list(map(abs,row)),H[0])for row in X),a*d)
    return step,err,lip


def direct(record,gamma=(2.,0.,-1.)):
    seq=sp.read(record);L=record['degree'];fs=[0.,.5,1.]
    gamma=np.array(gamma,dtype=float)
    errors=[];centroid=[]
    for a in range(3):
        for i in range(L-2*a+1):
            for j in range(L-2*a+1-i):
                ref=float(sp.target(i,j//2))if j%2==0 else 0.
                e=np.zeros(3)
                for n,colour in enumerate(seq):
                    for k,(s,p)in enumerate(zip(fs,colour)):
                        x,y,w=p.T
                        e[k]+=gamma[n]**a*s**j*(((x*x+y*y)**i*y**j)@w-ref)
                for h in range(L-2*a+1-i-j):
                    errors.append(abs(float(e@(np.array(fs)**(2*h))))/9.)
                if i+j<=(L-1)//2-2*a or (j and i+j<=(L+1)//2-2*a):
                    if j:e[1:]/=np.array(fs[1:])**j
                    centroid.append(float(max(abs(e)))/3.)
    for colour in seq:
        for table in colour:
            assert len(table) and min(table[:,2])>0 and np.max(np.sum(table[:,:2]**2,axis=1))<1.
            assert abs(sum(table[:,2])-1.)<2.e-13
    assert max(errors+centroid)<2.e-13
    return dict(total=len(errors),centroid=len(centroid),worst=max(errors),mean_error=max(centroid),
        profile=[list(map(len,col))for col in seq])


def check(start,gamma=(2.,0.,-1.)):
    code=start['code'];L=start['degree']
    n,k,f,c=sp.layout(code)
    x=np.array(start['x'])
    J=equations(code,L,x)[0]
    select=qr(np.array(J,float),pivoting=True,mode='economic')[2][:len(J)]
    assert len(select)==len(J)
    for _ in range(3):
        y,r,_=equations(code,L,x)
        x[select]-=np.linalg.solve(np.array(y,float)[:,select],np.array(r,float))
    J,r,l=equations(code,L,x)
    P=[[row[j]for j in select]for row in J]
    A=np.linalg.inv(np.array(P,float))
    step,err,lip=norm([list(map(F,t))for t in A],P,r,l)
    rad=F(1,10**13)
    e=err+rad*lip
    print(code,'step',float(step),'defect',float(err),'slope',float(e))
    assert e<1 and step+e*rad<rad
    X=list(map(F,x))
    assert min(X)>rad and max(X)<1-rad
    gap=min(abs(X[i]-X[j])for i in range(n)for j in range(i)if f[i]==f[j]and c[i]==c[j])
    assert gap>2*rad
    rec=dict(code=code,degree=L,points=n+k,x=x.tolist(),radius=str(rad),gap=str(gap),inverse=A.tolist(),
        free=select.tolist(),step=str(step),defect=str(err),lip=str(lip),slope=str(e))
    rec['checks']=direct(rec,gamma)
    print(n+k,rec['checks'])
    return rec


def run(label='r3spectrum',*tags):
    if not tags:tags=['r3spe5A','r3spe7A','r3spe9A']
    rec=dict(sources={},tests=[])
    for tag in tags:
        p=Path('runs/'+tag+'.json')
        a=json.loads(p.read_text())
        q=min(a['solutions'],key=lambda x:(x['points'],-x['margin']))
        t=check(q)
        rec['sources'][tag]=sha256(p.read_bytes()).hexdigest()
        rec['tests'].append(t)
    Path('runs/'+label+'.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

