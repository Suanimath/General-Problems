"""Reconstruct principal coordinate candidates without dividing by Delta.

The two power rows can become exactly dependent. The specified focus contrast
fixes y*b2 directly, before any division by the power-system determinant.
"""
from fractions import Fraction as F
from pathlib import Path
import sys,json
import numpy as np
from d5gc_principal import direct,poly,inverse

def material(n,V,P):
    return [n+(n-1)*(1-P)/V,n,n-(n-1)*P/V]
def slopes(L,S,x,y,quad=True):
    p,q=S[:,:2].T;n,m=L[:,:,1].T
    h=(p+q-1)/(p*q)
    def line(j,phi):
        a,b=L[:,:,j].T
        d=(a-n)/(n-1);e=(b-m)/(m-1)
        v=n*(1+d)/a;w=m*(1+e)/b
        U=1+x*d;W=1+y*e
        l=(1-p*v*U/phi)/(q*w)
        R=h*U*W-U/(q*w)-W/(p*v)+phi/(p*q*v*w)
        return d*W,e*U,R,l,W,e
    z=2 if quad else 3
    c1,e1,r1,l1,w1,u1=line(0,S[:,z])
    c2,e2,r2,l2,w2,u2=line(2,S[:,z+1])
    det=c1*e2-c2*e1
    if quad:
        base=(1-p)/q
        delta=(w1*(base+S[:,4])-l1)/u1
    else:
        delta=(l1*w2-l2*w1-S[:,5]*w1*w2)/(u2-u1)
    return delta,det,(c1,e1,r1),(c2,e2,r2)

def recover(L,S,f,x,y,quad=True):
    p,q=S[:,:2].T
    n,m=L[:,:,1].T
    psi,det,a,b=slopes(L,S,x,y,quad)
    t=m*(1-y)-1
    den=q*(1+t)*psi-t*y
    # Fixed rear principal shift b2=psi/y. Its conjugate fixes a2.
    A=t*y*psi/den
    C,E,R=a
    B=(R-E*A)/C
    row=dict(k2=poly(y),det=poly(1+0*y),B=poly(B),A=poly(A),focal_den=poly(den))
    z,c4,k,h=inverse(L,S,f,row,x)
    h[:,0]=C
    return z,c4,k,h

def spectra(L):
    a,n,c=L.transpose(2,0,1)
    V=(n-1)/(a-c)
    P=(n-c)/(a-c)
    slope=P*(1-P)/V
    chi=(a-n)*(a-1)*c/((n-c)*(c-1)*a)
    return V,P,slope,chi

def examples(tag='d5gc_nopole'):
    import d5gc_principal as cub
    import d5gc_quadratic as qu
    records=[]
    for n1,n2,x,y,s,u in [(F(3,2),F(3,2),F(14,100),F(21,100),F(-1,12),F(7,100)),
       (F(8,5),F(3,2),F(14,100),F(21,100),F(-1,12),F(7,100)),
       (F(31,20),F(31,20),F(16,100),F(24,100),F(-1,12),F(7,100))]:
        v,w=F(40),F(60)
        L=np.array([[material(n1,v,F(1,4)),material(n2,w,F(1,4))]],dtype=object)
        f=np.array([F(101)],dtype=object);p=F(-2);q=F(3)
        R=dict(k2=poly([y]),det=poly([F(1)]),B=poly([s*x]),A=poly([u*y]),focal_den=poly([F(1)]))
        S=poly([p],[q],[p],[p],[p],[p])
        z,c4,sh,h=inverse(L,S,f,R,np.array([x],object))
        V,P,dp,chi=spectra(L)
        assert P[0,0]+x*dp[0,0]==P[0,1]+y*dp[0,1]
        assert min(z[0,3:6])>0 and z[0,0]>0.
        tests=[]
        for kind in ('cubic','quadratic'):
            b=kind=='quadratic'
            if b:
                S,W,_=qu.goal_from(z,L)
                K=qu.system(L,S,free='y')
                root=y
            else:
                S,W,*_=direct(z,L)
                K=cub.system(L,S)
                root=x
            assert W[0,0]==x and W[0,1]==y
            root=np.array([root],object)
            assert cub.value(K['poly'],root)[0]==0
            assert cub.value(K['det'],root)[0]==0
            assert cub.value(K['A'],root)[0]==cub.value(K['B'],root)[0]==0
            out,C,k,J=recover(L,S,f,W[:,0],W[:,1],quad=b)
            assert np.all(out==z)and np.all(C==c4)and np.all(k==sh)and np.all(J!=0)
            tests.append(dict(kind=kind,zero_power_determinant=True,zero_cramer_numerators=True,
                    identical_reconstruction=True,regular=[str(v)for v in J[0]]))
        ex=dict(spectra=[[str(i)for i in r]for r in L[0]],x=str(x),y=str(y),p=str(p),q=str(q),
            front_b=str(s),rear_a=str(u),actual_gap_mm=float(z[0,4]*10),tests=tests)
        print('exact at rank loss',x,y,ex['actual_gap_mm'],'mm',flush=True)
        records.append(ex)
    Path('runs/'+tag+'.json').write_text(json.dumps(records,indent=1)+'\n')
if __name__=='__main__':examples(*sys.argv[1:])
