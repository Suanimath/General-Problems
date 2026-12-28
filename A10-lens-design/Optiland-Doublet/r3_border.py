"""Commuting extensions with exactly two missing columns for the pupil measure."""
from r3_minimal import *
from itertools import combinations


def frame():
    p=[]
    for degree in range(4):
        for j in range(degree+1):
            f=t**(degree-j)*y**j
            for u in p:
                f=s.expand(f-u*integrate(f*u)/integrate(u*u))
            p.append(f)
    assert len(p)==10
    H,A,B,C=compressed(p)
    assert C.rank()==4 and C[:6,:]==s.zeros(6,10)
    # Rows belonging to degrees <=2 impose V_i=U_{i+1}.
    assert (A*H.inv())[:6,6:]==s.zeros(3,4).col_join(s.eye(4)[:3,:])
    assert (B*H.inv())[:6,6:]==s.zeros(3,4).col_join(s.eye(4)[1:,:])
    return p,H,A,B,C


def exterior():
    p,H,A,B,C=frame()
    h=H[6:,6:].inv();J=C[6:,6:].inv()
    U=s.eye(5)[:4,:];V=s.eye(5)[1:,:]
    L=A[6:,6:]*h*V-B[6:,6:]*h*U
    mats=[U.T*J*U,V.T*J*V,U.T*J*V,U.T*J*L,V.T*J*L,U.T*h*V-V.T*h*U+L.T*J*L]
    R=s.Matrix([[m[i,j]-m[j,i]for i,j in combinations(range(5),2)]for m in mats])
    o=s.Matrix.hstack(*R.nullspace())
    z=s.symbols('z:'+str(o.cols))
    v=o*s.Matrix(z)
    D=s.zeros(5)
    for a,(i,j) in enumerate(combinations(range(5),2)):D[i,j]=v[a];D[j,i]=-v[a]
    q=[s.expand(D[i,j]*D[k,l]-D[i,k]*D[j,l]+D[i,l]*D[j,k])for i,j,k,l in combinations(range(5),4)]
    return (p,H,A,B,C),(U,V,J,L,R),z,D,q


def run(tag='r3border'):
    (p,H,A,B,C),(U,V,J,L,R),z,D,q=exterior()
    print('rank',R.rank(),'z',z)
    print('C',C[6:,6:])
    print('L',L)
    print('D',D)
    print('q',q)
    cases=[]
    for j,a in enumerate(z):
        v=dict(zip(z[:j+1],([0]*j+[1])))
        w=[s.expand(f.subs(v))for f in q]
        if j==len(z)-1:
            terms=[s.S.One]if any(w)else[]
        else:
            gb=s.groebner(w,*z[j+1:],order='lex',domain=s.QQ)
            terms=[x.as_expr()for x in gb.polys]
        print('chart',j,terms)
        cases.append(list(map(str,terms)))
    data=dict(basis=list(map(str,p)),H=rows(H),A=rows(A),B=rows(B),C=rows(C),L=rows(L),R=rows(R),D=rows(D),
              plucker=list(map(str,q)),cases=cases)
    Path('runs/'+tag+'.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

