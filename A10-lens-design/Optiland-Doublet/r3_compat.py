"""The incident and chromatic forms of a four-surface doublet.

All minors are polynomial in d, s and B. No division by d or by the
axial incidence is needed. Exact tests include zero weights. The two-colour
cubic model in this file is a diagnostic, never used as an official score.
"""
from r3_regular import *
from itertools import combinations
from math import prod


def wedge(a,b):return a[0]*b[1]-a[1]*b[0]


def minor(M,a,b,c):
    x,y,z=M[a],M[b],M[c]
    return x[2]*wedge(y,z)+y[2]*wedge(z,x)+z[2]*wedge(x,y)


def entries(c,t,n,m,q,shift=0):
    B,w,P,_,Y,Pi=surfaces(c,t,n,m,shift=shift)
    one=n*0+1
    med=[one,n,one,m,one];factor=[one,one,q,q]
    s=np.array([factor[j]*(one/med[j]-one/med[j+1])for j in range(4)])
    h=np.array(Y)[:,0]
    d=w/h
    assert all(a!=0 for a in h)
    return B,w,P,h,d,s


def algebra(c,t,n,m,q,shift=0):
    B,w,P,h,d,s=entries(c,t,n,m,q,shift)
    D=np.column_stack((d[:,None]*B,s))
    W=B.T@(w[:,None]*B)
    Z=B.T@(h*s)
    A=B.T*h
    Y=np.column_stack((W,Z))
    assert np.array_equal(Y,A@D)
    S,C=W[0]
    L=W[1,1]
    minors=[minor(D,*u)for u in combinations(range(4),3)]
    # Delete two rows of D. The other two must account for every
    # departure from the two linear identities among the five targets.
    for i,k in combinations(range(4),2):
        a,b=D[i],D[k]
        K=wedge(a,b)
        x=a[2]*b[1]-b[2]*a[1]
        y=a[0]*b[2]-b[0]*a[2]
        v=np.array([-x,-y,K])
        selected=[j for j in range(4)if j not in (i,k)]
        z=np.array([minor(D,i,k,j)for j in selected])
        assert np.array_equal(A[:,selected]@z,Y@v)
        Q0=np.array([[-x,-y,Q(0),K,Q(0)],[Q(0),-x,-y,Q(0),K]])
        assert np.array_equal(Q0@np.array([S,C,L,*Z]),A[:,selected]@z)
    if all(d):
        # Cofactors for appending a fourth column or restricting to a pair.
        v=s/d
        D0=np.column_stack((B,v))
        T=D0.T@(w[:,None]*D0)
        assert np.array_equal(T[:2],Y)
        delta=sum(h*s*v)
        assert T[2,2]==delta
        K0=S*L-C*C
        C0=K0*delta-S*Z[1]**2+2*C*Z[0]*Z[1]-L*Z[0]**2
        assert C0==sum(prod(w[j]for j in r)*minor(D0,*r)**2 for r in combinations(range(4),3))
        for j in range(4):
            r=tuple(a for a in range(4)if a!=j)
            # det([B,v,e_j]^T W [B,v,e_j]), via deletion.
            U=T-w[j]*np.outer(D0[j],D0[j])
            assert w[j]*minor(U,0,1,2)==prod(w)*minor(D0,*r)**2
    return np.array(Y),minors


def fit(B,h,d,s,P,f,V):
    # f-normalized axial heights and primary two-colour symmetric model.
    ar,ac,ap,al=constants(6.25/f)
    mean=float(np.mean(np.sin(np.deg2rad([0.,1.5,3.]))**2))
    D=np.array([ar,ac,4.*ap+al,(6.25/f)**2/(8.*V**2),mean/(4.*V**2)])
    L0=2.*ap*P/(4.*ap+al)
    fixed=ap*al*P*P/(4.*ap+al)
    U=np.column_stack((d[:,None]*B,s))
    A=B.T*h
    Y=A@U
    r=np.r_[Y[0,:2],Y[1,1]-L0,Y[:,2]]
    total=fixed+D@(r*r)
    factor=1000.*f
    bounds=[]
    for i,k in combinations(range(4),2):
        a,b=U[i],U[k]
        u,v,t=np.cross(a,b)
        J=np.array([[u,v,0.,t,0.],[0.,u,v,0.,t]])
        rem=np.array([0.,-v*L0])
        for j in range(4):
            if j!=i and j!=k:rem+=A[:,j]*minor(U,i,k,j)
        assert np.linalg.norm(J@r-rem)<1.e-10*(1.+np.linalg.norm(rem))
        if np.linalg.norm(J)<1.e-15:continue
        H=(J/D)@J.T
        lower=fixed+rem@np.linalg.solve(H,rem)
        assert lower<=total*(1.+1.e-8)
        bounds.append(dict(pair=[i,k],bound_um=factor*np.sqrt(lower)))
    vals=np.linalg.svd(U,compute_uv=False)
    return dict(orders='monochromatic cubic plus symmetric F-C first derivative',
        exact_in_model_um=factor*np.sqrt(total),monochromatic_um=factor*np.sqrt(fixed+D[:3]@(r[:3]**2)),
        petzval_um=factor*np.sqrt(fixed),bounds=bounds,largest=max(bounds,key=lambda b:b['bound_um']),
        S=float(Y[0,0]),C=float(Y[0,1]),L=float(Y[1,1]),Z=float(Y[0,2]),M=float(Y[1,2]),
        target_L=L0,singular=vals.tolist(),
        residual_minors=[minor(U,*r)for r in combinations(range(4),3)])


def run():
    data1=json.loads(Path('runs/r3targets.json').read_text())
    rows=[];zeros=[]
    for e in data1['fixtures']:
        key=e['key']
        (n,m,q),(x,y,z),H,f,c,t=rational(key)
        Y,mins=algebra(c,t,n,m,q)
        Y1,m1=algebra(c,t,n,m,q,Q(11,53))
        assert np.array_equal(mins,m1)
        target=direct(n,m,q,(x,y,z),H)
        assert ((Y[0,2],Y[0,0]),(Y[1,2],Y[0,1]))==target
        b,_,p,h,d,s=entries(c,t,n,m,q)
        g=data(key)[2]
        val=(g[0,1]-1.)/(g[0,0]-g[0,2])
        info=fit(*[np.array(k,dtype=float)for k in (b,h,d,s,p)],float(f),val)
        rows.append(dict(key=key,**info))
        for j,r in enumerate(e['zero']['roots']):
            if not r.get('positive') or r['error']>1.e-10:continue
            c,t=r['geometry'][:4],r['geometry'][4:]
            b,w,p,h,d,s=entries(c,t,float(n),float(m),float(q))
            v=fit(b,h,d,s,p,float(f),val)
            delta=float(h@(s*s/d))
            v.update(key=key,root=j,signature=int((w>0.).sum()),delta=delta)
            assert max(abs(v[k])for k in ('S','C','M','Z'))<1.e-8
            if v['signature']==1:assert v['L']<0. and delta<0.
            if v['signature']==2:assert v['L']*delta<1.e-9
            zeros.append(v)
        print(key,'joint um',*[round(float(info[k]),6)for k in ('exact_in_model_um','monochromatic_um','petzval_um')],info['largest'])
    rng=np.random.default_rng(603006)
    modes=[0]*7
    for k in range(700):
        n,m,q=[Q(int(s),100)for s in rng.integers(135,221,3)]
        z=[Q(int(s),50)for s in rng.integers(-76,76,3)]
        x,y,u=z
        test=k%7
        if test==1:x=Q(0)
        if test==2:y=x/(n*n)
        if test==3:u=y*m*m
        if test==4:u=-m*m
        if test==5:x=y=u=Q(0)
        if test==6:y=Q(0)
        E,g,F=[Q(int(v),120) for v in rng.integers(1,25,3)]
        a=1+x*E;b=a+y*g;A=b+u*F
        if a*b*A==0:continue
        c=[x/(1-n),(x-y)/((1-n)*a),(y-u)/((m-1)*b),(u+1)/((1-m)*A)]
        t=[n*E,g,m*F]
        Y,v=algebra(c,t,n,m,q)
        Z,w=algebra(c,t,n,m,q,Q(5,7))
        assert v==w
        modes[test]+=1
    print('exact',modes,'fixtures',len(rows),'zeros',len(zeros))
    Path('runs/r3compat.json').write_text(json.dumps(dict(exact=modes,fixtures=rows,zeros=zeros),indent=2)+'\n')


if __name__=='__main__':run()

