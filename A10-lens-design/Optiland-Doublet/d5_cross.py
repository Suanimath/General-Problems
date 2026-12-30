"""Front group colour sign theorem from one physical off-axis ray.
The proof uses only 3 degrees, cap support on the common mechanical radius,
and the normal dispersion of each of the actual catalog entries.
"""
from d5_domain import *
from fractions import Fraction as Q
def theta3():
    # Enclose pi from Machin's identity, then bound sin and cos by
    # alternating Taylor series on [0,0.06].
    def atanxy(x):
        s=0
        for j in range(12):s+=(-1)**j*x**(2*j+1)/(2*j+1)
        return s,s+x**25/25
    a,b=atanxy(Q(1,5));c,d=atanxy(Q(1,239))
    l=(16*a-4*d)/60;h=(16*b-4*c)/60
    assert 0<l<h<Q(6,100)
    assert l-l**3/6>Q('0.05233') and h-h**3/6+h**5/120<Q('0.05234')
    assert 1-h*h/2>Q('0.99862')
def cap(G0,X):
    F,n,C=G0
    KF=(F-1)/F;KC=(C-1)/C
    assert KC*X>1 and X>2
    H=1/(KC*X-1)
    cos_min=Q('.99862')*(1-H**2)-Q('.05234')*H
    assert H<1 and cos_min>0
    left=(n-cos_min)*H
    right=2*n/(X-2)-(n-1)/(1+KF*X)
    return left,right,H
def run(tag='d5_cross'):
    theta3()
    records=[(int(i),tuple(map(Q,G[i])))for i in unique]
    alpha={j:((F-C)/(F-1),(F-C)/(n-1),(F-C)/(C-1)) for j,(F,n,C) in records}
    assert all(F>n>C>1 for j,(F,n,C) in records)
    for x in range(36,72):
        X=Q(x)
        sides=[(max(cap(L,X)[:2]),j)for j,L in records]
        if max(sides)[0]<Q('.05233'):break
    assert max(sides)[0]<Q('.05233')
    amax=max((cap(L,X)[0],j)for j,L in records)
    bmax=max((cap(L,X)[1],j)for j,L in records)
    # kappa* between the endpoints implies t*c2*Delta(kappa)
    # has modulus less than one. Thus h_F,h_C have the same sign.
    K=max((X*(F-C)/(F*C),j) for j,(F,n,C)in records)
    B=max((alpha[j][2]*(1+X*(F-C)/(F*C)),j) for j,(F,n,C)in records)
    assert K[0]<1 and B[0]<1
    # For beta_F<=alpha_F use L_F. Otherwise use L_C. The ratios
    # are monotone in beta. The worst over all rear materials,
    # even allowing equality with the front, occurs at beta_C upper end.
    beta,j1=max((a[2],j) for j,a in alpha.items())
    Y=min((4*F*C/((F-C)**2)/(beta/alpha[j][2]),j) for j,(F,n,C)in records)
    # Necessary sign of p_F in a crossing if rear bracket
    # 1+d/(mD)+d*c4*(m-1)/m changes sign.
    D=Q(11);eps=Q('0.100000001')
    kmin=min(((F-1)*(1-eps/D)/(C-1),j)for j,(F,n,C)in records)
    assert kmin[0]>1
    def save(pair):
        v,j=pair
        return dict(approx=float(v),value=str(v),glass=names[j])
    out=dict(count=len(records),X_upper=int(X),bound_a=save(amax),bound_b=save(bmax),
        cap_diagnostic=save(max(sides)),sine_min=.05233,delta_limit=save(K),cross_ratio=save(B),
        Y_lower=save(Y),beta_C_upper=save((beta,j1)),K_min=save(kmin))
    print('front X<',X,'ray estimate',float(max(sides)[0]),'Y>',float(Y[0]),'color ratio',float(B[0]),'h',float(K[0]))
    print('front',names[Y[1]],'rear',names[j1],'K',float(kmin[0]))
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

