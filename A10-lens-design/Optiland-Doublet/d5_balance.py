"""Additional sign obstruction from the angular power of both halves.

Every tabulated extremum is rational at the exact catalog input.
No candidate filtering relies on the paraxial distances D in this proof.
"""
from d5_cross import *
def fcost(V):
    F,n,C=V
    # At X above this rational threshold, either one real 3 degree ray
    # cannot reach S2 or the transmitted angular momentum is impossible.
    l,r=Q(20),Q(64)
    for i in range(10):
        mid=(l+r)/2
        if max(cap(V,mid)[:2])<Q('.05233'):r=mid
        else:l=mid
    assert max(cap(V,r)[:2])<Q('.05233')
    a,b,dk=F-1,C-1,(F-C)/(F*C)
    # a^-1 + b^-1 + 2/sqrt(a*b) >= 1/a + 1/b + 4/(a+b).
    h=(1/a+1/b+4/(a+b))/dk-r*(1/b-1/a)
    assert h>0 and r*dk<1 and (F-C)/b*(1+r*dk)<1
    return r,h
def bcost(V,D,T):
    F,m,C=V
    b=(F-C)/(C-1)
    eps=Q('.100000001')
    L=b+(b+eps/D)*T/D
    J=(F+C)**2/L-b
    # Jr + (s_F-s_C)<beta_C.
    assert J>0 and b<1
    return b,J
def save(pair):
    v,j=pair
    return dict(approx=float(v),value=str(v),glass=names[j])
def run(tag='d5_balance'):
    theta3()
    vals={int(i):tuple(map(Q,G[i]))for i in unique}
    Fcost={i:fcost(V)for i,V in vals.items()}
    hlow=min((h,i)for i,(x,h) in Fcost.items())
    h1=min((h/x,i)for i,(x,h) in Fcost.items())
    h2=min((h/x**2,i)for i,(x,h) in Fcost.items())
    out=dict(count=len(vals),h=save(hlow),hx=save(h1),hx2=save(h2),
       X_max=save(max((x,i)for i,(x,h) in Fcost.items())),levels=[])
    for D0,T0 in [(11,20000),(11,10000),(11,5000),(11,2500),(11,1000),
                  (11,500),(11,200),(20,20000),(30,20000),(40,20000),
                  (50,20000),(55,20000),(60,20000),(70,20000)]:
        D,T=Q(D0),Q(T0)
        C={i:bcost(V,D,T) for i,V in vals.items()}
        # R / X = g / Y ; t / X^2 = g / Y.
        fmax=max((b*b*T/(4*J*(1-b)),i)for i,(b,J)in C.items())
        rb=(fmax[0]/h1[0],fmax[1])
        tb=(fmax[0]/h2[0],fmax[1])
        gb=max((T*b/J,i)for i,(b,J)in C.items())
        yb=min((hlow[0]*(1-b)/b,i)for i,(b,J)in C.items())
        print(D0,T0,'R<',float(rb[0]),'t<',float(tb[0]),'g<',float(gb[0]),'Y>',float(yb[0]),flush=True)
        out['levels'].append(dict(D=D0,T=T0,g_max=save(gb),Y_min=save(yb),R_max=save(rb),t_max=save(tb)))
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
