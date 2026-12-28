"""Classify all twelve-point positive seventh-degree rules by rational signs."""
from r3_border import *
from hashlib import sha256


def evaluate(p,x,interval):
    # Horner interval evaluation, exact rational bounds
    a,b=interval
    lo=hi=s.S.Zero
    for c in s.Poly(p,x).all_coeffs():
        z=[lo*a,lo*b,hi*a,hi*b]
        lo=min(z)+c;hi=max(z)+c
    assert lo>0 or hi<0 or lo==hi==0,(p,lo,hi)
    return [str(lo),str(hi)]


def classify(tag='r3class7'):
    (p,H,A,B,C),(U,V,J,L,R),z,D,q=exterior()
    assert R.rank()==6 and H.shape==(10,10)
    x=z[3]
    c0=s.expand(q[0].subs(z[0],0))
    assert s.discriminant(c0,z[1]).coeff(z[3],2)<0 and c0.coeff(z[1],2)<0
    gb=s.groebner([f.subs(z[0],1)for f in q],*z[1:],order='lex',domain=s.QQ)
    F,G,P=[s.expand(r.as_expr())for r in gb.polys]
    assert F.coeff(z[1])==G.coeff(z[2])==1 and P.free_symbols=={x}
    sub={z[0]:1,z[1]:z[1]-F,z[2]:z[2]-G}
    assert all(s.rem(f.subs(sub),P,x)==0 for f in q)
    assert s.degree(P,x)==4
    # The four exact isolating intervals form a complete list by signs
    # and degree alone. Record a certificate independently of root finding.
    intervals=s.polys.polytools.intervals(P,eps=Q(1,10**15))
    assert len(intervals)==4 and all(m==1 and P.subs(x,a)*P.subs(x,b)<0 for (a,b),m in intervals)
    inputs=[(D.subs(sub),1,3,[a for a,_ in intervals]),(D.subs(dict(zip(z,[0,0,1,0]))),2,4,[(Q(0),Q(0))])]
    def red(e):return s.rem(s.expand(e),P,x)
    results=[]
    for D0,i,j,test in inputs:
        assert D0[i,j]==1
        Z=D0[:,j].row_join(D0[i,:].T)
        assert (Z[:,0]*Z[:,1].T-Z[:,1]*Z[:,0].T-D0).applyfunc(red)==s.zeros(5)
        u,v,l=U*Z,V*Z,L*Z
        m=(u.T*J*v).applyfunc(red)
        a=(u.T*J*l).applyfunc(red)
        b=(v.T*J*l).applyfunc(red)
        for t in (m,a,b):assert t==t.T
        # The support condition t<=1 by itself will suffice.
        N=H-A
        assert all(N[:k,:k].det()>0 for k in range(1,11))
        assert N.inv()[6:,6:]==s.diag(9800,4200,2400,640)
        forms=dict(metric=m,unit_t=m-a-u.T*N.inv()[6:,6:]*u)
        polys={}
        for key,E in forms.items():
            polys[key+'_00']=red(E[0,0]);polys[key+'_11']=red(E[1,1])
            polys[key+'_det']=red(E.det())
        for w in test:
            values={n:evaluate(poly,x,w)for n,poly in polys.items()}
            neg=[k for k,t in values.items()if Q(t[1])<0]
            print('root',round(float(sum(w)/2),8),'negative',neg[:8],'count',len(neg))
            obstruction='unit_t_det'if i==1 else 'unit_t_00'
            assert obstruction in neg
            results.append(dict(interval=list(map(str,w)),pivot=[i,j],negative=neg,
                     witness=dict(poly=str(polys[obstruction]),value=values[obstruction]),
                     signs={k:float(Q(v[0]))for k,v in values.items()}))
    info=dict(rank=R.rank(),excluded=sum(bool(r['negative']) for r in results),results=results,polynomial=str(P),
              coordinate=[str(sub[a])for a in z[:3]],support='t<=1',zero_chart=str(c0))
    assert info['excluded']==5
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':classify(*sys.argv[1:])

