"""Exact two-colour paraxial identity. Uses rational calculations on official inputs."""
from fractions import Fraction as Q
import json
from pathlib import Path
from r2_scope import named_reports


def verify(path):
    q=json.loads(path.read_text())
    assert q['eligible'] and q['official']
    rows=q['prescription']['surfaces']
    e,h=q['geometry']['elements']
    def c(j):
        r=rows[j]['radius_mm']
        return 1/Q(r) if r is not None else Q(0)
    c0,c1,c2,c3=(c(x[y])for x in (e,h) for y in ('front_surface','back_surface'))
    t1,t2=(Q(x['center_thickness_mm'])for x in (e,h))
    gap=sum(Q(rows[j]['thickness_after_mm'])for j in range(e['back_surface'],h['front_surface']))
    n,m=(list(map(Q,x['refractive_indices_FdC']))for x in (e,h))
    dn=n[0]-n[2];dm=m[0]-m[2]
    assert dn>0 and dm>0
    def ray(i):
        a=1-t1*c0*(n[i]-1)/n[i]
        p=(n[i]-1)*(c0-a*c1)
        b=a-gap*p
        v=-p-b*(m[i]-1)*c2
        A=b+t2*v/m[i]
        F=-v-A*(m[i]-1)*c3
        return a,p,b,A,F,A/F
    a,p,b,A,F,B=map(list,zip(*map(ray,range(3))))
    diff=B[0]-B[2]
    assert abs(abs(float(diff))-abs(q['paraxial']['axial_FC_mm']))<1.e-9
    U=(1-a[0])*(1-a[2])/t1
    T=(b[0]-A[0])*(b[2]-A[2])/t2
    W=F[0]*F[2]*diff
    examples=[]
    for i,j in ((0,2),(2,0)):
        D1=(n[i]-1)/dn;D2=(m[i]-1)/dm
        ratio=D1/D2
        rhs=p[i]*(a[j]-ratio*b[j])+U+ratio*(F[i]*A[j]+T)
        assert rhs+D1*W==0
        margin=B[j]+T/(F[0]*F[2])-D2/10
        regular=(F[0]>0 and F[2]>0 and abs(diff)<=Q(1,10)
                 and margin>0 and p[i]*p[j]>0 and p[i]*(1-ratio)<0 and gap>=0)
        if regular:
            assert a[j]>0 and b[j]>0 and p[i]*(a[j]-ratio*b[j])<0
            eta=(b[j]-a[j])/(a[j]/ratio-a[j])
            assert 0<=eta<1
        else:eta=None
        examples.append(dict(line="F"if i==0 else"C",ratio=float(ratio),
               other_a=float(a[j]),other_b=float(b[j]),margin_mm=float(margin),
               eta=float(eta)if eta is not None else None,conditions_met=regular,
               exact_rational_residual=0))
    return dict(name=path.name.split('.')[0],fc_mm=float(diff),U=float(U),T=float(T),
                power_d_per_mm=float(p[1]),verified=examples)


def collect():
    records=[verify(p)for p in named_reports()]
    rows=[v for r in records for v in r['verified']]
    doc=dict(designs=len(records),exact_identities=len(rows),
             satisfying_sufficient_conditions=sum(v['conditions_met']for v in rows),
             min_margin_mm=min(v['margin_mm']for v in rows),records=records)
    print("designs",len(records),"identities",len(rows),"sufficient",
            doc['satisfying_sufficient_conditions'],"min margin",doc['min_margin_mm'])
    Path("runs/r2_finite.json").write_text(json.dumps(doc,indent=2)+"\n")


if __name__=='__main__':collect()
