"""Check the new analytic roots, original files, local bounds and judge reports."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from base import N,V
from r2_path import grid


def read(name):
    return json.loads(Path(name).read_text())


def check_roots():
    out=[]
    for rev in (0,1):
        for root in range(1,6):
            file="models/r2pg%dp%d.npz"%(rev,root)
            if not Path(file).exists(): continue
            with np.load(file)as src:
                z,i,h=(src[key]for key in ("z","i","h"))
            n,m=N[i].T
            q=V[i[:,0]]/V[i[:,1]]
            assert np.all((q>1)==bool(rev))
            a,b,A,r,eta=h[:,5:].T
            P=h[:,4]-h[:,3]
            t,g,u=(z[:,3:6]*10).T;F=1./(100.+z[:,8])
            c=z[:,:3]/100.
            p=(n-1.)*(c[:,0]-a*c[:,1])
            y=a-g*p;v=p+(m-1.)*c[:,2]*y
            c4=(F-v)/(A*(1.-m))
            T=(n-1.)/n*(c[:,0]-c[:,1])+(m-1.)/m*(c[:,2]-c4)
            U=(1.-a)**2/t
            W=A*F+(b-A)**2/u
            axial=p*(a-q*b)+U+q*W
            lateral=b*(a-1.)/n+q*a*(u*F+A-b)/m+q*g*(W-b*p)
            err=dict(source=file,count=len(z),max_petzval_error=max(abs(T-P)),
                max_axial_residual=max(abs(axial)),max_lateral_residual=max(abs(lateral)),
                max_height1_error=max(abs(1.-t/n*(n-1.)*c[:,0]-a)),
                max_height2_error=max(abs(y-b)),max_exit_error=max(abs(y-u/m*v-A)))
            if root==1:assert max(abs(P))<1.e-8
            if root==4:assert max(abs(P-.007777844818487194))<1.e-8
            assert np.max(np.abs(axial))<1.e-8 and np.max(np.abs(lateral))<1.e-7
            assert max(abs(T-P))<1.e-8 and max(abs(y-u/m*v-A))<1.e-8
            out.append(err)
    return out


def validate():
    from challenge_evaluator import pupil_quadrature
    for n in (16,32):
        a=grid(n,4*n);b=pupil_quadrature(n,4*n)
        assert all(np.array_equal(x,y)for x,y in zip(a,b))
    expected=dict(plane="f49349690692cc47e73f3220aaa6d77e3abe5db9128e9a442003083f0fca45d9",
       r2edge="fe12906d555e57cc4b0bec307d37beaf3479ef07264a7e68261a716262923c1b")
    for name,digest in expected.items():
        assert hashlib.sha256(Path('models/'+name+'.optiland.json').read_bytes()).hexdigest()==digest
    old=read("models/plane.report.json")
    new=read("models/r2edge.report.json")
    assert new['paraxial']['entrance_pupil_diameter_mm']==12.5
    assert old['prescription']['surfaces'][:4]==new['prescription']['surfaces'][:4]
    assert old['geometry']['elements'][0]['refractive_indices_FdC']==new['geometry']['elements'][0]['refractive_indices_FdC']
    assert old['geometry']['elements'][1]['refractive_indices_FdC']==new['geometry']['elements'][1]['refractive_indices_FdC']
    p=read('runs/r2_path.json')
    e=read('runs/r2_certexact.json');t=read('runs/r2_tight.json')
    gain=old['score']-new['score']
    assert p['derivative'][1]<-5.85e-11 and p['dense_derivative'][1]<-5.85e-11
    assert t['center_drop'][0]<gain<t['center_drop'][1]
    assert e['lambda_lower']>.665 and e['shape_only_gain_upper']<3.1e-14
    assert e['total_gain_upper']<1.28e-12
    assert e['gradient_on_box'][-1][1]<0.
    assert t['trust_region_lower']>=.0043005728929107
    assert t['new'][0]<new['score']<t['new'][1] and t['old'][0]<old['score']<t['old'][1]
    assert e['rings']==16 and e['spokes']==64
    result=[]
    for path in sorted(Path('models').glob("r2*.report.json")):
        name=path.name.split('.')[0]
        r=read(path)
        assert r['official'] and r['eligible'] and not r['violations']
        audit=read('runs/independent_'+name+'.json')
        assert abs(r['score']-audit['independent_score'])<2.e-9
        assert audit['min_radial_margin_mm']>-1.e-7 and audit['min_travel_mm']>-1.e-8
        assert abs(r['paraxial']['entrance_pupil_diameter_mm']-12.5)<1.e-9
        result.append(dict(name=name,score=r["score"],independent=audit['independent_score']))
    roots=check_roots()
    assert len(roots)==10
    doc=dict(samples_identical=True,old_sha256=expected['plane'],new_sha256=expected['r2edge'],
             absolute_improvement=gain,local_lower_bound=t['trust_region_lower'],
             validated=result,analytic_roots=roots)
    Path("runs/r2_validation.json").write_text(json.dumps(doc,indent=2)+"\n")
    print("checked",len(result),"officially eligible designs and",sum(r["count"]for r in roots),"retained analytical solutions")
    print("maximum axial residual",max(r['max_axial_residual']for r in roots))
    print("maximum transverse residual",max(r['max_lateral_residual']for r in roots))
    print("maximum Petzval recomputation error",max(r['max_petzval_error']for r in roots))


if __name__=="__main__":validate()
