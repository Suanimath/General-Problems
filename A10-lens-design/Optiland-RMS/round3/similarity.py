"""Feasible homothetic descent certificate on the monochromatic geometries.
All three wavelengths share the same scaling, so the polychromatic centroids
also scale. This claim is geometric; it makes no assertion about diffraction.
"""
import json,hashlib,sys
from pathlib import Path


def data(name,suffix):
    return json.loads(Path('models/'+name+suffix).read_bytes())


def run(src,dst,focal):
    p=data(src,'.report.json')
    assert p['eligible'] and p['official']
    base=data(src,'.json')
    g=p['geometry'];c={e['name']:e['value']for e in p['constraints']}
    k=focal/c['EFL_mm']
    assert 0.<k<1. and abs(c['EFL_mm']-base['efl'])<1.e-11
    # Every nonzero axial or radial clearance scales by k. No ray changes
    # refraction or position relative to the pupil or any sphere.
    limit=dict(EFL_mm=49.5,BFD_mm=10.,minimum_center_thickness_mm=2.,minimum_edge_thickness_mm=1.)
    lo=max(v/c[key]for key,v in limit.items())
    assert lo<k and k*g['total_track_mm']<80 and 3.92<c['F_number']<4.08
    assert c['maximum_absolute_distortion_fraction']<.02
    result=dict(source=src,target=dst,lower_scale=lo,scale=k,original=p['score'],
           predicted=p['score']*k**2,improvement=p['score']*(1-k**2),
           predicted_slacks={key:k*c[key]-v for key,v in limit.items()})
    cfg=dict(base,efl=focal,gap=base['gap']*k,reserve=min(result['predicted_slacks'].values()),
        rim_extra=base['rim_extra']*k,proxy_um=base['proxy_um']*k,margin=0.,is_homothetic=True)
    output=Path('models/'+dst+'.json')
    if output.is_file():
        assert json.loads(output.read_text())==cfg
    else:output.write_text(json.dumps(cfg,indent=2)+'\n')
    if Path('models/'+dst+'.report.json').exists():
        q=data(dst,'.report.json')
        assert q['eligible'] and q['official']
        result['verified']=q['score']
        result['gap']=abs(q['score']-result['predicted'])
        assert result['gap']<5.e-15
        for a,b in zip(p['prescription']['surfaces'],q['prescription']['surfaces'],strict=True):
            for key in ['radius_mm','thickness_after_mm','clear_radius_mm']:
                if a[key] is not None:assert abs(b[key]-k*a[key])<2.e-9
            assert a['material_after']==b['material_after']
    Path('runs/'+dst+'_similarity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result)


if __name__=='__main__':run(sys.argv[1],sys.argv[2],float(sys.argv[3]))
