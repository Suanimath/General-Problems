"""Report whether a *flat* annular stop beyond the boundary would touch a lens."""
from pathlib import Path
import math, json, sys

def check(tag):
    d=json.loads(Path('models/'+tag+'.report.json').read_text())
    g=d['geometry']
    p=d['prescription']
    i=p['stop_surface']
    r=p['stop_radius_mm']
    z=g['vertex_positions_mm']
    if p['surfaces'][i]['radius_mm'] is not None:
        raise ValueError('mounted lens stop')
    gaps=[]
    for k in [i-1,i+1]:
        R=p['surfaces'][k]['radius_mm']
        a=g['mechanical_radii_mm'][k]
        if a<r:continue
        def delta(rad):
            sag=(rad*rad/R)/(1.+math.sqrt(1.-(rad/R)**2)) if R else 0.
            return (k-i)*(z[k]+sag-z[i])
        gaps.append(dict(surface_index=k,rim_gap_mm=delta(r),blank_radius_mm=a,outer_gap_mm=delta(a),minimum_gap_mm=min(delta(r),delta(a))))
    data=dict(tag=tag,stop_radius_mm=r,neighbors=gaps,minimum_mm=min(q['minimum_gap_mm'] for q in gaps))
    print(data)
    Path('runs/'+tag+'_mount.json').write_text(json.dumps(data,indent=2)+'\n')
    return data

if __name__=='__main__':
    for name in sys.argv[1:]:check(name)
