"""Check the meridional C-line argument against 2-D vector ray tracing.

Positive height is on the incident field side. Curvature is signed, and
the angle used in Snell's law is measured from the forward normal.
"""
from pathlib import Path
from math import asin,cos,sin,sqrt,radians
import json

def check(path):
    row=json.loads(path.read_text())
    assert row['eligible'] and row['official'] and not row['violations']
    surfaces=row['prescription']['surfaces']
    lens=row['geometry']['elements'][0]
    n=lens['refractive_indices_FdC'][2]
    t=lens['center_thickness_mm']
    k=lens['front_surface']
    assert k in (0,1) and row['prescription']['stop_surface']==0
    assert row['prescription']['stop_radius_mm']==6.25
    if k:assert surfaces[0]['radius_mm'] is None and surfaces[0]['thickness_after_mm']==0.
    c,d=[1/a['radius_mm'] if a['radius_mm'] else 0. for a in surfaces[k:k+2]]
    angle=radians(3.);s=sin(angle);w=cos(angle)
    Y=6.25*(1.-1.e-6)
    sag=c*Y*Y/(1+sqrt(1.-(c*Y)**2)) if not k else 0.
    def hit(y,z,v,u,vertex,curvature):
        # Direct quadratic intersection from a 2-D unit direction (v,u).
        if not curvature:L=(vertex-z)/u
        else:
            offset=vertex+1/curvature-z
            projection=offset*u-y*v
            chord=sqrt(1/(curvature*curvature)-(offset*v+y*u)**2)
            L=projection-(chord if curvature>0 else -chord)
        assert L>=-1.e-7
        y+=L*v;z+=L*u
        return y,z,-curvature*y,1-curvature*(z-vertex)
    # Start a short distance upstream of the plane/spherical cap.
    y,z,ny,nz=hit(Y-5*s,sag-5*w,s,w,0.,c)
    dot=s*ny+w*nz
    beta=sqrt(1.-(1.-dot*dot)/(n*n))-dot/n
    v=s/n+beta*ny;u=w/n+beta*nz
    yr,zr,nr,mr=hit(y,z,v,u,t,d)
    actual=n*(v*mr-u*nr)
    # Formula using conserved angular momentum relative to each sphere.
    factor=w if k else w-s*c*Y/(1.+sqrt(1.-(c*Y)**2))
    incidence=s+c*Y*factor
    alpha=asin(incidence)-asin(incidence/n)
    V=n*sin(angle-alpha)
    J=(s-V)/(incidence-s) if c else n*cos(angle-alpha)*(1/w-1/sqrt(n*n-s*s))
    assert J>.89*(n-1) and factor>.945
    bend=t*d*(1.-t*c)-t*c
    chief=s*(1.+t*d)
    predicted=chief+Y*factor/t*(t*d+J*bend)
    assert abs(actual)<1. and abs(predicted-actual)<2.e-10
    return dict(key=path.name.split('.')[0],first_plane_stop=bool(k),chief=chief,
                upper_edge_direct=actual,upper_edge_formula=predicted,
                abs_error=abs(actual-predicted),difference_quotient=J,bend=bend)
if __name__=='__main__':
    paths=sorted(Path('models').glob('far_*.report.json'))
    references=('r2edge','r3focus','r2ref180','r2ref200','primary_0','firstref_0','nominal')
    paths.extend(Path('models')/(k+'.report.json')for k in references)
    rows=[check(p)for p in paths]
    error=max(r['abs_error']for r in rows)
    print(len(rows),'cases, max error',error)
    Path('runs/far_edges.json').write_text(json.dumps(dict(max_abs_error=error,rows=rows),
                                                       indent=2,allow_nan=False)+'\n')

