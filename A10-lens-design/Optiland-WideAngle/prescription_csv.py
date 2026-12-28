"""Human-readable view of the evaluated prescription. Submission is the frozen JSON."""
from pathlib import Path
import json,csv,sys

def write(tag):
    r=json.loads(Path('models/'+tag+'.report.json').read_text())
    assert r['eligible'] and r['official'] and not r['violations']
    p=r['prescription'];g=r['geometry']
    with open('runs/'+tag+'_surfaces.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['surface_index_zero_based','kind','vertex_z_mm','radius_mm','thickness_after_mm','catalog','material_after','clear_radius_mm','blank_radius_mm'])
        for j,s in enumerate(p['surfaces']):
            mat=s['material_after']
            catalog,material=('','AIR') if mat=='AIR' else (mat['catalog'],mat['name'])
            w.writerow([j,'stop' if j==p['stop_surface'] else 'refractive',g['vertex_positions_mm'][j],
                        'plane' if s['radius_mm'] is None else s['radius_mm'],s['thickness_after_mm'],catalog,material,
                        s['clear_radius_mm'],g['mechanical_radii_mm'][j]])
        w.writerow([len(p['surfaces']),'fixed_flat_sensor',g['total_track_mm'],'plane','','','','',''])
if __name__=='__main__':
    for t in sys.argv[1:]:write(t)
