"""Unranked Cartesian verification of the recovered and held-family states."""
from far_chart import *
from audit import System,score
import csv

def optical_state(cfg):
    a=cfg['state'];slot=cfg['slot'];ids=cfg['ids']
    assert slot in (0,10) and a[8]==6.25
    surfaces=[]
    if slot==10:surfaces.append(dict(radius_mm=None,thickness_after_mm=0.,clear_radius_mm=a[8]))
    shift=len(surfaces)
    for j in range(4):
        surfaces.append(dict(radius_mm=1./a[j] if a[j] else None,thickness_after_mm=a[j+4],
                             clear_radius_mm=a[12+j//2]))
    lens=[dict(front_surface=shift+2*j,refractive_indices_FdC=catalog[k])for j,k in enumerate(ids)]
    geom=dict(surfaces=surfaces,stop_surface=0,stop_radius_mm=a[8])
    return System(dict(prescription=geom,geometry=dict(elements=lens)))

def check(key):
    assert key.startswith('far_')
    cfg=json.loads(Path('models/'+key+'.json').read_text())
    sys0=optical_state(cfg)
    assert sys0.epd==12.5
    fields=(0.,1.5,3.)
    values=[sys0.field(t,16,64,True)for t in fields]
    fine=[sys0.field(t,48,192,True)for t in fields]
    scan=[sys0.field(t,16,64,True)for t in np.linspace(0.,3.,25)]
    r=score(values);q=score(fine)
    delta=abs(q-cfg['score'])
    out=dict(key=key,native_estimate=cfg['score'],Cartesian16=r,Cartesian48=q,error=delta,
             rms_um=20.*np.sqrt(q),rms_by_field_um=[v['rms_um']for v in fine],
             max_distortion_pct=max(abs(v['distortion_pct'])for v in scan),
             min_air_or_glass_travel_mm=min(v['min_travel_mm']for v in scan),
             min_clear_margin_mm=min(v['radial_margin_mm']for v in scan),
             max_stop_miss_mm=max(v['max_stop_miss_mm']for v in scan),
             EFL_mm=sys0.efl,EPD_mm=sys0.epd,FC_mm=float(abs(sys0.focus[0]-sys0.focus[2])))
    with Path('runs/'+key+'_cartesian.csv').open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(scan[0]))
        w.writeheader();w.writerows(scan)
    print(key,'err',delta,'rms um',out['rms_um'],'D',out['max_distortion_pct'],
          'clear',out['min_clear_margin_mm'],flush=True)
    return out
if __name__=='__main__':
    assert sys.argv[1].startswith('far_')
    rows=[check(key)for key in sys.argv[2:]]
    Path('runs/'+sys.argv[1]+'.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
