"""Assign fixed all-ray clear faces and run the original local challenge evaluator.

The scoring and the nominal mechanical constraints are unchanged. Use only
with a refined prescription from x4wave.py. Angles in degrees, lengths in mm.
"""
import sys,json,os
from pathlib import Path
import numpy as np
from model import load,save
from blank import peak
from optical import prescription
from precheck import precheck
import distortion

def extract(src,dst):
    assert dst.startswith('x4')
    p=json.load(open('models/'+src+'.json'))
    z,J=load(src);slot=p['slot'];E,F=p['efl'],p['fno']
    s,j,r=prescription(z,J,slot,E,F,False)
    h,scan=peak(s,j,r,angles=np.arange(241)*.125,az=720)
    radii=h*(1.+.9e-5)+1.02e-4
    q=precheck((s,j,r),np.arange(481)*.0625,360,fixed_faces=radii)
    cu=np.delete(s,j,axis=0)[:,0]
    blank=np.repeat(radii.reshape(8,2).max(axis=1),2)
    light=dict(grid=scan,heights=h.tolist(),apertures=radii.tolist(),min_radial_clearance_mm=float(min(radii-h)),
        max_cap=float(np.max(abs(cu)*blank)))
    print(src,dst,q,light['max_cap'],flush=True)
    assert light['max_cap']<1. and q['minL']>0 and q['air']>0 and q['edge']>1 and q['center']>2
    assert q['max_d']<.02 and q['ttl']<80 and q['bfd']>12.
    save(dst,z,J,slot,E,F,predicted=p['predicted'],margin=p['margin'],gap=p['gap'],fixed_face_radii_mm=radii.tolist())
    data=distortion.check(dst)
    assert data['max_absolute_distortion_pct']<2.
    v=json.load(open('runs/'+src+'_wave.json'))
    reserve=[p['gap'],float(os.getenv('X4_CENTER','.00006')),float(os.getenv('X4_STOP','.0006')),float(os.getenv('X4_DIST','.019998')),E,F]
    doc=dict(src=src,key=dst,slot=slot,range=v['steps'],illumination=light,checks={k:float(h) for k,h in q.items()},
         worst_distortion=data['max_absolute_distortion_pct'],slack=v['slack'],estimate=v['estimate'],T_min=v['T_min'],
         reserve=reserve,flat_support=False,blank_buffer=[1.00001,.00012],cap_limit=.99995,
         active=list(v['multipliers']),solver=v['requested'],score_predicted=v['value'],stationarity=v['residual'])
    Path('runs/'+dst+'_envelope.json').write_text(json.dumps(doc,indent=2)+'\n')

def main(src,dst):
    assert not any(Path('models/'+dst+s).exists()for s in ('.json','.optiland.json','.report.json'))
    extract(src,dst)
    import verify
    verify.run(dst)
    report=json.loads(Path('models/'+dst+'.report.json').read_bytes())
    assert report['official'] and report['eligible'] and report['status']=='eligible'
    print('valid',dst,report['score'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
