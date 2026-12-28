"""Inspect rejected physical rays through the release's unmodified tracer."""
import numpy as np,sys,json
from challenge_evaluator import pupil_quadrature,RIM_RADIUS,RIM_SPOKES,_trace_bundle
from prescription import build_optic,WAVELENGTHS_UM
def trace(label):
    p=json.load(open('models/'+label+'.report.json'))['prescription']
    optic=build_optic(p,[0.,10.,20.,30.],WAVELENGTHS_UM)
    px,py,_=pupil_quadrature()
    az=2.*np.pi*np.arange(RIM_SPOKES)/RIM_SPOKES
    px=np.r_[px,0.,RIM_RADIUS*np.cos(az)]
    py=np.r_[py,0.,RIM_RADIUS*np.sin(az)]
    optic._judge_wavelength=WAVELENGTHS_UM[0]
    xy,valid,stats=_trace_bundle(optic,30.,30.,px,py,p['stop_radius_mm'])
    bad=np.flatnonzero(~valid);print(stats,flush=True)
    print('invalid',bad,px[bad],py[bad])
    for k,s in enumerate(optic.surfaces.surfaces[1:]):
        values=np.column_stack([np.asarray(getattr(s,n)).reshape(-1)for n in ('x','y','z','L','M','N','intensity')])
        small=np.flatnonzero(~(values[:,-1]>0.))
        if k<len(p['surfaces']):R=p['surfaces'][k]['clear_radius_mm']
        else:R=np.inf
        if len(bad):print(k,len(small),R,values[bad[0]],np.nanmax(np.hypot(values[:,0],values[:,1]))-R,flush=True)
if __name__=='__main__':trace(sys.argv[1])

