"""Extra image-quality test. Call the unchanged v2.1.0 scalar diffraction routine at a specified frequency."""
import numpy as np,json,sys,gc
from pathlib import Path
from challenge_evaluator import _validate_recorded_bundle
from prescription import build_optic,WAVELENGTHS_UM
from polychromatic_mtf import polychromatic_fft_mtf
def run(key,freq,grids):
 src=Path('models')/(key+'.report.json')
 if key=='best':src=Path('../best.report.json')
 d=json.load(src.open())
 assert d['official'] and d['eligible']
 p=d['prescription'];angles=d['settings']['fields_deg']
 lens=build_optic(p,angles,WAVELENGTHS_UM)
 out={};last=None
 for n in grids:
  checks=[]
  def verify(optic,x,y):
   _,valid,diag=_validate_recorded_bundle(optic,x,y,p['stop_radius_mm'])
   if not np.all(valid):raise ValueError(diag)
   checks.append(diag)
  r=polychromatic_fft_mtf(lens,[(0.,t/angles[-1])for t in angles],WAVELENGTHS_UM,frequency_lpmm=freq,pupil_samples=n,fft_size=n*4,snapshot_validator=verify)
  u=np.array([r[k]for k in ('tangential','sagittal')])
  assert len(checks)==len(angles)*3
  step=None if last is None else np.max(abs(u-last)).item()
  out[str(n)]=dict(mtf=r,ray_checks=checks,mean=float(u.mean()),min=float(u.min()),grid_delta=step)
  print(key,freq,n,'mean',u.mean(),'min',u.min(),'max change',step,'fields',np.round(u,6))
  json.dump(out,open('runs/mtf_%s_%d.json'%(key,freq),'w'),indent=2)
  last=u;gc.collect()
if __name__=='__main__':
 for key in sys.argv[3:]:run(key,int(sys.argv[1]),[int(v) for v in sys.argv[2].split(',')])
