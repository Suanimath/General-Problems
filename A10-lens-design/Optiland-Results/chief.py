"""Derivative of a meridional chief ray with implicit aiming. Numerical, not a proof."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from verify import compare
from assemble import SOURCES
HERE=Path(__file__).resolve().parent
class Meridian:
 def __init__(self,category,model):
  base=HERE.parent/SOURCES[category]/'models'
  b=(base/(model+'.optiland.json')).read_bytes()
  raw=(base/(model+'.report.json')).read_bytes()
  _,_,self.sha=compare(category,b,raw)
  r=json.loads(raw);self.data=r
  g=r['geometry'];p=r['prescription']
  dindex={q['front_surface']:q['refractive_indices_FdC'][1]for q in g['elements']}
  self.stop=p['stop_surface'];self.s=[]
  A,D=1.,1.;B,C=0.,0.;n=1.
  for j,s in enumerate(p['surfaces']):
   m=dindex.get(j,1.);d=s['thickness_after_mm'];c=1./s['radius_mm']if s['radius_mm'] else 0.
   self.s.append((c,d,n/m,s['clear_radius_mm']))
   C-=c*(m-n)*A;D-=c*(m-n)*B
   if j==self.stop:self.ratio=B/A;self.incoming_stop_index=n
   A+=C*d/m;B+=D*d/m;n=m
  self.f=-1./C;self.fields=r['settings']['fields_deg']
  self.chief_plate_scale=B-A*self.ratio
  self.limit=next(a['maximum']for a in r['constraints']if a['name']=='maximum_absolute_distortion_fraction')
  assert abs(self.f-next(a['value']for a in r['constraints']if a['name']=='EFL_mm'))<3.e-10
 def trace(self,y,u,full=False):
  one=np.ones_like(y);zero=np.zeros_like(y)
  dy=np.stack((one,zero));du=np.stack((zero,one))
  for j,(c,d,t,rad)in enumerate(self.s):
   su,cu=np.sin(u),np.cos(u)
   b=cu-c*y*su;disc=b*b-(c*y)**2
   assert np.min(disc)>0.
   inc=np.sqrt(disc);L=c*y*y/(b+inc)
   Y=y+L*su;Z=L*cu
   # Differentiate L cos(u) = c (y^2 + 2 y L sin(u) + L^2) / 2.
   dL=(c*Y*dy+L*(su+c*y*cu)*du)/inc
   dY=dy+dL*su+L*cu*du;dZ=dL*cu-L*su*du
   if full:
    assert abs(Y).max()<=rad+1.e-8
    if j:assert np.min(L+previous)>=-1.e-8
   if j==self.stop:
    if not full:return Y,dY
    else:
     assert np.abs(Y).max()<2.e-10
     self.stop_momentum=self.incoming_stop_index*su
   normal=-np.arcsin(c*Y);dn=-c*dY/np.sqrt(1.-(c*Y)**2)
   refr=t*np.sin(u-normal);assert abs(refr).max()<1.
   du=dn+t*np.cos(u-normal)*(du-dn)/np.sqrt(1.-refr**2)
   u=normal+np.arcsin(refr)
   slope=np.tan(u);previous=(d-Z)/np.cos(u)
   y=Y+(d-Z)*slope
   dy=dY-dZ*slope+(d-Z)*(1.+slope**2)*du
  assert previous.min()>0.
  return y,dy
 def evaluate(self,theta):
  u=np.atleast_1d(theta).astype(float)
  y=-self.ratio*np.tan(u)
  for _ in range(16):
   err,ds=self.trace(y,u)
   if abs(err).max()<2.e-13:break
   y=y-err/ds[0]
  else:raise ValueError('chief aim')
  h,dh=self.trace(y,u,True)
  slope=dh[1]-dh[0]*ds[1]/ds[0]
  delta=np.divide(h,self.f*np.tan(u),out=np.ones_like(u),where=u!=0.)-1.
  return delta,h,slope,slope*np.sin(u)*np.cos(u)-h
 def peak(self):
  ref=self.data['field_metrics']
  d,h,dh,_=self.evaluate(np.deg2rad(self.fields))
  residual=max(abs(b-r['chief_image_xy_mm'][1][1])for b,r in zip(h,ref))
  # A fixed detector may be defocused. The actual plate scale need not equal EFL.
  assert residual<5.e-8 and abs(dh[0]-self.chief_plate_scale)<1.e-8
  near_axis=dh[0]/self.f-1.
  sample=np.deg2rad(np.linspace(.06,.96,23)*self.fields[-1])
  eps=2.e-6
  fd=(self.evaluate(sample+eps)[1]-self.evaluate(sample-eps)[1])/(2*eps)
  err=abs(fd-self.evaluate(sample)[2]).max()
  assert err<1.e-6
  grid=np.deg2rad(np.linspace(0,self.fields[-1],1+int(1000*self.fields[-1])))
  v,_,_,z=self.evaluate(grid)
  rows=[0.,grid[-1]]
  for j in np.flatnonzero(z[:-1]*z[1:]<0):
   rows.append(brentq(lambda u:self.evaluate(u)[-1][0],grid[j],grid[j+1],xtol=1.e-13))
  roots=np.unique(rows)
  estimates=self.evaluate(roots)[0]
  best=np.argmax(abs(estimates));high=abs(estimates[best])
  assert high>=abs(near_axis)  # For the stored candidates the limit at zero is smaller.
  assert high+1.e-10>=abs(v).max()
  actual=next(a['value']for a in self.data['constraints']if a['name']=='maximum_absolute_distortion_fraction')
  check=abs(self.evaluate(np.deg2rad(self.data['settings']['verification_fields_deg']))[0]).max()
  assert abs(check-actual)<1.e-8
  return dict(sha256=self.sha,judge_max_percent=100*actual,grid_count=len(grid),peak_deg=np.rad2deg(roots[best]),peak_percent=100*high,limit_percent=100*self.limit,over_by_percentage_points=100*(high-self.limit),near_axis_percent=100*near_axis,chief_agreement_mm=residual,gradient_max_absolute_error_mm_per_rad=err,stationary_points_and_ends_deg_percent=np.column_stack((np.rad2deg(roots),100*estimates)).tolist())
if __name__=='__main__':
 for arg in sys.argv[1:]:
  cat,key=arg.split('/')
  info=Meridian(cat,key).peak()
  print(key,'peak',info['peak_deg'],info['peak_percent'],'judge',info['judge_max_percent'],'derivative error',info['gradient_max_absolute_error_mm_per_rad'])
  (HERE/'runs'/(key+'_chief.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')

