"""Trace only the exported physical prescription. Hold the aperture and sensor fixed."""
import json,ctypes as ct,numpy as np,sys,subprocess,csv
from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def build():
 subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-fno-math-errno','physical_check.cpp','-o','libphysical.so'],check=True)
 lib=ct.CDLL('./libphysical.so')
 lib.shoot.argtypes=[ct.c_int]*3+[ct.c_double]*2+[ct.c_void_p]*3
 return lib
@lru_cache(None)
def grid(n,m):
 a,w=np.polynomial.legendre.leggauss(n)
 r=np.sqrt((a+1.)/2.)
 t=(np.arange(m)+.351)*2.*np.pi/m
 return np.stack([np.outer(r,np.cos(t)),np.outer(r,np.sin(t))],axis=2).reshape(-1,2),np.repeat(w/(2*m),m)
class Prescription:
 def __init__(self,key):
  self.data=json.load(open('models/'+key+'.report.json'))
  assert self.data['official'] and self.data['eligible']
  p=self.data['prescription'];g=self.data['geometry']
  self.f=np.array([[1/s['radius_mm'] if s['radius_mm'] else 0.,s['thickness_after_mm'],1.,1.,1.,s['clear_radius_mm']]for s in p['surfaces']],dtype=np.float64)
  for lens in g['elements']:self.f[lens['front_surface'],2:5]=lens['refractive_indices_FdC']
  self.a=p['stop_radius_mm'];self.l=p['stop_surface']
  self.rad=np.array(g['mechanical_radii_mm'])
  self.angles=np.array(self.data['settings']['fields_deg'],float)
  self.air=np.flatnonzero(self.f[:-1,3]==1.)
 def check(self,S):
  def sag(c,r):return c*r*r/(1.+np.sqrt(1.-(c*r)**2))
  if np.max(abs(S[:,0]*self.rad))>=1.:return -np.inf
  i,j=np.triu_indices(len(S),1)
  R=np.minimum(self.rad[i],self.rad[j])
  z=np.r_[0.,np.cumsum(S[:,1])]
  return float(np.min(z[j]-z[i]+np.minimum(0.,sag(S[j,0],R)-sag(S[i,0],R))))
 def image(self,S,t,n=9,m=28):
  xy,w=grid(n,m);N=len(w)
  out=np.empty((3,N,4))
  err=build().shoot(len(S),self.l,N,np.deg2rad(t),self.a,S.ctypes.data,xy.ctypes.data,out.ctypes.data)
  if err:raise ValueError(('shoot',err,t))
  centroid=(w@out[:,:,:2]).mean(0)
  v=(out[:,:,:2]-centroid)*1000
  y=np.sum(v*v,axis=2)@w
  common=w@np.sum(v.mean(0)**2,axis=1)
  return np.r_[np.sqrt(y.mean()),np.sqrt(y),common,y.mean()-common,np.min(out[:,:,2]),np.max(out[:,:,3])]
 def run(self,key):
  S=self.f;field=self.angles
  exact=np.array([1000*f['rms_mm'] for f in self.data['field_metrics']])
  vals=np.array([self.image(S,t,18,72) for t in field])
  delta=np.max(abs(vals[:,0]-exact))
  print(key,'RMS um, shifted grid',np.sqrt(np.mean(vals[:,0]**2)),'max difference um',delta)
  assert delta<2.e-8 and np.min(vals[:,6])>-1.e-9
  print('F d C fractions',np.round(np.mean(vals[:,1:4]**2,axis=0)/(3*np.mean(vals[:,0]**2)),5))
  print('common/differential variance',np.mean(vals[:,4:6],axis=0),'min separation',self.check(S))
  angles=np.arange(0.,14.01,.5)
  dense=np.array([self.image(S,t,12,48)for t in angles])
  np.savetxt('runs/fields_'+key+'.csv',np.column_stack((angles,dense)),delimiter=',',header='degrees,rms_um,F_common_center_um,d_common_center_um,C_common_center_um,shared_variance_um2,chromatic_variance_um2,min_ray_clearance_mm,max_aim_error_mm',comments='')
  print('max angle',angles[dense[:,0].argmax()],'max RMS',dense[:,0].max(),'min ray margin',dense[:,6].min(),'max aim error',dense[:,7].max())
  stats=[]
  baseline=np.sqrt(np.mean([self.image(S,t)[0]**2 for t in field]))
  for var in ['radius_ppm','spacing_um','sensor_um']:
   for i in ([len(S)-1] if var=='sensor_um' else range(len(S)-int(var=='spacing_um'))):
    for sign in [-1,1]:
     test=S.copy()
     if var=='radius_ppm':
      amount=10*sign;test[i,0]/=1.+amount*1.e-6
     else:
      amount=sign;test[i,1]+=.001*sign
      if var=='spacing_um':test[-1,1]-=.001*sign
     gap=self.check(test)
     if gap<0:
      stats.append((var,i,amount,gap,'crossing',None,None))
      continue
     v=np.array([self.image(test,t) for t in field])
     rms=np.sqrt(np.mean(v[:,0]**2))
     stats.append((var,i,amount,gap,'ok' if v[:,6].min()>=-1.e-8 else 'aperture',rms,1000*(rms-baseline)))
  with open('runs/sensitivity_'+key+'.csv','w')as f:
   writer=csv.writer(f);writer.writerow(['parameter','surface_zero_based','perturbation','min_separation_mm','geometric_test','rms_um','change_nm']);writer.writerows(stats)
  for var in ['radius_ppm','spacing_um','sensor_um']:
   a=[x for x in stats if x[0]==var]
   feasible=[x for x in a if x[4]=='ok']
   q=np.array([x[-1] for x in feasible])
   print(var,'ok',len(feasible),'of',len(a),'med/max change nm',np.median(q),np.max(q),'worst',max(feasible,key=lambda x:x[-1])[1:3])
if __name__=='__main__':
 for key in sys.argv[1:]:Prescription(key).run(key)
