"""Independent global-Cartesian validation from the prescription reconstructed by the judge.
No optimizer, Optiland or native model calls. Uses actual sphere centres and the vector
Snell equation. Includes a finite-difference aperture sensitivity, not retuned designs.
"""
import numpy as np
from pathlib import Path
from functools import lru_cache
import sys,json,csv

@lru_cache(None)
def pupil(nr,nt,rim=False):
 u,w=np.polynomial.legendre.leggauss(nr);a=np.arange(nt)*(2.*np.pi/nt)
 r=np.sqrt(.5*(1.+u))
 x,y=np.outer(r,np.cos(a)).ravel(),np.outer(r,np.sin(a)).ravel()
 w=np.repeat(w/(2*nt),nt)
 if rim:
  t=np.arange(1440)*np.pi/720
  x=np.r_[x,np.cos(t)];y=np.r_[y,np.sin(t)];w=np.r_[w,np.zeros(len(t))]
 return np.vstack((np.r_[0.,x],np.r_[0.,y])),np.r_[0.,w]

def dot(a,b):return np.sum(a*b,axis=0)
class System:
 def __init__(self,report):
  q=report['prescription'];s=q['surfaces']
  self.idx=q['stop_surface'];self.radius=q['stop_radius_mm'];self.z=np.cumsum([0.]+[r['thickness_after_mm']for r in s])
  self.R=[r['radius_mm']for r in s]
  self.clear=np.array([r['clear_radius_mm']for r in s])
  self.n=np.ones((len(s)+1,3))
  for el in report['geometry']['elements']:self.n[el['front_surface']+1]=el['refractive_indices_FdC']
  self.M=[];self.stop=[]
  for k in range(3):
   M=np.eye(2)
   for j,r in enumerate(self.R):
    if j==self.idx:self.stop.append(M[0].copy())
    if r:M[1]-=(self.n[j+1,k]-self.n[j,k])/r*M[0]
    M[0]+=(self.z[j+1]-self.z[j])/self.n[j+1,k]*M[1]
   self.M.append(M)
  self.M=np.stack(self.M);self.focus=-self.M[:,0,0]/self.M[:,1,0]
  self.efl=-1./self.M[1,1,0];self.epd=2.*self.radius/abs(self.stop[1][0])
 def trace(self,theta,k,pu,delta_r=0.):
  a=np.deg2rad(theta);direction=np.array([0.,np.sin(a),np.cos(a)])[:,None]
  target=pu*(self.radius+delta_r)
  scale,off=self.stop[k];z0=self.z[0]-50
  if self.idx==0:
   r=self.R[0];h=dot(target,target)
   sag=0. if not r else r-np.copysign(np.sqrt(r*r-h),r)
   start=target+(z0-sag)*(direction[:2]/direction[2])
  else:
   start=(target-np.array([0.,off*np.tan(a)])[:,None])/scale+z0*direction[:2]/direction[2]
  n=len(self.R)
  for it in range(31):
   pos=np.vstack((start,np.full(target.shape[1],z0)));ray=direction
   radii=[];mint=np.inf;mintir=np.inf
   for j,r in enumerate(self.R):
    if r:
     center=np.array([0.,0.,self.z[j]+r])[:,None]
     v=center-pos;bb=dot(v,ray)
     chord=r*r-dot(v,v)+bb*bb
     if np.any(chord<=0.):raise ValueError('unreachable sphere')
     t=bb-np.copysign(np.sqrt(chord),r)
     pos=pos+t*ray;normal=(center-pos)/r
    else:
     t=(self.z[j]-pos[2])/ray[2]
     pos=pos+t*ray;normal=np.array([0.,0.,1.])[:,None]
    if j==self.idx:
     miss=target-pos[:2];err=np.max(abs(miss))
     if err>5.e-12:
      start+=miss/scale;break
    mint=min(mint,np.min(t));radii.append(np.sqrt(dot(pos[:2],pos[:2]).max()))
    nv=dot(ray,normal);ratio=self.n[j,k]/self.n[j+1,k]
    trans=ratio*(ray-nv*normal)
    ct2=1.-dot(trans,trans)
    mintir=min(mintir,np.min(ct2))
    if mintir<0.:raise ValueError('total internal reflection')
    ray=trans+np.sqrt(ct2)*normal
   else:
    t=(self.z[-1]-pos[2])/ray[2];xy=pos[:2]+t*ray[:2]
    return xy,np.array(radii),mint,mintir,err
  raise ValueError('failed aiming')
 def field(self,theta,nr,nt,rim=False,delta_epd=0.):
  p,w=pupil(nr,nt,rim);v=[]
  for k in range(3):v.append(self.trace(theta,k,p,delta_epd*abs(self.stop[1][0])*.5))
  pt,rad,t,tir,aim=map(np.stack,zip(*v));ctr=np.mean(pt@w,axis=0)
  raw=pt-ctr[None,:,None];rms=np.sqrt(((raw**2).sum(axis=1)@w).mean())
  d=pt[1,1,0]/(self.efl*np.tan(np.deg2rad(theta)))-1 if theta else 0.
  chrom=np.linalg.norm((pt[0]-pt[2])@w)
  return dict(field_deg=theta,rms_um=1000*rms,lateral_FC_um=1000*chrom,distortion_pct=d*100,min_travel_mm=t.min(),min_cos2=tabs(tir),max_stop_miss_mm=aim.max(),radial_margin_mm=(self.clear-rad.max(axis=0)).min())
def tabs(x):return np.min(x)
def score(rows):return np.mean([(r['rms_um']/20.)**2 for r in rows])
def audit(label):
 r=json.loads(Path('models/'+label+'.report.json').read_text());sys=System(r)
 assert r['official']and r['eligible']
 rows=[sys.field(theta,24,96,True) for theta in np.arange(0,3.000001,.125)]
 path=Path('runs/independent_'+label+'.csv')
 with path.open('w') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
 fields=(0.,1.5,3.)
 m=[sys.field(theta,48,192,True) for theta in fields];value=score(m)
 h=.0002
 shifts={str(step):score([sys.field(theta,16,64,delta_epd=step)for theta in fields])for step in [-h,-h*.5,0.,h*.5,h]}
 derivative=(shifts[str(h)]-shifts[str(-h)])/(2*h)
 derivative2=(shifts[str(h*.5)]-shifts[str(-h*.5)])/h
 report=dict(EFL_mm=sys.efl,EPD_mm=sys.epd,axial_FC_mm=abs(sys.focus[0]-sys.focus[2]),independent_score=value,locked_score=r['score'],delta=value-r['score'],fields=m,max_abs_distortion_pct=max(abs(q['distortion_pct'])for q in rows),min_radial_margin_mm=min(q['radial_margin_mm']for q in rows),min_travel_mm=min(q['min_travel_mm']for q in rows),min_cos2=min(q['min_cos2']for q in rows),max_stop_miss_mm=max(q['max_stop_miss_mm']for q in rows),aperture_derivative_per_mm=derivative,derivative_halved_step=derivative2,sensitivity_samples_delta_epd_mm=shifts)
 print(label,json.dumps(report,indent=2));Path('runs/independent_'+label+'.json').write_text(json.dumps(report,indent=2)+'\n')
 assert abs(value-r['score'])<1.e-9
 assert report['min_radial_margin_mm']>=-1.e-7 and report['min_travel_mm']>=-1.e-8
if __name__=='__main__':
 for name in sys.argv[1:]:audit(name)
