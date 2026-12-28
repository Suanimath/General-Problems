"""Analytic clearance and no-additional-vignetting certificate for a bevelled annulus.

The light-defining stop remains the standard planar circular aperture.
The bevel occupies only r > stop radius. Dimensions in mm.
"""
import sys,json,math,hashlib,re
from pathlib import Path

def certificate(key,low=.30,high=.40,b=4.8,mount=6.):
 if re.fullmatch(r'[A-Za-z0-9_]+',key) is None: raise ValueError('Invalid candidate ID')
 assert 0<low<high
 model=json.loads(Path('models/'+key+'.json').read_text())
 report=Path('models/'+key+'.report.json')
 slot=model['slot']
 assert slot in (3,4)
 if slot==3 and (low,high)==(.30,.40):
  low,high=.27,.34
 if report.exists():
  doc=json.loads(report.read_text());geom=doc['geometry'];p=doc['prescription']
  j=p['stop_surface'];surfaces=p['surfaces'];z=geom['vertex_positions_mm'];a=p['stop_radius_mm']
  left,right=z[j]-z[j-1],z[j+1]-z[j];c=1./surfaces[j-1]['radius_mm'];d=1./surfaces[j+1]['radius_mm']
  blanks=geom['mechanical_radii_mm'];previous=blanks[j-1];source='official reconstructed mechanical radii'
  others=[]
  for i,s in enumerate(surfaces):
   if abs(i-j)<=1 or blanks[i]<a:continue
   u=0. if s['radius_mm'] is None else 1./s['radius_mm']
   y=min(mount,blanks[i]);v=u*y*y/(1.+math.sqrt(1.-(u*y)**2))
   others.append(z[j]-z[i]-max(0.,v) if i<j else z[i]-z[j]+min(0.,v)-high*(b-a))
  assert min(others)>0.
  further=min(others)
 else:
  k=2*slot-1
  q=model['physical'];a=q[32];left=q[16+k]*q[33];right=q[16+k]-left;c=q[k];d=q[k+1]
  profile=Path('runs/'+key+'_256.json')
  if not profile.exists():profile=Path('runs/auto_'+key+'_256.json')
  previous=max(json.loads(profile.read_text())['radii'][k-1:k+1])*1.001
  source='preliminary ray envelope only';further=None
 assert 0<a<previous<=b<mount and left>0. and right>0. and c>0. and d>0.
 def sag(u,r):return u*r*r/(1.+math.sqrt(1.-(u*r)**2))
 def gap(y):return left+low*(y-a)-sag(c,y)
 # The clearance to the preceding convex sphere is concave.
 g_prev=min(gap(a),gap(b))
 # The entire downstream cap is strictly above the upper cone.
 # The cone epigraph is convex, including the straight rays from
 # the stop disk. A flat extension beyond b is below the same cone.
 g_next=right+high*a-high*high/((math.sqrt(1.+high*high)+1.)*d)
 assert g_prev>0. and g_next>0.
 result=dict(key=key,source=source,stop_radius=a,left_vertex_distance=left,right_vertex_distance=right,
          previous_blank_radius=previous,previous_curvature=c,next_curvature=d,bevel_slopes=[low,high],
          outer_flat_start=b,outer_radius=mount,outer_thickness=(high-low)*(b-a),
          previous_lower_bound=g_prev,next_lower_bound=g_next,other_caps_lower_bound=further,
          meridian_r_z_relative_to_stop=[[a,0.],[b,low*(b-a)],[mount,low*(b-a)],[mount,high*(b-a)],[b,high*(b-a)]])
 if report.exists():
  result['submission_sha256']=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
 print(key,source,'upstream',g_prev,'downstream',g_next,'other',further,'thickness',result['outer_thickness'])
 out='runs/'+key+('_support.json' if report.exists() else '_support_estimate.json')
 Path(out).write_text(json.dumps(result,indent=2)+'\n')
 return result
if __name__=='__main__':
 for t in sys.argv[1:]:certificate(t)
