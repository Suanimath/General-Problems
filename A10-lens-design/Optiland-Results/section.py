"""Generate true d-line meridional section data from v2.1.0 physical prescriptions."""
from math import sin,cos,radians,sqrt,tan,hypot
import json,sys
from pathlib import Path
def section(path,key):
 d=json.loads(path.read_bytes())
 assert d['official'] and d['eligible']
 c={r['name']:r['value']for r in d['constraints']}
 g=d['geometry'];p=d['prescription'];s=p['surfaces']
 z=g['vertex_positions_mm'];L=g['total_track_mm']
 stop=p['stop_surface'];ap=p['stop_radius_mm']
 n=[1.]*len(s);elements=[]
 for e in g['elements']:
  j=e['front_surface'];n[j]=e['refractive_indices_FdC'][1]
  elements.append([j,e['back_surface'],e['material']['catalog'],e['material']['name']])
 cv=[1./r['radius_mm'] if r['radius_mm'] else 0. for r in s]
 # A zero-thickness stop may divide a single physical air gap into two segments.
 gap=[z[v[0]]-z[u[1]] for u,v in zip(elements,elements[1:])if v[0]!=u[1] and z[v[0]]>z[u[1]]]
 assert len(z)==len(cv)
 def trace(y,angle,end=None):
  theta=radians(angle);vy=sin(theta);vz=cos(theta);qz=0.;nn=1.
  entry=-.102*L
  pts=[[entry,y+entry*tan(theta)]];margin=1e6
  for j,u in enumerate(cv):
   a=qz-.5*u*(qz*qz+y*y);b=vz-u*(qz*vz+y*vy)
   disc=b*b+2*a*u
   assert disc>0
   t=-2*a/(b+sqrt(disc)) if b>0 else (b-sqrt(disc))/u
   # Unconverged trial points can fall outside the stop. Only the final path is drawn.
   if end is None:assert j==0 or t>-1.e-8,(key,angle,j,t)
   qz+=t*vz;y+=t*vy
   pts.append([z[j]+qz,y])
   margin=min(margin,s[j]['clear_radius_mm']-abs(y))
   if j==end:return y
   nx=-u*y;nz=1.-u*qz;ratio=nn/n[j]
   h=vy*nx+vz*nz;disc=1-ratio*ratio*(1-h*h)
   assert h>0 and disc>0
   add=sqrt(disc)-ratio*h;vy=vy*ratio+nx*add;vz=vz*ratio+nz*add
   assert vz>0
   nn=n[j];qz-=s[j]['thickness_after_mm']
  pts.append([L,y-qz*vy/vz])
  assert margin>=-1.e-8,margin
  return pts
 def aim(theta,target,start):
  y=start
  for j in range(15):
   z0=trace(y,theta,stop)
   err=z0-target
   if abs(err)<1.e-11:return y
   diff=(trace(y+1.e-6,theta,stop)-z0)*1.e6
   y-=err/diff
  raise ArithmeticError('aim failed')
 fields=d['settings']['fields_deg'];lines=[[]for _ in fields]
 max_res=0.
 for ray in [-.999,-2/3,-1/3,0.,1/3,2/3,.999]:
  target=ray*ap
  y=0.
  for j in range(1,7):y=aim(0.,j*target/6.,y)
  last=0.
  for m,a in enumerate(fields):
   steps=max(1,int(4*(a-last)))
   for j in range(1,steps+1):y=aim(last+(a-last)*j/steps,target,y)
   last=a
   pts=trace(y,a)
   max_res=max(max_res,abs(pts[stop+1][1]-target))
   lines[m].append([[round(u,7),round(v,7)]for u,v in pts])
 print(key,'ray paths',len(lines)*7,'aim error',max_res,'stop',g['stop_vertex_mm'],'length',L,'min positive axial air gap',min(gap),file=sys.stderr)
 assert max_res<1.e-9
 return dict(key=key,L=L,efl=c['EFL_mm'],fn=c['F_number'],z=z,curvature=cv,mechanical=g['mechanical_radii_mm'],elements=elements,stop=stop,ap=ap,gap=min(gap),fields=fields,paths=lines,rms=[a['rms_mm']*1.e3 for a in d['field_metrics']],mtf=[d['mtf']['tangential'],d['mtf']['sagittal']]if 'mtf'in d else None)
if __name__=='__main__':
 base=Path(__file__).resolve().parent
 kit=base/sys.argv[1]/'reports'
 records=[section(kit/(k+'.report.json'),k) for k in ['wide_angle','doublet','rms']]
 records.append(section(base.parent/'Optiland-RMS/round3/models/haf54.report.json','bond'))
 print(json.dumps(records,ensure_ascii=False,separators=(',',':')))

