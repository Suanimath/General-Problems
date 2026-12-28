"""Write a reproducible meridional plot using only the validated prescription."""
from math import sin,cos,tan,asin,sqrt,radians
from pathlib import Path
import json,sys
def draw(key):
 report=json.load(open('models/'+key+'.report.json'))
 assert report['eligible'] and report['official']
 g=report['geometry'];p=report['prescription'];n=len(p['surfaces'])
 pos=g['vertex_positions_mm'];radius=g['mechanical_radii_mm'];ttl=g['total_track_mm']
 stop=p['stop_surface'];ap=p['stop_radius_mm'];par=report['paraxial']
 k=[1./t['radius_mm'] if t['radius_mm'] else 0. for t in p['surfaces']]
 m=[1.]*n
 for e in g['elements']:m[e['front_surface']]=e['refractive_indices_FdC'][1]
 A=1.;B=C=0.;D=1.;n0=1.
 for i in range(stop):
  power=k[i]*(m[i]-n0)
  C-=power*A;D-=power*B
  A+=C*(pos[i+1]-pos[i])/m[i];B+=D*(pos[i+1]-pos[i])/m[i];n0=m[i]
 def walk(x,t):
  z=0.;v=t;h=x;prev=1.
  ray=[(-4.,x-4.*tan(v))]
  for i in range(n):
   a=cos(v);b=sin(v);d=z-pos[i]
   l=d-.5*k[i]*(h*h+d*d);q=a-k[i]*(a*d+b*h)
   disc=q*q+2*k[i]*l
   L=-2*l/(q+sqrt(disc))
   z+=a*L;h+=b*L;ray.append((z,h))
   angle=-asin(k[i]*h)
   v=angle+asin(prev/m[i]*sin(v-angle));prev=m[i]
  ray.append((ttl,h+(ttl-z)*tan(v)))
  return ray
 def trace(theta,r):
  t=radians(theta);x=(r*ap-B*tan(t))/A
  for _ in range(12):
   line=walk(x,t);y=line[stop+1][1];err=y-r*ap
   if abs(err)<1.e-11:return line
   step=1.e-5
   x-=err*step/(walk(x+step,t)[stop+1][1]-y)
  raise ArithmeticError('stop aim')
 def sag(i,h):return k[i]*h*h/(1.+sqrt(1.-(k[i]*h)**2))
 lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 770" width="1200" height="770">','<rect width="1200" height="770" fill="white"/>']
 add=lines.append
 def label(x,y,t,size=17,col='#183340',weight=400,anchor='start'):
  add(f'<text x="{x}" y="{y}" font-family="Inter, DejaVu Sans, sans-serif" font-weight="{weight}" font-size="{size}" fill="{col}" text-anchor="{anchor}">{t}</text>')
 half=max(17.,max(radius)+2.,ttl*.225)
 s=min(1080/(ttl+5.),398/(2.*half))
 def pt(z,y):return f'{98+s*z:.3f},{298-s*y:.3f}'
 def line(vertices,color,w,opacity=1.):
  points=' '.join(pt(*v) for v in vertices)
  add(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{w}" opacity="{opacity}"/>')
 label(55,49,'Moderate wide-angle lens',29,weight=700)
 label(55,79,f"8 spherical elements   /   EFL {par['efl_mm']:.3f} mm   /   f/{par['f_number']:.4f}   /   60° full field",18)
 label(1145,45,f"{report['score']:.9f}",27,'#0c6b58',700,'end')
 label(1145,74,'Local v2.1.0 score',15,'#536a72',400,'end')
 line([(-4.,0.),(ttl+1.,0.)],'#9fb3c0',1.)
 for j,e in enumerate(g['elements']):
  a=e['front_surface'];b=e['back_surface'];r=radius[a]
  shape=[]
  for i,sign in [(a,+1),(b,-1)]:
   for u in range(141):
    h=sign*(2*u/140.-1.)*r
    shape.append(pt(pos[i]+sag(i,h),h))
  color='#d0ebf2' if j%2 else '#e1f1f5'
  add('<polygon points="'+' '.join(shape)+f'" fill="{color}" stroke="#33586b" stroke-width="1.3"/>')
 colors=['#cb652a','#188361','#2466ba','#95489c']
 for j,t in enumerate([0,10,20,30]):
  for r in [-.99999,0.,.99999]:
   ray=trace(t,r)
   ref=report['field_metrics'][j]['chief_image_xy_mm'][1][1]
   if r==0.:assert abs(ray[-1][1]-ref)<1.e-7
   line(ray,colors[j],1.4 if r==0 else 1.05,.84)
 for sign in [-1.,1.]:line([(pos[stop],sign*ap),(pos[stop],sign*(ap+1.8))],'#11262f',3.)
 line([(ttl,-15.),(ttl,15.)],'#283b4c',3.)
 label(98+s*pos[stop],114,'Stop',14,anchor='middle')
 label(98+s*ttl,114,'Sensor',14,anchor='middle')
 label(55,536,'MTF at 20 lp/mm',21,weight=700)
 label(55,563,'Tangential',16,'#536a72')
 label(55,603,'Sagittal',16,'#536a72')
 for j,t in enumerate([0,10,20,30]):
  x=353+j*225
  label(x,534,f'{t}°',19,colors[j],700,'middle')
  for row,direction in enumerate(['tangential','sagittal']):
   val=report['mtf'][direction][j]
   label(x,565+40*row,f'{val:.6f}',19,anchor='middle')
 label(55,664,f"Track {ttl:.4f} mm     /     BFD {g['bfd_mm']:.4f} mm     /     Maximum distortion {100*max(q['value'] for q in report['constraints'] if 'distortion' in q['name']):.4f}%",17)
 label(55,705,'Ray layout uses the d line. MTF combines F, d and C with a single fixed sensor.',16,'#536a72')
 label(55,734,'Each field shows the chief and two marginal rays. The line widths do not represent fabrication clearances.',15,'#536a72')
 add('</svg>')
 Path('runs/'+key+'_layout.svg').write_text('\n'.join(lines))
if __name__=='__main__':draw(sys.argv[1])
