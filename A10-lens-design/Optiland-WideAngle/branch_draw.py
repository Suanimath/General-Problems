"""Draw the upper meridional bevel and actual neighbouring spherical caps."""
import sys,json,math
from pathlib import Path

def draw(tag):
 d=json.loads(Path('runs/'+tag+'_support.json').read_text())
 g=json.loads(Path('models/'+tag+'.report.json').read_text())['geometry']
 a=d['stop_radius'];u,v=d['bevel_slopes'];b=d['outer_flat_start']
 q=d['meridian_r_z_relative_to_stop'];r1=d['previous_blank_radius'];r2=g['mechanical_radii_mm'][9]
 left=d['left_vertex_distance'];right=d['right_vertex_distance']
 def sag(c,r):return c*r*r/(1.+math.sqrt(1.-(c*r)**2))
 def x(z):return 400.+247.*z
 def y(r):return 780.-247.*(r-3.45)
 def pt(r,z):return f'{x(z):.3f},{y(r):.3f}'
 svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1380 880" width="1380" height="880">','<rect width="1380" height="880" fill="#fcfdfd"/>']
 append=svg.append
 def text(x,y,s,size=18,color='#172f3c',weight=400,anchor='start'):
  append(f'<text x="{x}" y="{y}" font-family="Inter, DejaVu Sans, sans-serif" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
 def line(pairs,color,w,dash='none'):
  append('<polyline fill="none" stroke="'+color+f'" stroke-width="{w}" stroke-dasharray="{dash}" points="'+' '.join(pt(*t)for t in pairs)+'"/>')
 def polygon(data,fill,stroke):
  append('<polygon fill="'+fill+'" stroke="'+stroke+'" stroke-width="1.8" points="'+' '.join(pt(*t)for t in data)+'"/>')
 text(53,46,'Bevelled aperture support',28,weight=700)
 text(53,78,f'{tag}    /    upper meridional section    /    radial and axial scales equal    /    mm',17)
 lo=-1.20;hi=1.65;bottom=3.45;top=6.12
 for z in (-1.,-.5,0.,.5,1.,1.5):
  line([(bottom,z),(top,z)],'#d9e3e5',1.)
  text(x(z),808,f'{z:.1f}',15,anchor='middle')
 for r in (3.5,4.,4.5,5.,5.5,6.):
  line([(r,lo),(r,hi)],'#d9e3e5',1.)
  text(x(lo)-12,y(r)+5,f'{r:.1f}',15,anchor='end')
 for radius,sign,c,edge in [(r1,-left,d['previous_curvature'],lo),(r2,right,d['next_curvature'],hi)]:
  path=[(bottom,edge)]
  for j in range(161):
   r=bottom+(radius-bottom)*j/160
   path.append((r,sign+sag(c,r)))
  path.append((radius,edge));polygon(path,'#e1f0f6','#4d7489')
 line([(a,0.),(6.,v*(6.-a))],'#549e80',1.8,'7 6')
 line([(a,0.),(r1,0.)],'#b55236',2.,'4 4')
 polygon(q,'#263d49','#142c38')
 line([(bottom,0.),(a,0.)],'#10835e',2.)
 append(f'<circle cx="{x(0.)}" cy="{y(a)}" r="4.3" fill="#10835e"/>')
 text(170,669,'Element 4',18,weight=600);text(668,669,'Element 5',18,weight=600)
 text(409,704,'Aperture',14,'#0a7357',600)
 text(455,851,'z relative to the stop plane',17,anchor='middle')
 text(50,117,'r',18,weight=600)
 text(832,158,'Plane stop, tapered holder',23,weight=700)
 text(832,196,'The optical aperture is the circle at z = 0.',17)
 text(832,225,'Its inner edge is an ideal sharp edge.',17)
 text(832,269,'A flat plate would intersect element 4.',17,'#ab4b30',600)
 text(832,299,'The dark annulus follows two straight slopes.',17)
 text(832,329,'The green line extends the upper bevel.',17,'#087258')
 for j,(name,val) in enumerate([('Clear radius',f'{a:.5f} mm'),('Bevel slopes',f'{u:.2f}, {v:.2f}'),('Flat rim starts at',f'{b:.2f} mm'),('Flat rim thickness',f"{d['outer_thickness']*1000:.2f} µm"),('Upstream clearance bound',f"{d['previous_lower_bound']*1000:.2f} µm"),('Downstream clearance bound',f"{d['next_lower_bound']*1000:.2f} µm")]):
  text(832,401+47*j,name,18)
  text(1310,401+47*j,val,18,weight=600,anchor='end')
 text(832,718,'Bounds are axial. No manufacturing tolerance,',16,'#455e6c')
 text(832,743,'edge rounding or scattering model is applied.',16,'#455e6c')
 svg.append('</svg>')
 Path('runs/'+tag+'_support.svg').write_text('\n'.join(svg))
if __name__=='__main__':
 for key in sys.argv[1:]:draw(key)
