"""Create a meridional ray section directly from the file re-read by the judge."""
import math
import json
from pathlib import Path
from xml.etree import ElementTree as ET

p = json.loads(Path('models/plane.report.json').read_text())
surfaces = p['prescription']['surfaces']
glass = p['geometry']['elements']
R = [row['radius_mm']for row in surfaces]
Z = [0.]
for row in surfaces:
    Z.append(Z[-1] + row['thickness_after_mm'])
n = [1.,1.,glass[0]['refractive_indices_FdC'][1],1.,
     glass[1]['refractive_indices_FdC'][1],1.]


def sag(i, y):
    return R[i]-math.copysign(math.sqrt(R[i]**2-y*y),R[i])


def ray(angle, height):
    a = math.radians(angle)
    z, y, w, v = 0., height, math.cos(a), math.sin(a)
    points = [(-9., height-9.*v/w), (z,y)]
    for i in range(1,5):
        dz = Z[i]+R[i]-z
        proj = dz*w-y*v
        d = proj - math.copysign(math.sqrt(R[i]**2+proj*proj-dz*dz-y*y),R[i])
        z += d*w
        y += d*v
        points.append((z,y))
        assert abs(z-Z[i]-sag(i,y)) < 1.e-10
        nz, ny = (Z[i]+R[i]-z)/R[i], -y/R[i]
        co = nz*w+ny*v
        r = n[i]/n[i+1]
        k = math.sqrt(1-r*r*(1.-co*co))-r*co
        w, v = r*w+k*nz, r*v+k*ny
    points.append((Z[5],y+(Z[5]-z)*v/w))
    return points


svg = ET.Element('svg', xmlns='http://www.w3.org/2000/svg', width='1220', height='565',
                 viewBox='0 0 1220 565', style='font-family:DejaVu Sans,sans-serif')
def add(name, **v):
    return ET.SubElement(svg,name,{k.replace('_','-'):str(x) for k,x in v.items()})
def text(x,y,t,size=16,col='#1f3652',weight=400,anchor='start'):
    obj=add('text',x=x,y=y,fill=col,font_size=size,font_weight=weight,text_anchor=anchor)
    obj.text=t
def line(x1,y1,x2,y2,col='#1f3652',width=1):
    add('line',x1=x1,y1=y1,x2=x2,y2=y2,stroke=col,stroke_width=width)
def path(points,fx,fy,fill,stroke,width=1,alpha=1.,closed=False):
    data='M '+' L '.join(f'{fx(x):.4f} {fy(y):.4f}'for x,y in points)
    if closed:data+=' Z'
    add('path',d=data,fill=fill,stroke=stroke,stroke_width=width,opacity=alpha)
def glass_shape(j):
    h=glass[j]['mechanical_radius_mm'];i=2*j+1
    y=[h*(k/80.-1.)for k in range(161)]
    return [(Z[i]+sag(i,v),v)for v in y]+[(Z[i+1]+sag(i+1,v),v)for v in reversed(y)]


add('rect',x=0,y=0,width=1220,height=565,fill='#f5f8fb')
text(43,43,'Achromatic doublet',28,weight=700)
text(43,70,'Meridional rays at 587.5618 nm   /   12.50 mm entrance pupil   /   f/8.08',16)
text(1177,42,'OPTILAND    V2.1.0',14,'#456584',700,'end')
text(1177,69,'Plane stop at the front vertex',16,'#456584',400,'end')
add('rect',x=33,y=92,width=1154,height=221,rx=9,fill='#ffffff',stroke='#d7e3eb')
def X(z):return 96+4.18*z
def Y(y):return 202-4.18*y
line(51,202,1162,202,'#b0bfce')
for j,fill in enumerate(['#d7eaf5','#f6e6ca']):
    path(glass_shape(j),X,Y,fill,'#4c657b',1.5,closed=True)
    text(X((Z[2*j+1]+Z[2*j+2])/2),125,
         ['SCHOTT  N-KZFS11','SUMITA  K-GFK68'][j],15,weight=700,anchor='middle')
colors=['#0e7880','#5562bf','#ce6333']
for a,col in zip([0.,1.5,3.],colors):
    for r in [-6.25,0.,6.25]:
        path(ray(a,r),X,Y,'none',col,1.25,.88)
for sign in [-1,1]:line(X(0),Y(sign*6.25),X(0),Y(sign*12),'#1a304a',5)
line(X(Z[5]),Y(-9),X(Z[5]),Y(9),'#1a304a',3)
text(X(0.),125,'Stop',14,anchor='middle')
text(X(Z[5]),125,'Sensor',14,anchor='middle')
for a,b,y,txt in [(0,2,277,'134.006 mm'),(3,4,277,'41.381 mm'),(4,5,277,'73.903 mm')]:
    line(X(Z[a]),y,X(Z[b]),y,'#6b8095')
    for z in [Z[a],Z[b]]:line(X(z),y-4,X(z),y+4,'#6b8095')
    text((X(Z[a])+X(Z[b]))/2,298,txt,14,anchor='middle')
text(44,352,'Polychromatic RMS radius',20,weight=700)
text(44,376,'One centroid for F, d and C at each field',14,'#506b82')
for j,row in enumerate(p['field_metrics']):
    a=row['field_deg'];r=row['rms_mm']*1000.;y=411+j*44
    text(44,y+5,f'{a:g}°',16,colors[j],700)
    add('rect',x=101,y=y-10,width=380,height=19,rx=4,fill='#e2eaf1')
    add('rect',x=101,y=y-10,width=r*190,height=19,rx=4,fill=colors[j])
    text(493,y+5,f'{r:.4f} µm',15)
line(619,340,619,527,'#c1d0df')
text(655,352,'Nominal prescription',20,weight=700)
rows=[('Total track',f'{Z[5]:.4f} mm'),('Air separation at the vertices',f'{Z[3]-Z[2]:.6f} mm'),
      ('Stop-to-glass separation at the rim',f'{sag(1,6.25):.6f} mm'),
      ('Longitudinal colour, F to C',f"{p['paraxial']['axial_FC_mm']*1000:.4f} µm"),
      ('Local v2.1.0 score',f"{p['score']:.13f}")]
for j,(name,val)in enumerate(rows):
    y=389+31*j;text(655,y,name,15);text(1175,y,val,16,weight=700,anchor='end')
text(44,548,'Lens section uses the same horizontal and vertical scale.  Rays mark the chief and both meridional pupil edges.',13,'#506b82')
ET.ElementTree(svg).write('runs/section.svg',encoding='utf-8',xml_declaration=True)
