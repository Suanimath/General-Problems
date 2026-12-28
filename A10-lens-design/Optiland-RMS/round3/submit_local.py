from solve import *
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.fileio import save_optiland_file
from prescription import catalog_material,WAVELENGTHS_UM
from examples.make_optiland_exports import _relative_glass_paths
from challenge_evaluator import evaluate_design
label=sys.argv[1]
z,I=load(label)
assert json.load(open(label+'.json')).get('slot',0)==MODE
face=MODE-6 if MODE>=6 else -1
gap=2*(MODE or 3)-1 if face<0 else -1
_,a=ev(z,G[I],3)
cfg=json.load(open(label+".json"))
if "reserve" in cfg:
 from reserves import trace
 _,a=trace(np.r_[z,cfg["efl"]],G[I],14,cfg)
elif "efl" in cfg:
 if cfg["fno"]>4.0799:from fine import signed
 else:from sq import signed
 _,a=signed(np.r_[z,cfg["efl"]],G[I],14)
lens=Optic(name='Six-element RMS '+label)
lens.surfaces.add(index=0,thickness=float('inf'))
cement=cfg.get("cement",False)
for i in range(12):
 if i==7 and cement:continue
 cat,key=names[I[i//2]].split(':',1)
 mat='air' if i%2 else catalog_material(dict(name=key,catalog=cat))
 lens.surfaces.add(index=i+1+int(gap>=0 and i>gap)-int(cement and i>7),radius=1/a[i] if a[i]!=0 else float("inf"),thickness=a[12+i]*(a[25] if i==gap else 1),material=mat,is_stop=(i==face),**(dict(aperture=RadialAperture(r_max=a[24])) if i==face else {}))
 if i==gap:
  lens.surfaces.add(index=i+2,thickness=a[i+12]*(1-a[25]),material='air',is_stop=True,aperture=RadialAperture(r_max=a[24]))
lens.surfaces.add(index=14-int(face>=0)-int(cement),thickness=0.)
lens.set_aperture(aperture_type='float_by_stop_size',value=2*a[24])
lens.fields.set_type('angle')
for t in [0,7,10,12,14]:lens.fields.add(y=t,x=0.,vx=0.,vy=0.,weight=.2)
for w in WAVELENGTHS_UM:lens.wavelengths.add(value=w,is_primary=w==.5875618,weight=1/3)
file=label+'.optiland.json'
save_optiland_file(lens,file)
data=json.load(open(file));_relative_glass_paths(data)
json.dump(data,open(file,'w'),indent=2)
if cfg.get('rim_scale',1.001)<1.001:
 # Set physical apertures from a fully traced high-density pupil with the full rim.
 # The submission retains every ray. No masking, clipping or weight changes.
 from optiland_import import prescription_from_optiland,AUTO_CLEAR_MARGIN
 trial,notes=prescription_from_optiland(data,[0,7,10,12,14],1.,WAVELENGTHS_UM)
 rr=[]
 for j,surf in enumerate(trial['surfaces']):
  if j==trial['stop_surface']:continue
  fp=surf['clear_radius_mm']/(1.+AUTO_CLEAR_MARGIN)
  clear=fp*cfg['rim_scale']+cfg['rim_extra']
  assert clear>fp
  rr.append([j,fp,clear])
  lens.surfaces[j+1].aperture=RadialAperture(r_max=clear)
 print('fixed clearances mm', np.array(rr).round(8))
 save_optiland_file(lens,file)
 data=json.load(open(file));_relative_glass_paths(data)
 json.dump(data,open(file,'w'),indent=2)
report=evaluate_design(data,challenge='rms')
json.dump(report,open(label+'.report.json','w'),indent=2)
print(report['status'],report['score'],str(report['violations'])[:300])
